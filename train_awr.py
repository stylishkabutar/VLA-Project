"""
train_awr.py -- APPROACH E: instruction-grounded RL post-training (advantage-weighted / reward-weighted flow matching).

Why not PPO: pi0 samples actions by integrating a flow, so there is no tractable action log-likelihood. Instead of
inventing one, each iteration is a policy-improvement step that needs none:
    1. roll out the CURRENT policy on counterfactual requests (random scene, random requested object)
    2. reward from SIMULATOR object identities (never a VLM judge), advantage = standardised return
    3. regress the policy's own sampled action chunks with weight w = clip(exp(A / beta), 0, w_max)
       (flow-matching loss weighted per sample == advantage-weighted regression; no log-prob needed)
Start from an SFT checkpoint (--init_delta) that already succeeds sometimes; from the raw base model, success is ~0 and
there is nothing to reinforce. All training rollouts are logged, so progress = `python vla_logs.py logs/awr`.

Reward  R = 1.0*faithful_success + 0.3*requested_lifted + 0.2*requested_touched(grasped)
            - 0.5*wrong_object_grasped_or_lifted + 0.2*(1 - steps/max_steps)*faithful_success
Trainable parameters are the same subset as train_sft.py (action expert + projections + optional bridge).

  python train_awr.py --policy lerobot/pi0_libero_finetuned --init_delta ckpt/paired_sft.pt --tag awr \
        --iters 20 --eps_per_iter 48 --train_steps 150 --tasks 0 1 2 3 4 5 6 7 8 9
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from hourly import HourlyEval, add_args as add_eval_args
from train_sft import collate, save_delta, set_trainable
from vla_common import LiberoCF, PiAdapter, RunLogger, obs_to_inputs, run_episode, set_seed
from vla_logs import derive


def shaped_return(rec: dict, max_steps: int) -> float:
    d = derive(rec)
    r = 1.0 * d["faithful_success"] + 0.3 * d["lift_requested"] + 0.2 * (d["grasp_requested"] or d["touch_requested"])
    r -= 0.5 * any(rec["objs"][n][ev] is not None for n in rec["objs"] if n != rec["requested"] for ev in ("grasp", "lift"))
    if d["faithful_success"]:
        r += 0.2 * (1 - d["steps_to_success"] / max_steps)
    return float(r)


def main():
    t_proc = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--init_delta", default=None)
    ap.add_argument("--tag", default="awr")
    ap.add_argument("--out", default="ckpt")
    ap.add_argument("--logs", default="logs/awr")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--inits", type=int, default=20)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--eps_per_iter", type=int, default=48)
    ap.add_argument("--train_steps", type=int, default=150)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--w_max", type=float, default=5.0)
    ap.add_argument("--buffer_iters", type=int, default=3)
    ap.add_argument("--p_distractor", type=float, default=0.8)
    ap.add_argument("--marker", default=None, help="draw the oracle target marker (use if the init model was trained with one)")
    ap.add_argument("--max_steps", type=int, default=240)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start_iter", type=int, default=None, help="override the automatic continue point")
    ap.add_argument("--max_hours", type=float, default=8.0, help="job time budget (model loading included); rerun the SAME command to continue")
    ap.add_argument("--margin_min", type=float, default=10.0, help="stop starting new iterations this many minutes before the budget")
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress for this --tag and start over")
    add_eval_args(ap)
    a = ap.parse_args()
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    state_path = os.path.join(a.out, f"{a.tag}_awr_state.json")
    start_iter, init_delta = (a.start_iter or 0), a.init_delta
    if not a.fresh and a.start_iter is None and os.path.exists(state_path):
        start_iter = int(json.load(open(state_path))["next_iter"])
        own = os.path.join(a.out, f"{a.tag}.pt")
        if os.path.exists(own):
            init_delta = own                       # continue from this run's own latest weights
        print(f"resuming {a.tag} at iteration {start_iter}/{a.iters} (optimizer and replay buffer restart)", flush=True)
        if start_iter >= a.iters:
            print("this run is already complete (use --fresh to redo). Nothing to do.", flush=True)
            return
    adapter = PiAdapter(a.policy, a.device, 10, delta_path=init_delta, dtype="bf16" if a.bf16 else None)
    policy = adapter.policy
    set_trainable(policy, adapter.bridge)
    if hasattr(policy.model, "gradient_checkpointing_enable"):
        policy.model.gradient_checkpointing_enable()
    params = [p for p in list(policy.parameters()) + (list(adapter.bridge.parameters()) if adapter.bridge else []) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    libs = {}
    buffer = []                                   # list over iterations of list[dict]
    last_iter_sec = 0.0
    done_it = None
    he = HourlyEval(a, a.tag, default_cond=f"marker:{a.marker}" if a.marker else "native")
    he.start()

    def hourly_eval(it):
        """snapshot + held-out evaluation when an hour of training has passed (checked at the end of each iteration)"""
        if he.due():
            label = f"{a.tag}_it{it:03d}"
            snap = os.path.join(a.out, label + ".pt")
            save_delta(adapter, snap)
            he.launch(label, it + 1, snap, adapter)

    def mark_done(i):
        json.dump(dict(next_iter=i + 1, iters=a.iters), open(state_path, "w"))

    for it in range(start_iter, a.iters):
        if it > start_iter and (time.time() - t_proc) + 1.2 * last_iter_sec > a.max_hours * 3600 - a.margin_min * 60:
            print(f"time budget reached before iteration {it}. Run the SAME command again to continue.", flush=True)
            break
        t_iter = time.time()
        # ---------------- 1) rollouts with the current policy
        policy.eval()
        logger = RunLogger(os.path.join(a.logs, f"{a.tag}.jsonl"), quiet=True)
        recs, chunks_per_ep = [], []
        for e in range(a.eps_per_iter):
            tid = random.choice(a.tasks)
            lib = libs.setdefault(tid, LiberoCF("libero_object", tid))
            others = [o for o in lib.objects if o != lib.original]
            req = random.choice(others) if random.random() < a.p_distractor else lib.original
            init = random.randrange(min(a.inits, lib.n_inits))
            store = []

            def act_fn(obs, instr, ctx, store=store):
                if a.marker:
                    from markers import with_marker
                    obs = with_marker(ctx["lib"], obs, ctx["requested"], a.marker)
                chunk = adapter.predict_chunk(obs, instr)
                imgs, st = obs_to_inputs(obs)
                store.append(dict(img0=imgs[0], img1=imgs[1], state=st, action=chunk.copy(), task=instr))
                return chunk

            rec = run_episode(lib, act_fn, req, init, a.max_steps, 10)
            logger.log(rec, condition=f"{a.tag}/it{it:03d}", base_tag=a.tag)
            recs.append(rec); chunks_per_ep.append(store)
        R = np.array([shaped_return(r, a.max_steps) for r in recs])
        adv = (R - R.mean()) / (R.std() + 1e-6)
        w = np.clip(np.exp(adv / a.beta), 0.0, a.w_max)
        fs = np.mean([derive(r)["faithful_success"] for r in recs])
        cf = [derive(r)["faithful_success"] for r in recs if r["role"] == "distractor"]
        print(f"[iter {it}] return {R.mean():.3f}  faithful {fs:.2f}  counterfactual faithful "
              f"{(np.mean(cf) if cf else float('nan')):.2f}  w>0.5: {(w > 0.5).mean():.2f}", flush=True)
        buffer.append([dict(**c, w=float(wi)) for store, wi in zip(chunks_per_ep, w) for c in store])
        buffer = buffer[-a.buffer_iters:]
        pool = [s for it_buf in buffer for s in it_buf]
        if fs == 0 and R.max() < 0.5:
            print("  no useful signal this iteration (no touches/lifts/successes) -> skipping update; init from an SFT delta")
            mark_done(it)
            done_it = it
            hourly_eval(it)
            last_iter_sec = time.time() - t_iter
            continue
        # ---------------- 2) weighted flow-matching regression on the policy's own chunks
        policy.train()
        for _ in range(a.train_steps):
            batch = random.sample(pool, min(a.bs, len(pool)))
            wt = torch.tensor([s["w"] for s in batch], device=a.device)
            # collate expects action (T,7) arrays and task str
            per, _ = policy.forward(collate(batch, adapter), reduction="none")
            loss = (wt * per).sum() / wt.sum().clamp(min=1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        save_delta(adapter, os.path.join(a.out, f"{a.tag}.pt"))
        if (it + 1) % 5 == 0:
            save_delta(adapter, os.path.join(a.out, f"{a.tag}_it{it:03d}.pt"))
        mark_done(it)
        done_it = it
        hourly_eval(it)
        last_iter_sec = time.time() - t_iter
    if done_it is not None:                          # evaluate the final weights of this job too, then wait for evaluations
        he.finish(f"{a.tag}_it{done_it:03d}", done_it + 1, os.path.join(a.out, f"{a.tag}.pt"), adapter)
    for l in libs.values():
        l.close()


if __name__ == "__main__":
    main()
