"""
train_sft.py -- APPROACHES A, B, C (training side) on top of pi0 / pi0.5 with a mostly-frozen backbone.

  A  paired counterfactual BC      : --sampling paired|independent   (+ optional --align_lambda instruction-swap hinge)
  B  language->action bridge       : --bridge film|xattn             (trainable bridge + action expert)
  C  object-grounded conditioning  : --marker ring|dim|ring+dim      (target marker drawn on the agent view; eval with
                                      run_eval.py --conditions marker:<style>)

Trainable parameters = action expert + action/time/state projections (+ bridge). The VLM (PaliGemma) stays frozen,
which is what fits a 32 GB V100 in fp32 with gradient checkpointing. Only the trainable subset is saved (small file).

  (re-running the SAME command continues automatically from ckpt/<tag>_state.pt; --fresh restarts; --max_hours 8 per job, use 4 for a shorter one)
  Every --eval_every_hours (1) of training: snapshot ckpt/<tag>_s<step>.pt + held-out evaluation -> logs/train_eval/<tag>_progress.csv (see hourly.py)
  python train_sft.py --policy lerobot/pi0_libero_finetuned --data data/cf_demos --tag paired_sft \
         --sampling paired --steps 3000 --bs 8
  python train_sft.py ... --tag paired_film --sampling paired --bridge film
  python train_sft.py ... --tag paired_marker --sampling paired --marker ring
Matched-budget control for A: run the same command with --sampling independent --tag indep_sft.
"""
import argparse
import csv
import glob
import os
import random
import time

import numpy as np
import torch

from ckpt_utils import atomic_save, prune_snapshots, require_free
from demo_io import frame, load_valid
from hourly import HourlyEval, add_args as add_eval_args
from vla_common import PiAdapter, set_seed

EXPERT_KEYS = ("gemma_expert", "action_in_proj", "action_out_proj", "action_time_mlp", "state_proj", "time_mlp")


class DemoSet:
    def __init__(self, folder, chunk=50, marker=None):
        self.files = sorted(glob.glob(os.path.join(folder, "*.npz")))
        assert self.files, f"no demos in {folder}"
        self.eps, self.files, bad = load_valid(self.files)
        for f, why in bad:
            print(f"[warn] skipping unreadable demo {f}: {why}  (delete it, or regenerate that scene)", flush=True)
        assert self.eps, f"no readable demos in {folder}"
        self.chunk, self.marker = chunk, marker
        self.scenes = {}
        for i, e in enumerate(self.eps):
            self.scenes.setdefault((int(e["task_id"]), int(e["init_idx"])), []).append(i)
        self.index = [(i, t) for i, e in enumerate(self.eps) for t in range(len(e["action"]))]
        print(f"{len(self.eps)} demos, {len(self.scenes)} scenes, {len(self.index)} frames")

    def sample(self, i, t, task=None):
        e = self.eps[i]
        T = len(e["action"])
        idx = np.minimum(np.arange(t, t + self.chunk), T - 1)
        act = e["action"][idx].copy()
        act[np.arange(t, t + self.chunk) >= T, :6] = 0.0          # pad: hold still, keep last gripper
        img0 = frame(e, "img0", t)
        if self.marker:
            from markers import draw_marker
            r, c = e["uv"][t]
            img0 = draw_marker(img0, r, c, self.marker)
        return dict(img0=img0, img1=frame(e, "img1", t), state=e["state"][t], action=act, task=task or str(e["task"]))

    def wrong_task(self, i):
        """instruction for a different object of the same scene (for the swap hinge)"""
        e = self.eps[i]
        sib = [j for j in self.scenes[(int(e["task_id"]), int(e["init_idx"]))] if j != i]
        return str(self.eps[random.choice(sib)]["task"]) if sib else None

    def batch_independent(self, bs):
        return [self.index[random.randrange(len(self.index))] for _ in range(bs)]

    def batch_paired(self, bs, k=4):
        out = []
        while len(out) < bs:
            sc = random.choice(list(self.scenes.values()))
            eps = random.sample(sc, min(k, len(sc)))
            t = random.randrange(max(len(self.eps[j]["action"]) for j in eps))
            out += [(j, min(t, len(self.eps[j]["action"]) - 1)) for j in eps]
        return out[:bs]


def collate(samples, adapter):
    T = torch.from_numpy
    f = lambda k: torch.stack([T(np.ascontiguousarray(s[k])).permute(2, 0, 1).float() / 255.0 for s in samples])
    b = {adapter.image_keys[0]: f("img0"), adapter.image_keys[1]: f("img1"),
         "observation.state": torch.stack([T(s["state"]).float() for s in samples]),
         "action": torch.stack([T(s["action"]).float() for s in samples]),
         "task": [s["task"] for s in samples]}
    return adapter.pre(b)


def set_trainable(policy, bridge=None):
    for p in policy.parameters():
        p.requires_grad_(False)
    n = 0
    for name, p in policy.named_parameters():
        if any(k in name for k in EXPERT_KEYS):
            p.requires_grad_(True)
            n += p.numel()
    if bridge is not None:
        nb = sum(p.numel() for p in bridge.parameters())
        if nb > 5e7:                                   # a real bridge has a few million parameters
            raise SystemExit(f"bridge has {nb/1e6:.0f}M parameters: it has swallowed the policy as a submodule (see bridge_film.install)")
        for p in bridge.parameters():
            p.requires_grad_(True)
        n += nb
    print(f"trainable params: {n/1e6:.1f}M")


def delta_blob(adapter):
    from bridge_film import bridge_state
    sd = {k: v.detach().cpu() for k, v in adapter.policy.state_dict().items()
          if any(x in k for x in EXPERT_KEYS)}
    return dict(policy=sd, bridge=bridge_state(adapter.bridge) if adapter.bridge is not None else None)


def save_delta(adapter, path):
    atomic_save(delta_blob(adapter), path)


def load_delta_blob(adapter, blob):
    adapter.policy.load_state_dict(blob["policy"], strict=False)
    if blob.get("bridge") is not None and adapter.bridge is not None:
        adapter.bridge.load_state_dict(blob["bridge"]["sd"])


def save_state(adapter, opt, sched, step, path, meta=None):
    """Full resume state (weights delta + optimizer + scheduler + step). Several GB: written every --save_every steps."""
    atomic_save(dict(delta=delta_blob(adapter), opt=opt.state_dict(), sched=sched.state_dict(), step=step, meta=meta or {}), path)


def main():
    t_proc = time.time()          # job clock: starts BEFORE the model loads, so --max_hours bounds the whole job
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="ckpt")
    ap.add_argument("--sampling", choices=["paired", "independent"], default="paired")
    ap.add_argument("--bridge", choices=["none", "film", "xattn"], default="none")
    ap.add_argument("--marker", default=None, help="ring | dim | ring+dim (approach C)")
    ap.add_argument("--align_lambda", type=float, default=0.0)
    ap.add_argument("--align_margin", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--min_free_gb", type=float, default=12.0, help="stop before a checkpoint write if less disk than this is free")
    ap.add_argument("--keep_snapshots", type=int, default=3, help="keep only the newest N hourly snapshots (0 = keep all)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hours", type=float, default=8.0,
                    help="job time budget (model loading included): save and stop cleanly, then rerun the SAME command to continue")
    ap.add_argument("--margin_min", type=float, default=10.0, help="stop this many minutes before the budget to leave time to save")
    ap.add_argument("--fresh", action="store_true", help="ignore any saved state for this --tag and start over")
    ap.add_argument("--resume", action="store_true", help="(no longer needed: resuming is automatic)")
    add_eval_args(ap)
    a = ap.parse_args()
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    require_free(a.out, a.min_free_gb)

    adapter = PiAdapter(a.policy, a.device, 10, dtype="bf16" if a.bf16 else None)
    policy = adapter.policy
    if a.bridge != "none":
        from bridge_film import make_bridge
        adapter.attach_bridge(make_bridge(a.bridge, policy))
    set_trainable(policy, adapter.bridge)
    if hasattr(policy.model, "gradient_checkpointing_enable"):
        policy.model.gradient_checkpointing_enable()
    policy.train()
    data = DemoSet(a.data, adapter.chunk_size, a.marker)
    params = [p for p in list(policy.parameters()) + (list(adapter.bridge.parameters()) if adapter.bridge else []) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / a.steps))))
    start, state_path = 0, os.path.join(a.out, f"{a.tag}_state.pt")
    meta = dict(bridge=a.bridge, marker=a.marker, sampling=a.sampling, steps=a.steps, lr=a.lr, bs=a.bs)
    if not a.fresh and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        old = st.get("meta", {})
        if old.get("bridge", a.bridge) != a.bridge:
            raise SystemExit(f"{state_path} was trained with --bridge {old['bridge']}; use another --tag or pass --fresh")
        diff = {k: (old[k], meta[k]) for k in meta if k in old and old[k] != meta[k]}
        if diff:
            print("WARNING: settings differ from the saved run (old, new):", diff, flush=True)
        load_delta_blob(adapter, st["delta"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start = int(st["step"])
        print(f"resuming {a.tag} from step {start}/{a.steps}", flush=True)
        if start >= a.steps:
            print("this run is already complete (use --fresh to retrain). Nothing to do.", flush=True)
            return
    print(f"job budget {a.max_hours} h (training stops {a.margin_min:.0f} min early to save)", flush=True)
    fresh = start == 0
    logf = open(os.path.join(a.out, f"{a.tag}_train.csv"), "w" if fresh else "a", newline="")
    wr = csv.writer(logf)
    if fresh:
        wr.writerow(["step", "loss", "align", "lr", "sec"])
    he = HourlyEval(a, a.tag, default_cond=f"marker:{a.marker}" if a.marker else "native")
    he.start()
    t0 = time.time()
    step = start
    for step in range(start + 1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = tot_al = 0.0
        for _ in range(a.accum):
            ids = data.batch_paired(a.bs) if a.sampling == "paired" else data.batch_independent(a.bs)
            samples = [data.sample(i, t) for i, t in ids]
            seed = random.randrange(2 ** 31)
            torch.manual_seed(seed)
            lc, _ = policy.forward(collate(samples, adapter), reduction="none")
            loss = lc.mean()
            if a.align_lambda > 0:
                wrong = [data.wrong_task(i) for i, _ in ids]
                if all(w is not None for w in wrong):
                    sw = [data.sample(i, t, task=w) for (i, t), w in zip(ids, wrong)]
                    torch.manual_seed(seed)                       # identical noise/time for a fair comparison
                    lw, _ = policy.forward(collate(sw, adapter), reduction="none")
                    al = torch.relu(lc - lw + a.align_margin).mean()
                    loss = loss + a.align_lambda * al
                    tot_al += al.item() / a.accum
            (loss / a.accum).backward()
            tot += lc.mean().item() / a.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        wr.writerow([step, tot, tot_al, sched.get_last_lr()[0], int(time.time() - t0)]); logf.flush()
        if step % 20 == 0:
            print(f"step {step}/{a.steps} bc_loss {tot:.4f} align {tot_al:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if he.due():                                  # hourly: snapshot + held-out evaluation
            label = f"{a.tag}_s{step:05d}"
            snap = os.path.join(a.out, label + ".pt")
            require_free(a.out, a.min_free_gb)
            save_delta(adapter, snap)
            he.launch(label, step, snap, adapter)
            prune_snapshots(a.out, a.tag, a.keep_snapshots)
        out_of_time = (time.time() - t_proc) > a.max_hours * 3600 - a.margin_min * 60
        if step % a.save_every == 0 or step == a.steps or out_of_time:
            require_free(a.out, a.min_free_gb)
            save_delta(adapter, os.path.join(a.out, f"{a.tag}.pt"))
            save_state(adapter, opt, sched, step, state_path, meta)
        if out_of_time and step < a.steps:
            print(f"time budget reached at step {step}/{a.steps}: saved. Run the SAME command again to continue.", flush=True)
            break
    print("saved", os.path.join(a.out, f"{a.tag}.pt"))
    if step > start:                                  # evaluate the final weights of this job too, then wait for evaluations
        he.finish(f"{a.tag}_s{step:05d}", step, os.path.join(a.out, f"{a.tag}.pt"), adapter)


if __name__ == "__main__":
    main()
