"""
run_eval.py -- Step 1 / Step 2 diagnostics AND the evaluation of every trained model (A, B, C, E).

Factorial counterfactual protocol on LIBERO-Object: for each scene (task, init state) request the ORIGINAL target
(control) and several DISTRACTOR objects. All conditions are run on the same (scene, init, request) triples with a
per-episode RNG seed, so logs are paired. Each rollout runs to --max_steps (default 240); success@80 etc. are derived
afterwards by vla_logs (no need to rerun for a different horizon).

Examples
  # Step 1: failure reproduction + Step 2: training-free interventions on the base checkpoint
  python run_eval.py --policy lerobot/pi0_libero_finetuned --tag base \
      --conditions native marker:ring marker:ring+dim cag:2.0 cag:4.0 tmpl:short tmpl:explicit langgain:2 \
      --tasks 0 1 2 3 4 --inits 5 --max_targets 4 --out logs/diag
  # a trained model (approach A / B / C / E): pass its delta file; the tag becomes the condition prefix
  python run_eval.py --policy lerobot/pi0_libero_finetuned --delta ckpt/paired_sft.pt --tag paired_sft \
      --conditions native --out logs/diag
  # read results:   python vla_logs.py logs/diag --H 80 240 --touch-matrix
"""
import argparse
import json
import os
import zlib

from vla_common import LiberoCF, PiAdapter, RunLogger, run_episode, set_seed


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    e = json.loads(line)
                    keys.add((e["condition"], e["task_id"], e["init_idx"], e["requested"]))
                except Exception:
                    pass
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="HF id or local dir of a LeRobot pi0 / pi05 LIBERO checkpoint")
    ap.add_argument("--delta", default=None, help="trained-parameter file from train_sft.py / train_awr.py")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--inits", type=int, default=5, help="number of init states per task")
    ap.add_argument("--init_start", type=int, default=0, help="first init state (use 8 to evaluate on scenes the demos never used)")
    ap.add_argument("--max_targets", type=int, default=4, help="distractor requests per scene (+1 original control)")
    ap.add_argument("--conditions", nargs="+", default=["native"])
    ap.add_argument("--max_steps", type=int, default=240)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--out", default="logs/diag")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.suite == "libero_object", "the counterfactual protocol assumes 'pick up X and place it in the basket' scenes"

    import guidance
    adapter = PiAdapter(a.policy, a.device, a.replan, delta_path=a.delta, dtype="bf16" if a.bf16 else None)
    grounder = None
    if any(c.startswith("owl") for c in a.conditions):
        from markers import OwlGrounder
        grounder = OwlGrounder(a.device)
    fns = {c: guidance.build(adapter, c, grounder) for c in a.conditions}
    path = os.path.join(a.out, f"{a.tag}.jsonl")
    logger = RunLogger(path, meta=vars(a))
    seen = done_keys(path)

    for tid in a.tasks:
        lib = LiberoCF(a.suite, tid, seed=a.seed)
        targets = [lib.original] + [o for o in lib.objects if o != lib.original][: a.max_targets]
        for init in range(a.init_start, min(a.init_start + a.inits, lib.n_inits)):
            for req in targets:
                for c in a.conditions:
                    cond = f"{a.tag}/{c}"
                    if (cond, tid, init, req) in seen:
                        continue
                    set_seed(zlib.crc32(f"{tid}-{init}-{req}".encode()) % (2 ** 31) + a.seed)
                    rec = run_episode(lib, fns[c], req, init, a.max_steps, a.replan)
                    logger.log(rec, condition=cond, base_tag=a.tag, cond_spec=c)
        lib.close()


if __name__ == "__main__":
    main()
