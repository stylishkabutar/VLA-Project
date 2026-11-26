"""Paired comparison of the plain frozen VLA vs the trained system on the SAME (task, init_state) episodes.

usage: python compare_eval.py RUN_DIR [AFTER_EPISODES]
  reads RUN_DIR/logs/eval/baseline_eval_00000_train_episodes.json   (from: python training.py --mode baseline_eval ...)
        RUN_DIR/logs/eval/eval_after_XXXXX_train_episodes.json      (latest one unless AFTER_EPISODES is given)
Reports success-rate difference and, on episodes where BOTH succeeded, the change in steps-to-success, each with a
bootstrap 95% CI. If the CI contains 0 the experiment found no detectable effect (a conclusive null for that sample size).
"""
import glob, json, sys
import numpy as np

run = sys.argv[1]
base = json.load(open(glob.glob(f"{run}/logs/eval/baseline_eval_*_train_episodes.json")[0]))
if len(sys.argv) > 2:
    ev = json.load(open(f"{run}/logs/eval/eval_after_{int(sys.argv[2]):05d}_train_episodes.json"))
else:
    ev = json.load(open(sorted(glob.glob(f"{run}/logs/eval/eval_after_*_train_episodes.json"))[-1]))

def table(j):
    return {(int(t), e["init_state"]): e for t, v in j["tasks"].items() for e in v["episodes"]}
B, E = table(base), table(ev)
keys = sorted(set(B) & set(E))
rng = np.random.default_rng(0)

def boot(x, n=10000):
    x = np.asarray(x, float)
    m = rng.choice(x, size=(n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

ds = [float(E[k]["success"]) - float(B[k]["success"]) for k in keys]
both = [k for k in keys if B[k]["success"] and E[k]["success"]]
dt = [E[k]["steps"] - B[k]["steps"] for k in both]
print(f"trained system evaluated after {ev['after_training_episodes']} training episodes; {len(keys)} paired episodes")
print(f"success rate   baseline {np.mean([B[k]['success'] for k in keys]):.3f}   trained {np.mean([E[k]['success'] for k in keys]):.3f}")
m, lo, hi = boot(ds); print(f"  paired difference (trained - baseline): {m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
if dt:
    m, lo, hi = boot(dt); print(f"steps to success on the {len(both)} episodes both solved: {m:+.1f} env steps  95% CI [{lo:+.1f}, {hi:+.1f}]  (negative = faster)")
texts = {t for e in E.values() for _, t in e["options"]}
print(f"distinct option texts used by the trained system at eval: {len(texts)}")
