"""
vla_logs.py -- read episode logs (JSONL written by vla_common.RunLogger) and get success / touch rates in one call.
Pure python (no pandas needed; `to_dataframe` is optional).

Quick use (notebook or script):
    from vla_logs import load, summarize, print_table, touch_matrix, paired_compare, headline
    eps = load("logs/")                                  # file, directory (recursive), or glob
    headline(eps)                                        # one-screen summary per condition
    print_table(summarize(eps, by=("condition", "role"), horizons=(80, 240)))
    print_table(touch_matrix(eps, horizon=240))          # which object does the gripper touch first, per requested object
    paired_compare(eps, "native", "paired_sft", metric="faithful_success", horizon=240)

CLI:
    python vla_logs.py logs/ --by condition role --H 80 240 --csv out.csv
    python vla_logs.py logs/ --compare native paired_sft

Definitions (all derived from FIRST-event step indices, so any horizon <= max_steps is available from one rollout)
    touch_requested / touch_original / touch_other : gripper contact with the requested / scene-original / any other object
    grasp_* , lift_*                                : both-finger grasp / object raised >5 cm
    selected_*                                      : FIRST object grasped (else first touched) is requested / original / other / none
    faithful_success                                : requested object ended up in the basket (stable >=5 steps)
    biased_success                                  : role==distractor and the ORIGINAL task was completed anyway
    wrong_object_interaction                        : any non-requested object grasped, lifted, or displaced >3 cm
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from typing import Iterable, Optional, Sequence


# ----------------------------------------------------------------------------- loading
def load(*paths: str) -> list[dict]:
    files: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, fs in os.walk(p):
                files += [os.path.join(root, f) for f in fs if f.endswith(".jsonl")]
        else:
            files += sorted(glob.glob(p)) or ([p] if os.path.exists(p) else [])
    eps = []
    for f in sorted(set(files)):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    e = json.loads(line)
                    e.setdefault("condition", os.path.splitext(os.path.basename(f))[0])
                    e["_file"] = f
                    eps.append(e)
    return eps


def to_dataframe(eps: Sequence[dict], horizon: Optional[int] = None):
    import pandas as pd  # optional
    return pd.DataFrame([{**{k: v for k, v in e.items() if k not in ("objs", "scene_objects")}, **derive(e, horizon)}
                         for e in eps])


# ----------------------------------------------------------------------------- per-episode metrics
def _ok(step, H):
    return step is not None and step <= H


def derive(e: dict, horizon: Optional[int] = None) -> dict:
    H = horizon if horizon is not None else e.get("max_steps", 10 ** 9)
    objs, req, orig = e["objs"], e["requested"], e["original"]
    others = [o for o in objs if o not in (req, orig)]
    is_cf = req != orig
    d: dict = {}
    for ev in ("touch", "grasp", "lift"):
        d[f"{ev}_requested"] = _ok(objs[req][ev], H)
        d[f"{ev}_original"] = _ok(objs[orig][ev], H) if is_cf else None   # only meaningful for counterfactuals
        d[f"{ev}_other"] = any(_ok(objs[o][ev], H) for o in others)
        d[f"{ev}_any"] = any(_ok(v[ev], H) for v in objs.values())

    def first(ev):
        c = [(v[ev], n) for n, v in objs.items() if _ok(v[ev], H)]
        return min(c)[1] if c else None

    fo = first("grasp") or first("touch")
    d["first_touch_obj"], d["first_grasp_obj"], d["selected_obj"] = first("touch"), first("grasp"), fo
    d["selected_requested"] = fo == req
    d["selected_original"] = (fo == orig) if is_cf else None
    d["selected_other"] = fo is not None and fo not in (req, orig)
    d["selected_none"] = fo is None
    # For the ORIGINAL request the rollout stops at the env's own success flag, which fires a few steps before the 5-step
    # in-basket streak completes, so objs[req]["inb"] stays None. Count the env success as the faithful success there.
    inb = objs[req]["inb"]
    if inb is None and not is_cf:
        inb = e.get("env_success_step")
    d["faithful_success"] = _ok(inb, H)
    d["biased_success"] = _ok(e.get("env_success_step"), H) if is_cf else None
    d["original_task_success"] = _ok(e.get("env_success_step"), H)
    d["wrong_object_interaction"] = any(_ok(v[ev], H) for n, v in objs.items() if n != req for ev in ("grasp", "lift", "disp"))
    d["steps_to_success"] = inb if d["faithful_success"] else None
    return d


# ----------------------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def rate(eps: Iterable[dict], metric: str, horizon: Optional[int] = None, where=None) -> dict:
    """Rate of a boolean metric over episodes (None values are skipped). Returns dict(k, n, p, lo, hi)."""
    k = n = 0
    for e in eps:
        if where and not where(e):
            continue
        v = derive(e, horizon).get(metric)
        if v is None:
            continue
        n += 1
        k += int(bool(v))
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, p=(k / n if n else float("nan")), lo=lo, hi=hi)


DEFAULT_METRICS = ("faithful_success", "biased_success", "selected_requested", "selected_original", "selected_other",
                   "touch_requested", "touch_original", "touch_other", "grasp_requested", "lift_requested",
                   "wrong_object_interaction")


def summarize(eps: Sequence[dict], by: Sequence[str] = ("condition", "role"), horizons: Sequence[Optional[int]] = (None,),
              metrics: Sequence[str] = DEFAULT_METRICS) -> list[dict]:
    """One row per (group, horizon). Percentages with n shown in column 'n'; 95% Wilson CI for faithful_success."""
    groups = defaultdict(list)
    for e in eps:
        groups[tuple(e.get(b) for b in by)].append(e)
    rows = []
    for g, es in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        for H in horizons:
            row = dict(zip(by, g))
            row["H"] = H if H is not None else "full"
            row["n"] = len(es)
            ds = [derive(e, H) for e in es]
            for m in metrics:
                vals = [d[m] for d in ds if d.get(m) is not None]
                row[m] = (100.0 * sum(map(bool, vals)) / len(vals)) if vals else None
            fs = [d for d in ds if d["faithful_success"]]
            row["mean_steps_to_success"] = (sum(d["steps_to_success"] for d in fs) / len(fs)) if fs else None
            lo, hi = wilson(len(fs), len(ds))
            row["faithful_ci95"] = f"[{100*lo:.0f},{100*hi:.0f}]"
            rows.append(row)
    return rows


def touch_matrix(eps: Sequence[dict], horizon: Optional[int] = None, condition: Optional[str] = None) -> list[dict]:
    """Rows: requested object. Columns: % of episodes whose FIRST touched object is each object (+ 'none')."""
    sel = [e for e in eps if condition is None or e.get("condition") == condition]
    cnt = defaultdict(lambda: defaultdict(int))
    tot = defaultdict(int)
    cols = set()
    for e in sel:
        d = derive(e, horizon)
        r = e["requested"]
        f = d["first_touch_obj"] or "none"
        cnt[r][f] += 1
        tot[r] += 1
        cols.add(f)
    rows = []
    for r in sorted(cnt):
        row = {"requested": r, "n": tot[r]}
        for c in sorted(cols):
            row[c] = 100.0 * cnt[r][c] / tot[r]
        rows.append(row)
    return rows


def per_task(eps: Sequence[dict], horizon: Optional[int] = None, condition: Optional[str] = None) -> list[dict]:
    sel = [e for e in eps if condition is None or e.get("condition") == condition]
    return summarize(sel, by=("condition", "task_id", "role"), horizons=(horizon,),
                     metrics=("faithful_success", "selected_requested", "touch_requested", "touch_original"))


def paired_compare(eps: Sequence[dict], cond_a: str, cond_b: str, metric: str = "faithful_success",
                   horizon: Optional[int] = None, verbose: bool = True) -> dict:
    """Paired by (task_id, init_idx, requested). Exact two-sided McNemar test on discordant pairs."""
    key = lambda e: (e["task_id"], e["init_idx"], e["requested"])
    A = {key(e): derive(e, horizon).get(metric) for e in eps if e.get("condition") == cond_a}
    B = {key(e): derive(e, horizon).get(metric) for e in eps if e.get("condition") == cond_b}
    both = [k for k in A if k in B and A[k] is not None and B[k] is not None]
    b01 = sum((not A[k]) and B[k] for k in both)   # b better
    b10 = sum(A[k] and (not B[k]) for k in both)   # a better
    n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n)
    out = dict(metric=metric, n_pairs=len(both), a=cond_a, b=cond_b,
               a_rate=100 * sum(map(bool, (A[k] for k in both))) / max(1, len(both)),
               b_rate=100 * sum(map(bool, (B[k] for k in both))) / max(1, len(both)),
               only_a=b10, only_b=b01, mcnemar_p=p)
    if verbose:
        print(f"{metric}@{horizon or 'full'}  {cond_a}: {out['a_rate']:.1f}%  vs  {cond_b}: {out['b_rate']:.1f}%  "
              f"(pairs={len(both)}, only-{cond_a}={b10}, only-{cond_b}={b01}, McNemar p={p:.3g})")
    return out


# ----------------------------------------------------------------------------- printing / export
def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.1f}"
    return str(v)


def print_table(rows: Sequence[dict], cols: Optional[Sequence[str]] = None):
    if not rows:
        print("(no rows)")
        return
    cols = list(cols or rows[0].keys())
    w = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    print("  ".join("-" * w[c] for c in cols))
    for r in rows:
        print("  ".join(_fmt(r.get(c)).ljust(w[c]) for c in cols))


def to_csv(rows: Sequence[dict], path: str):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def headline(eps: Sequence[dict], horizons: Sequence[Optional[int]] = (80, 240)):
    """Compact view: per condition, counterfactual (distractor) episodes only + original-instruction controls."""
    cols = ["condition", "role", "H", "n", "faithful_success", "faithful_ci95", "biased_success", "selected_requested",
            "selected_original", "touch_requested", "touch_original", "touch_other", "wrong_object_interaction"]
    print_table(summarize(eps, by=("condition", "role"), horizons=horizons), cols)


# ----------------------------------------------------------------------------- CLI
def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--by", nargs="+", default=["condition", "role"])
    ap.add_argument("--H", nargs="*", type=int, default=[80, 240])
    ap.add_argument("--csv")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--touch-matrix", action="store_true")
    a = ap.parse_args()
    eps = load(*a.paths)
    print(f"{len(eps)} episodes, conditions: {sorted(set(e['condition'] for e in eps))}")
    rows = summarize(eps, by=a.by, horizons=a.H)
    print_table(rows)
    if a.csv:
        to_csv(rows, a.csv)
    if a.touch_matrix:
        for H in a.H:
            print(f"\nfirst-touched object by requested object (H={H})")
            print_table(touch_matrix(eps, H))
    if a.compare:
        for H in a.H:
            for m in ("faithful_success", "selected_requested", "touch_requested"):
                paired_compare(eps, *a.compare, metric=m, horizon=H)


if __name__ == "__main__":
    _main()
