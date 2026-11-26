"""
hourly.py -- periodic checkpoint + held-out evaluation DURING training (used by train_sft.py and train_awr.py).

Every --eval_every_hours (default 1) of training the trainer
  1. saves a snapshot of the trainable parameters  ->  ckpt/<tag>_s<step>.pt  (SFT)  or  ckpt/<tag>_it<NNN>.pt  (AWR)
  2. evaluates that snapshot on held-out scenes with the factorial counterfactual protocol of run_eval.py
  3. appends one row per (condition, role) to  logs/train_eval/<tag>_progress.csv  and prints a table.

Two evaluation modes (--eval_mode):
  subprocess  (default when >= 2 GPUs)  run_eval.py runs in the background on the OTHER GPU, so training is not paused.
              If the previous evaluation is still running when the next hour comes, that hour is skipped (no queue pile-up).
  inline      (default with 1 GPU)      training pauses, the same process evaluates, then training resumes.
  off         snapshots only.

Held-out: the scripted demos use init states 0-7, so evaluation uses init states --eval_init_start (default 8) onward.

Read the progress file any time:
    python hourly.py show logs/train_eval/paired_sft_progress.csv
Per-snapshot episode logs are ordinary run_eval logs (logs/train_eval/<label>.jsonl): use vla_logs.py on them.
"""
import argparse
import csv
import os
import random
import shlex
import subprocess
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["label", "step", "when", "cond", "role", "n", "faithful@80", "faithful@240", "sel_req@240", "sel_orig@240",
          "biased@240", "wrong_obj@240"]


def add_args(ap):
    g = ap.add_argument_group("periodic evaluation (hourly.py)")
    g.add_argument("--eval_every_hours", type=float, default=1.0, help="snapshot + evaluation interval in hours of training (0 = off)")
    g.add_argument("--eval_mode", choices=["auto", "subprocess", "inline", "off"], default="auto")
    g.add_argument("--eval_device", default=None, help="GPU for the background evaluation (default: the other GPU)")
    g.add_argument("--eval_tasks", type=int, nargs="+", default=list(range(10)))
    g.add_argument("--eval_inits", type=int, default=2, help="init states per task")
    g.add_argument("--eval_init_start", type=int, default=8, help="first init state (demos use 0-7, so 8+ is held out)")
    g.add_argument("--eval_max_targets", type=int, default=1, help="distractor requests per scene (+1 original control)")
    g.add_argument("--eval_conditions", nargs="+", default=None, help="default: native, or marker:<style> if trained with a marker")
    g.add_argument("--eval_out", default="logs/train_eval")
    g.add_argument("--eval_wait_min", type=float, default=30.0, help="at the end of a job, wait this long for the last evaluation")
    return ap


def _pct(r):
    return None if r["n"] == 0 else round(100.0 * r["p"], 1)


def summarize_log(log_path, label, step, progress_csv):
    """Print a table for one evaluation log and append its rows to the progress CSV."""
    from vla_logs import load, print_table, rate
    eps = load(log_path)
    if not eps:
        print(f"[hourly] no episodes in {log_path}", flush=True)
        return []
    rows = []
    for spec in sorted({e.get("cond_spec") or e["condition"] for e in eps}):
        for role in ("original", "distractor"):
            es = [e for e in eps if (e.get("cond_spec") or e["condition"]) == spec and e["role"] == role]
            if not es:
                continue
            rows.append({"label": label, "step": step, "when": time.strftime("%Y-%m-%d %H:%M"), "cond": spec, "role": role,
                         "n": len(es),
                         "faithful@80": _pct(rate(es, "faithful_success", 80)),
                         "faithful@240": _pct(rate(es, "faithful_success", 240)),
                         "sel_req@240": _pct(rate(es, "selected_requested", 240)),
                         "sel_orig@240": _pct(rate(es, "selected_original", 240)),
                         "biased@240": _pct(rate(es, "biased_success", 240)),
                         "wrong_obj@240": _pct(rate(es, "wrong_object_interaction", 240))})
    os.makedirs(os.path.dirname(progress_csv) or ".", exist_ok=True)
    new = not os.path.exists(progress_csv)
    with open(progress_csv, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"\n[hourly] {label} (step {step}): held-out evaluation, % of episodes", flush=True)
    print_table(rows, FIELDS[3:])
    return rows


class HourlyEval:
    def __init__(self, a, tag, default_cond=None):
        import torch
        self.a, self.tag = a, tag
        self.conds = a.eval_conditions or [default_cond or "native"]
        mode = a.eval_mode
        if a.eval_every_hours <= 0:
            mode = "off"
        elif mode == "auto":
            mode = "subprocess" if (torch.cuda.device_count() >= 2 and str(a.device).startswith("cuda")) else "inline"
        self.mode = mode
        idx = torch.device(a.device).index or 0 if str(a.device).startswith("cuda") else 0
        self.eval_device = a.eval_device or (f"cuda:{1 - idx}" if torch.cuda.device_count() >= 2 else a.device)
        os.makedirs(a.eval_out, exist_ok=True)
        self.progress = os.path.join(a.eval_out, f"{tag}_progress.csv")
        self.proc = None
        self.t_last = time.time()
        self.last_step = None
        print(f"[hourly] evaluation every {a.eval_every_hours} h, mode={self.mode}"
              + (f" on {self.eval_device}" if self.mode == "subprocess" else "")
              + f", conditions={self.conds}, held-out inits {a.eval_init_start}..{a.eval_init_start + a.eval_inits - 1}"
              + f", progress -> {self.progress}", flush=True)

    def start(self):
        self.t_last = time.time()

    def _running(self):
        return self.proc is not None and self.proc.poll() is None

    def due(self):
        if self.mode == "off" or self._running():
            return False
        return time.time() - self.t_last >= self.a.eval_every_hours * 3600

    # ------------------------------------------------------------------ launching
    def launch(self, label, step, snapshot, adapter=None):
        """Evaluate the snapshot file `snapshot` (a delta saved by save_delta)."""
        if self.mode == "off":
            return
        self.t_last = time.time()
        self.last_step = step
        if self.mode == "subprocess":
            self._launch_subprocess(label, step, snapshot)
        else:
            self._run_inline(adapter, label, step)

    def _launch_subprocess(self, label, step, snapshot):
        a = self.a
        log = os.path.join(a.eval_out, f"{label}.jsonl")
        ev = [sys.executable, os.path.join(HERE, "run_eval.py"), "--policy", a.policy, "--delta", snapshot, "--tag", label,
              "--tasks", *map(str, a.eval_tasks), "--inits", str(a.eval_inits), "--init_start", str(a.eval_init_start),
              "--max_targets", str(a.eval_max_targets), "--conditions", *self.conds, "--out", a.eval_out,
              "--device", self.eval_device]
        if getattr(a, "bf16", False):
            ev.append("--bf16")
        sm = [sys.executable, os.path.join(HERE, "hourly.py"), "summarize", "--log", log, "--label", label,
              "--step", str(step), "--progress", self.progress]
        cmd = " ".join(map(shlex.quote, ev)) + " && " + " ".join(map(shlex.quote, sm))
        out = open(os.path.join(a.eval_out, f"{label}.out"), "w")
        self.proc = subprocess.Popen(["sh", "-c", cmd], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        print(f"[hourly] snapshot {snapshot} -> background evaluation on {self.eval_device} "
              f"(console: {a.eval_out}/{label}.out)", flush=True)

    def _run_inline(self, adapter, label, step):
        import torch
        import guidance
        from vla_common import LiberoCF, RunLogger, run_episode, set_seed
        a = self.a
        policy = adapter.policy
        was_training = policy.training
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
               torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        t0 = time.time()
        policy.eval()
        fns = {c: guidance.build(adapter, c) for c in self.conds}
        path = os.path.join(a.eval_out, f"{label}.jsonl")
        logger = RunLogger(path, meta=dict(label=label, step=step), quiet=True)
        print(f"[hourly] inline evaluation of {label} (training paused)", flush=True)
        for tid in a.eval_tasks:
            lib = LiberoCF("libero_object", tid)
            targets = [lib.original] + [o for o in lib.objects if o != lib.original][: a.eval_max_targets]
            for init in range(a.eval_init_start, min(a.eval_init_start + a.eval_inits, lib.n_inits)):
                for req in targets:
                    for c in self.conds:
                        set_seed(zlib.crc32(f"{tid}-{init}-{req}".encode()) % (2 ** 31))
                        rec = run_episode(lib, fns[c], req, init, 240, 10)
                        logger.log(rec, condition=f"{label}/{c}", base_tag=label, cond_spec=c)
            lib.close()
        summarize_log(path, label, step, self.progress)
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state_all(rng[3])
        policy.train(was_training)
        print(f"[hourly] inline evaluation took {(time.time() - t0) / 60:.1f} min", flush=True)

    # ------------------------------------------------------------------ end of job
    def finish(self, label, step, snapshot, adapter=None):
        """Evaluate the final weights of this job (if not already evaluated) and wait for background evaluations."""
        if self.mode == "off":
            return
        if self.last_step != step and not self._running():
            self.launch(label, step, snapshot, adapter)
        if self._running():
            print(f"[hourly] waiting up to {self.a.eval_wait_min:.0f} min for the last evaluation ...", flush=True)
            try:
                self.proc.wait(timeout=self.a.eval_wait_min * 60)
            except subprocess.TimeoutExpired:
                print(f"[hourly] still running; it keeps going in the background. Results will be appended to {self.progress}", flush=True)


def _show(path):
    from vla_logs import print_table
    with open(path) as f:
        rows = list(csv.DictReader(f))
    print_table(rows, FIELDS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--log", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--step", type=int, default=0)
    s.add_argument("--progress", required=True)
    w = sub.add_parser("show")
    w.add_argument("progress")
    a = ap.parse_args()
    if a.cmd == "summarize":
        summarize_log(a.log, a.label, a.step, a.progress)
    else:
        _show(a.progress)
