# VLA instruction-following fixes on pi0 / pi0.5 (LeRobot) + LIBERO-Object

Everything is one flat folder. Put it next to your ELO-VLA code and run from here.

| File | Role |
|---|---|
| `env_check.py` | Run FIRST. Versions, imports, LeRobot processor API, GPU/bf16 check, optional policy + LIBERO smoke test |
| `vla_common.py` | pi0/pi0.5 adapter, LIBERO env wrapper, per-object touch tracker, rollout loop, JSONL logger |
| `vla_logs.py` | **Log retrieval**: success / touch / grasp rates at any horizon, Wilson CIs, paired comparisons |
| `run_eval.py` | Step 1+2 diagnostics and evaluation of every trained model (factorial counterfactual protocol) |
| `probe.py` | Diagnostic: is the requested object encoded in hidden states? |
| `guidance.py` | **Approach D**: CAG-style guidance, prompt sweep, language gain (plus marker path for C) |
| `markers.py` | **Approach C**: oracle/OWL-ViT target marker drawn on the agent view |
| `bridge_film.py` | **Approach B**: zero-init FiLM / gated cross-attention language->vision bridge |
| `scripted_expert.py`, `demo_io.py` | **Approach A data**: replay-validated counterfactual demos (+ marker pixel per frame) |
| `train_sft.py` | **A, B, C training** (`--sampling`, `--bridge`, `--marker`, `--align_lambda`) |
| `train_awr.py` | **Approach E**: advantage-weighted flow-matching RL with simulator rewards |

## Changes after first real run (LeRobot v0.4.4)
`bridge_film.py` now wraps `policy.model.embed_prefix` (v0.4.4 has no `_embed_images`; checked against that source).
`train_sft.py` and `train_awr.py` run for up to `--max_hours` (default 8; pass 4 for a shorter job), stop cleanly `--margin_min` minutes early,
and continue automatically when you re-run the SAME command (state in `ckpt/<tag>_state.pt` / `ckpt/<tag>_awr_state.json`; `--fresh` restarts).
`run_eval.py` resumes by skipping episodes already in the log. Tip on compute nodes: `export HF_HUB_OFFLINE=1`.

## Hourly snapshot + held-out evaluation (hourly.py)
Every `--eval_every_hours` (default 1) of training, both trainers save `ckpt/<tag>_s<step>.pt` (AWR: `ckpt/<tag>_it<NNN>.pt`), evaluate it on
held-out init states (`--eval_init_start 8`, `--eval_inits 2`, `--eval_max_targets 1`, all 10 tasks = 40 episodes) and append rows to
`logs/train_eval/<tag>_progress.csv`. With 2 GPUs the evaluation runs in the background on the other GPU (training is not paused; if the previous
evaluation is still running, that hour is skipped); with 1 GPU it runs inline. The final weights of each job are evaluated too.
```bash
python hourly.py show logs/train_eval/paired_sft_progress.csv     # progress table, one row per snapshot x condition x role
python vla_logs.py logs/train_eval --H 80 240                     # full tables from the per-snapshot episode logs
```
Options: `--eval_mode auto|subprocess|inline|off`, `--eval_device`, `--eval_tasks`, `--eval_conditions` (default `native`, or `marker:<style>` for C),
`--eval_out`. Disk: each snapshot holds the full trainable subset (about 1 GB or more), so 8 hourly snapshots take several GB.

## Run order
```bash
python env_check.py --policy <ckpt> --libero

# Step 1+2: reproduce failure + training-free interventions on the base checkpoint (paired, 80/240 steps in one run)
python run_eval.py --policy <ckpt> --tag base --tasks 0 1 2 3 4 --inits 5 --max_targets 4 --out logs/diag \
   --conditions native marker:ring marker:ring+dim cag:2.0 cag:4.0 tmpl:short tmpl:explicit langgain:2
python vla_logs.py logs/diag --H 80 240 --touch-matrix
python probe.py --policy <ckpt> --tasks 0 1 2 3 4 5 6 7 8 9

# Approach C check (do before trusting any marker result)
python markers.py --debug          # -> marker_debug.png ; export VLA_MARKER_FLIP=<row where ring sits on the object>

# Approach A data  (tune --grasp_dz/--hover on 1 task first; read yield.json)
python scripted_expert.py --tasks 0 1 2 3 4 5 6 7 8 9 --inits 0 1 2 3 4 5 6 7 --out data/cf_demos

# A / B / C training (matched-budget control = --sampling independent)
python train_sft.py --policy <ckpt> --data data/cf_demos --tag paired_sft  --sampling paired
python train_sft.py --policy <ckpt> --data data/cf_demos --tag indep_sft   --sampling independent
python train_sft.py --policy <ckpt> --data data/cf_demos --tag paired_film --sampling paired --bridge film
python train_sft.py --policy <ckpt> --data data/cf_demos --tag paired_mark --sampling paired --marker ring
# evaluate each (same triples => paired comparison)
python run_eval.py --policy <ckpt> --delta ckpt/paired_sft.pt  --tag paired_sft  --conditions native --out logs/diag
python run_eval.py --policy <ckpt> --delta ckpt/paired_mark.pt --tag paired_mark --conditions marker:ring --out logs/diag

# E (start from the best SFT delta)
python train_awr.py --policy <ckpt> --init_delta ckpt/paired_sft.pt --tag awr
```

## Getting rates back (touch, grasp, success)
```python
from vla_logs import load, headline, summarize, print_table, touch_matrix, paired_compare, rate, per_task, to_dataframe
eps = load("logs/")                                   # file | dir | glob
headline(eps, horizons=(80, 240))                     # per condition: faithful/biased success, selected_*, touch_*, wrong-object
print_table(touch_matrix(eps, 240, "base/native"))    # which object is touched FIRST, per requested object
paired_compare(eps, "base/native", "paired_sft/native", "faithful_success", 240)
rate(eps, "touch_requested", 80, where=lambda e: e["role"] == "distractor")   # {'k','n','p','lo','hi'}
```
CLI: `python vla_logs.py logs/ --H 80 240 --csv out.csv --compare base/native paired_sft/native`.
Metrics: `touch_/grasp_/lift_ {requested, original, other, any}`, `selected_{requested,original,other,none}`,
`faithful_success`, `biased_success`, `original_task_success`, `wrong_object_interaction`, `steps_to_success`.
All are derived from first-event step indices, so any horizon <= `--max_steps` comes from one rollout.
Training curves for E: the rollouts are logged as `awr/it000, awr/it001...`, so `headline(load("logs/awr"))` shows progress.

## What was and was NOT tested (the sandbox has no GPU, no LIBERO assets, no HF access)
Tested: `vla_logs.py` (synthetic logs); scripted controller on robosuite physics (Lift task, 6/6 pick-move-release; gains and
gripper sign are valid for OSC_POSE delta control); marker projection geometry vs robosuite's own camera utils (<1 px);
demo file format, paired/independent samplers, marker overlay; static analysis (pyflakes) of every file.
NOT tested: pi0 loading / `predict_action_chunk`, the LIBERO wrapper (`Tracker`, object-state calls), FiLM on the real model,
all training loops, probe hooks, OWL-ViT. APIs were checked against LeRobot `main` source and LIBERO source, but your installed
versions may differ -> `env_check.py` first. Known guesses to verify: `VLA_MARKER_FLIP`, `--grasp_dz`, pi0 LIBERO checkpoint id
(`lerobot/pi05_libero_finetuned` is documented; check the pi0 equivalent), V100 has no native bf16 (use fp32, no `--bf16`).
Not implemented: layerwise action intervention (diagnostic table), IGAR proper (only a language-gain stand-in), full VA-CAG.
