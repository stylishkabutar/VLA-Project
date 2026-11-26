"""ckpt_utils.py -- safer checkpoint writing for training on a disk with a quota.

  atomic_save(obj, path)      write to <path>.tmp, then rename: a full disk can no longer leave a truncated checkpoint
                              in place of a good one (needs room for old + new file at the same moment)
  require_free(dir, gb)       stop BEFORE writing if less than `gb` GB are free, with a readable message
  prune_snapshots(out, tag)   keep only the newest N hourly snapshots (<tag>_s00500.pt / <tag>_it003.pt)
"""
import glob
import os
import re
import shutil


def free_gb(path):
    return shutil.disk_usage(os.path.abspath(path) if os.path.exists(path) else os.path.dirname(os.path.abspath(path)) or ".").free / 1e9


def require_free(path, gb):
    d = path if os.path.isdir(path) else (os.path.dirname(os.path.abspath(path)) or ".")
    f = shutil.disk_usage(d).free / 1e9
    if f < gb:
        raise SystemExit(f"Only {f:.1f} GB free in {d} (need about {gb:.0f} GB to write a checkpoint safely). "
                         "Free some space (du -sh ~/scratch/*), then re-run the SAME command: it resumes from the last good state.")


def atomic_save(obj, path):
    import torch
    tmp = str(path) + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)                       # never leave a half-written file around
        raise


def prune_snapshots(out, tag, keep):
    """Delete all but the newest `keep` hourly snapshots of this tag (never <tag>.pt or <tag>_state.pt)."""
    if keep is None or keep <= 0:
        return
    pat = re.compile(rf"^{re.escape(tag)}_(s\d{{5}}|it\d{{3}})\.pt$")
    files = sorted((f for f in glob.glob(os.path.join(out, "*.pt")) if pat.match(os.path.basename(f))), key=os.path.getmtime)
    for f in files[:-keep]:
        try:
            os.remove(f)
            print(f"[ckpt] removed old snapshot {f}", flush=True)
        except OSError:
            pass
