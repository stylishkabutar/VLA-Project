"""check_ckpt.py -- are my checkpoints intact?   python check_ckpt.py <ckpt_dir> [--deep]

Quick check (no torch needed): torch.save writes a zip archive whose index sits at the END of the file, so a write that
was cut off (disk full, killed job) is not a valid zip. --deep also loads each file on CPU and prints step / tensor count /
whether every tensor is finite (needs torch and enough RAM: state files are several GB).
"""
import glob
import os
import sys
import zipfile

d = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "ckpt"
deep = "--deep" in sys.argv
files = sorted(glob.glob(os.path.join(d, "*.pt")) + glob.glob(os.path.join(d, "*.tmp")) + glob.glob(os.path.join(d, "*.part")))
if not files:
    sys.exit(f"no .pt files in {d}")
torch = None
if deep:
    import torch


def tensors(o):
    if hasattr(o, "shape") and hasattr(o, "dtype"):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from tensors(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from tensors(v)


print(f"{'file':<44}{'size GB':>9}  zip   result")
for f in files:
    gb = os.path.getsize(f) / 1e9
    name = os.path.basename(f)
    if f.endswith((".tmp", ".part")):
        print(f"{name:<44}{gb:9.2f}  -     leftover of an interrupted write: safe to delete")
        continue
    ok = zipfile.is_zipfile(f)
    msg = "intact archive" if ok else "TRUNCATED / CORRUPT (not a valid zip): delete or regenerate"
    if ok and deep:
        try:
            obj = torch.load(f, map_location="cpu", weights_only=False)
            ts = list(tensors(obj))
            fin = all(bool(torch.isfinite(t.float()).all()) for t in ts if t.is_floating_point())
            step = obj.get("step") if isinstance(obj, dict) else None
            msg = f"loads OK: {len(ts)} tensors, all finite={fin}" + (f", step={step}" if step is not None else "")
            del obj, ts
        except Exception as e:
            msg = f"zip ok but LOAD FAILED: {e!r}"
    print(f"{name:<44}{gb:9.2f}  {'yes' if ok else 'NO ':<4}  {msg}")
