"""demo_io.py -- compact episode files: frames stored as JPEG bytes inside an (uncompressed) npz (~8 MB / episode)."""
import io
import os

import numpy as np
from PIL import Image


def _enc(a, q=95):
    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a)).save(b, "JPEG", quality=q)
    return b.getvalue()


def save_episode(path, ep: dict):
    out = {k: v for k, v in ep.items() if k not in ("img0", "img1")}
    for k in ("img0", "img1"):
        blobs = [_enc(f) for f in ep[k]]
        out[k + "_buf"] = np.frombuffer(b"".join(blobs), dtype=np.uint8)
        out[k + "_off"] = np.cumsum([0] + [len(b) for b in blobs]).astype(np.int64)
    tmp = str(path) + ".part"                     # write-then-rename: a killed job never leaves a half-written .npz behind
    with open(tmp, "wb") as f:
        np.savez(f, **out)
    os.replace(tmp, path)


def load_episode(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def frame(e: dict, key: str, t: int) -> np.ndarray:
    buf, off = e[key + "_buf"], e[key + "_off"]
    return np.array(Image.open(io.BytesIO(buf[off[t]:off[t + 1]].tobytes())).convert("RGB"))


def load_valid(files):
    """Load episode files, skipping unreadable ones (truncated by a killed job, empty, ...). Returns (episodes, good, bad)."""
    eps, good, bad = [], [], []
    for f in files:
        try:
            e = load_episode(f)
            _ = e["action"], e["img0_buf"], e["img1_off"]          # force-read the arrays so truncation shows up now
            eps.append(e)
            good.append(f)
        except Exception as ex:                                      # BadZipFile, EOFError, ValueError, KeyError ...
            bad.append((f, repr(ex)))
    return eps, good, bad
