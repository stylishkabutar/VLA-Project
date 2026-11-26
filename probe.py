"""
probe.py -- Diagnostic 2: is the requested object ENCODED in the model's hidden states, and does the policy USE it?

For every (scene, requested object) at the first frame, capture the PaliGemma prefix hidden states (last layer) and
pool (a) over IMAGE tokens only, (b) over LANGUAGE tokens only. Train a linear probe to predict the requested object
on scenes A and test on held-out scenes B.
  * language-pooled probe is trivially decodable (the words are in the tokens) -> sanity check only
  * image-pooled probe: image tokens attend to the prompt (bidirectional prefix), so decodable target info there means
    the vision stream has been conditioned on the request.
Compare probe accuracy with the behavioural selected_requested rate from run_eval/vla_logs: high probe accuracy with
low behavioural accuracy = "encoded but not in control" (language->action routing problem; try Approach B / A).
NOTE: capturing hooks the language_model module; it was written against LeRobot's PI0Pytorch layout (not run here).
"""
import argparse
import json
import os

import numpy as np
import torch

from vla_common import LiberoCF, PiAdapter, instruction_for, language_model, obs_to_inputs


def capture(adapter, obs, instr):
    lm = language_model(adapter.policy)
    box = []
    orig = lm.forward

    def spy(*a, **k):
        out = orig(*a, **k)
        box.append((out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).detach().float().cpu())
        return out

    # NOT register_forward_hook: LeRobot's pi0.5 calls `paligemma.language_model.forward(...)` directly, which skips
    # module hooks (that gave "IndexError: list index out of range"). Replacing the instance's forward works either way.
    lm.forward = spy
    try:
        imgs, state = obs_to_inputs(obs)
        batch = adapter.pre(adapter.make_batch(imgs, state, instr))
        n_lang = batch["observation.language.tokens"].shape[1]
        with torch.no_grad():
            adapter.policy.predict_action_chunk(batch)
    finally:
        del lm.forward
    if not box:
        raise RuntimeError("language model forward never ran during predict_action_chunk; capture target is wrong for this LeRobot version")
    hs = box[0][0]                                   # first call = prefix pass (images + language); (L, D)
    return hs[:-n_lang].mean(0).numpy(), hs[-n_lang:].mean(0).numpy()


def fit_probe(Xtr, ytr, Xte, yte, n_cls, epochs=300, wd=1e-3):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], n_cls, requires_grad=True)
    b = torch.zeros(n_cls, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2, weight_decay=wd)
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(X @ W + b, y).backward()
        opt.step()
    with torch.no_grad():
        pred = (torch.tensor(Xte, dtype=torch.float32) @ W + b).argmax(1).numpy()
    return float((pred == yte).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--delta")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="logs/probe.json")
    a = ap.parse_args()
    adapter = PiAdapter(a.policy, a.device, 10, delta_path=a.delta)
    rows = []
    for tid in a.tasks:
        lib = LiberoCF("libero_object", tid)
        for init in range(min(a.inits, lib.n_inits)):
            obs = lib.reset_to(init)
            for req in lib.objects:
                fi, fl = capture(adapter, obs, instruction_for(req))
                rows.append((tid, req, fi, fl))
        lib.close()
    names = sorted({r[1] for r in rows})
    y = np.array([names.index(r[1]) for r in rows])
    scenes = np.array([r[0] for r in rows])
    held = set(sorted(set(scenes))[::2])             # alternate scenes as held-out test
    te = np.array([s in held for s in scenes])
    res = {}
    for key, col in (("image_tokens", 2), ("language_tokens", 3)):
        X = np.stack([r[col] for r in rows])
        res[key] = fit_probe(X[~te], y[~te], X[te], y[te], len(names))
    res["chance"] = 1.0 / len(names)
    print(json.dumps(res, indent=2))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
