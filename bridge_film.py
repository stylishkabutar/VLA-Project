"""
bridge_film.py -- APPROACH B: an explicit language->vision conditioning pathway for pi0 / pi0.5.

Two small trainable bridges, both zero-initialised so the starting policy is EXACTLY the pretrained one:
  FiLMBridge   : h' = (1 + gamma(z)) * h + beta(z), z = masked-mean of the prompt's token embeddings   (OFT+ style)
  XAttnBridge  : h' = h + tanh(gate) * W_o( CrossAttn(q=h, kv=prompt token embeddings) )               (gated fusion)
Applied to the IMAGE tokens of the prefix (everything before the language tokens) by wrapping
policy.model.embed_prefix. This works on LeRobot v0.4.4 pi0 and pi0.5 (checked against that source): the prefix is
[image tokens..., language tokens] and embed_prefix is called positionally as (images, img_masks, tokens, masks).
The bridge sits outside LeRobot's gradient-checkpointed sub-functions and keeps no hidden state between calls, so
two forward passes before one backward (the --align_lambda hinge) are safe.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class _BridgeBase(nn.Module):
    kind = "base"

    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self._model = None

    def apply_tokens(self, h: torch.Tensor, le: torch.Tensor, lm: torch.Tensor) -> torch.Tensor:
        """h: image tokens (B,N,D) float32; le: prompt token embeddings (B,L,D); lm: prompt mask (B,L)."""
        raise NotImplementedError

    def install(self, model):
        """model: policy.model (PI0Pytorch / PI05Pytorch)."""
        if self._model is not None:
            return
        if not (hasattr(model, "embed_prefix") and hasattr(model, "paligemma_with_expert")):
            raise RuntimeError("policy.model has no embed_prefix / paligemma_with_expert; unsupported LeRobot version")
        # NOT `self._model = model`: assigning an nn.Module to a Module attribute registers it as a SUBMODULE, so
        # bridge.parameters() / state_dict() would contain the ENTIRE policy (unfreezing ~4B params, OOM, 15 GB deltas).
        object.__setattr__(self, "_model", model)
        orig = model.embed_prefix
        bridge = self

        def embed_prefix(*args, **kw):
            embs, pad, att = orig(*args, **kw)
            if len(args) >= 4:
                tokens, masks = args[2], args[3]
            else:
                tokens = kw.get("tokens", kw.get("lang_tokens"))
                masks = kw.get("masks", kw.get("lang_masks"))
            n_lang = tokens.shape[1]
            with torch.no_grad():
                le = model.paligemma_with_expert.embed_language_tokens(tokens).float()
                le = le * math.sqrt(le.shape[-1])               # same scaling LeRobot applies to language embeddings
            img, lang = embs[:, :-n_lang], embs[:, -n_lang:]
            img = bridge.apply_tokens(img.float(), le, masks).to(embs.dtype)
            return torch.cat([img, lang], dim=1), pad, att

        model.embed_prefix = embed_prefix

    def uninstall(self):
        if self._model is not None:
            self._model.__dict__.pop("embed_prefix", None)     # falls back to the class method
            object.__setattr__(self, "_model", None)

    def spec(self) -> dict:
        return dict(kind=self.kind, d=self.d, **self._spec())

    def _spec(self) -> dict:
        return {}


class FiLMBridge(_BridgeBase):
    kind = "film"

    def __init__(self, d: int, hidden: int = 512):
        super().__init__(d)
        self.hidden = hidden
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 2 * d))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _spec(self):
        return dict(hidden=self.hidden)

    def apply_tokens(self, h, le, lm):
        m = lm.unsqueeze(-1).to(le.dtype)
        z = (le * m).sum(1) / m.sum(1).clamp(min=1.0)
        g, b = self.net(z.to(self.net[0].weight.dtype)).chunk(2, dim=-1)
        return (1.0 + g).unsqueeze(1) * h + b.unsqueeze(1)


class XAttnBridge(_BridgeBase):
    kind = "xattn"

    def __init__(self, d: int, d_attn: int = 256, heads: int = 4):
        super().__init__(d)
        self.d_attn, self.heads = d_attn, heads
        self.q, self.k, self.v = nn.Linear(d, d_attn), nn.Linear(d, d_attn), nn.Linear(d, d_attn)
        self.o = nn.Linear(d_attn, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.gate = nn.Parameter(torch.zeros(1))

    def _spec(self):
        return dict(d_attn=self.d_attn, heads=self.heads)

    def apply_tokens(self, h, le, lm):
        B, N, _ = h.shape
        L, H = le.shape[1], self.heads
        dt = self.q.weight.dtype
        q = self.q(h.to(dt)).view(B, N, H, -1).transpose(1, 2)
        k = self.k(le.to(dt)).view(B, L, H, -1).transpose(1, 2)
        v = self.v(le.to(dt)).view(B, L, H, -1).transpose(1, 2)
        mask = lm[:, None, None, :].bool()
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        a = a.transpose(1, 2).reshape(B, N, -1)
        return h + torch.tanh(self.gate) * self.o(a)


def embed_dim(policy) -> int:
    m = policy.model
    dev = next(m.parameters()).device
    with torch.no_grad():
        return int(m.paligemma_with_expert.embed_language_tokens(torch.zeros(1, 1, dtype=torch.long, device=dev)).shape[-1])


def make_bridge(kind: str, policy, **kw) -> _BridgeBase:
    d = embed_dim(policy)
    b = {"film": FiLMBridge, "xattn": XAttnBridge}[kind](d, **kw)
    return b.to(next(policy.parameters()).device)


def bridge_state(b: _BridgeBase) -> dict:
    return dict(spec=b.spec(), sd={k: v.detach().cpu() for k, v in b.state_dict().items()})


def build_bridge_from_state(blob: dict, policy) -> _BridgeBase:
    spec = dict(blob["spec"])
    kind = spec.pop("kind")
    spec.pop("d", None)
    b = make_bridge(kind, policy, **spec)
    b.load_state_dict(blob["sd"])
    return b
