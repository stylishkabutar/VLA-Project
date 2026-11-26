"""
vla_common.py -- shared plumbing for the VLA instruction-following study (pi0 / pi0.5 via LeRobot, LIBERO-Object).

What lives here
  * PiAdapter      : loads a LeRobot pi0/pi0.5 policy (+ optional trained delta / bridge) and returns action chunks.
  * LiberoCF       : LIBERO-Object env wrapper that can be reset to a fixed init state, plus per-object touch tracking.
  * run_episode    : one rollout with a pluggable act_fn (this is how approaches A-E and the diagnostics all plug in).
  * RunLogger      : JSONL episode logs (read them back with vla_logs.py).

Conventions copied from LeRobot's LIBERO integration (verified in its source):
  images : agentview_image / robot0_eye_in_hand_image, rotated 180 deg ([::-1, ::-1]), HWC uint8 -> CHW float [0,1]
  state  : eef_pos(3) + axis-angle(eef_quat)(3) + gripper_qpos(2) = 8 dims
  action : 7-d, 6D end-effector delta + gripper in [-1, 1] (LIBERO default "relative" control)
"""
from __future__ import annotations

import functools
import json
import os
import random
import re
import time
from typing import Callable, Optional

import numpy as np

DEFAULT_TEMPLATE = "pick up the {obj} and place it in the basket"
DUMMY_ACTION = np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float32)


# ----------------------------------------------------------------------------- small utils
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def patch_torch_load():
    """LIBERO's get_task_init_states calls torch.load on numpy pickles; torch>=2.6 defaults weights_only=True and fails."""
    import torch
    if getattr(torch.load, "_vla_patched", False):
        return
    orig = torch.load

    @functools.wraps(orig)
    def _load(*a, **k):
        k.setdefault("weights_only", False)
        return orig(*a, **k)

    _load._vla_patched = True
    torch.load = _load


def obj_phrase(name: str) -> str:
    """'alphabet_soup_1' -> 'alphabet soup'  (matches LIBERO-Object language)."""
    return re.sub(r"_\d+$", "", name).replace("_", " ")


def instruction_for(name: str, template: str = DEFAULT_TEMPLATE) -> str:
    return template.format(obj=obj_phrase(name))


def quat2axisangle(quat) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(max(1.0 - w * w, 0.0))
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * np.arccos(w) / den).astype(np.float32)


def obs_to_inputs(obs: dict):
    """Raw LIBERO obs -> ([agent_img, wrist_img] HWC uint8 already rotated, state float32[8])."""
    agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"]]).astype(np.float32)
    return [agent, wrist], state


def language_model(policy):
    """The PaliGemma text model (module). LeRobot 0.4.x exposes it as paligemma.language_model; newer
    transformers also as paligemma.model.language_model."""
    pg = policy.model.paligemma_with_expert.paligemma
    lm = getattr(pg, "language_model", None)
    return lm if lm is not None else pg.model.language_model


# ----------------------------------------------------------------------------- pi0 / pi0.5 adapter
class PiAdapter:
    """
    Thin wrapper around a LeRobot pi0 / pi05 policy. Needs a LeRobot version that has
    lerobot.policies.factory.make_pre_post_processors (v0.4+). Run env_check.py to verify your install.
    """

    def __init__(self, policy_path: str, device: str = "cuda", n_action_steps: int = 10,
                 delta_path: Optional[str] = None, bridge=None, dtype: Optional[str] = None):
        import torch
        try:
            from lerobot.configs import PreTrainedConfig
        except Exception:  # older layout
            from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        self.device = device
        cfg = PreTrainedConfig.from_pretrained(policy_path)
        cfg.device = device
        if hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = n_action_steps
        # LeRobot 0.4.x: cfg.dtype is a STRING ("float32" | "bfloat16") that decides the dtype of the weights. A downloaded
        # LIBERO checkpoint may carry "bfloat16" (and compile_model=True) in its config.json, which on a V100 (no native bf16)
        # gives "expected scalar type Float but found BFloat16" and Triton bf16 compile errors. So always set it explicitly.
        if hasattr(cfg, "dtype"):
            cfg.dtype = "bfloat16" if dtype == "bf16" else "float32"
        if hasattr(cfg, "compile_model"):
            cfg.compile_model = False      # torch.compile (max-autotune) is slow to start and breaks on V100
        self.cfg = cfg
        self.policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg)
        self.policy.to(device).eval()
        overrides = {"device_processor": {"device": device}}
        tok = os.environ.get("VLA_TOKENIZER")      # local folder with the PaliGemma tokenizer files (for nodes without internet)
        if tok:
            overrides["tokenizer_processor"] = {"tokenizer_name": tok}
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=policy_path, preprocessor_overrides=overrides)
        feats = list(cfg.image_features.keys())
        # LIBERO checkpoints use observation.images.image (agentview) and observation.images.image2 (wrist)
        self.image_keys = sorted(feats)[:2]
        self.chunk_size = cfg.chunk_size
        self.max_action_dim = cfg.max_action_dim
        self.bridge = None
        if bridge is not None:
            self.attach_bridge(bridge)
        if delta_path:
            self.load_delta(delta_path)

    # -- trained-parameter handling (we only ever save the trainable subset, not 13 GB of weights)
    def load_delta(self, path: str):
        blob = self.torch.load(path, map_location="cpu")
        miss = self.policy.load_state_dict(blob["policy"], strict=False)
        if blob.get("bridge") is not None:
            from bridge_film import build_bridge_from_state  # approach B
            self.attach_bridge(build_bridge_from_state(blob["bridge"], self.policy))
        return miss

    def attach_bridge(self, bridge):
        bridge.install(self.policy.model)
        bridge.to(self.device)
        self.bridge = bridge

    def sample_noise(self, seed: Optional[int] = None):
        g = None
        if seed is not None:
            g = self.torch.Generator(device="cpu").manual_seed(seed)
        n = self.torch.randn(1, self.chunk_size, self.max_action_dim, generator=g)
        return n.to(self.device, dtype=self.torch.float32)

    def make_batch(self, imgs, state, task: str) -> dict:
        t = self.torch
        batch = {}
        for k, im in zip(self.image_keys, imgs):
            batch[k] = t.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        batch["observation.state"] = t.from_numpy(state).float()
        batch["task"] = task
        return batch

    @property
    def _no_grad(self):
        return self.torch.no_grad()

    def predict_chunk(self, obs: dict, task: str, noise=None) -> np.ndarray:
        """obs: raw LIBERO obs dict. Returns (chunk_size, 7) float32 in env action units."""
        imgs, state = obs_to_inputs(obs)
        batch = self.pre(self.make_batch(imgs, state, task))
        with self.torch.no_grad():
            a = self.policy.predict_action_chunk(batch, noise=noise)
        a = self.post(a)
        a = a[0] if a.ndim == 3 else a
        return a.detach().float().cpu().numpy()[:, :7]


# ----------------------------------------------------------------------------- LIBERO env + touch tracking
def check_libero_config():
    """LIBERO asks an interactive question (and dies with EOFError in a batch job) when config.yaml is missing at import time.
    Fail early with a readable message instead."""
    d = os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
    f = os.path.join(os.path.abspath(d), "config.yaml")
    if not os.path.exists(f):
        raise SystemExit(
            f"LIBERO config not found: {f}\n"
            f"  LIBERO_CONFIG_PATH={os.environ.get('LIBERO_CONFIG_PATH')!r}, current directory={os.getcwd()}\n"
            "  -> `source activate.sh` in THIS shell/job (use ABSOLUTE paths in it), or copy the config.yaml from a shell where\n"
            "     LIBERO imports fine into that folder. A relative LIBERO_CONFIG_PATH only works from one directory.")


class LiberoCF:
    """LIBERO-Object task wrapper: fixed init states, object roles, instruction templates."""

    def __init__(self, suite: str = "libero_object", task_id: int = 0, img_size: int = 256, seed: int = 0):
        patch_torch_load()
        check_libero_config()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.suite, self.task_id, self.img_size = suite, task_id, img_size
        bench = benchmark.get_benchmark_dict()[suite]()
        self.task = bench.get_task(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=img_size, camera_widths=img_size)
        self.env.seed(seed)
        self.init_states = bench.get_task_init_states(task_id)
        self.base = self.env.env                      # robosuite-level env (BDDLBaseDomain)
        oi = list(self.base.obj_of_interest)
        self.original, self.basket = oi[0], oi[1]
        self.objects = [n for n in self.base.objects_dict.keys() if n != self.basket]
        self.task_name = self.task.name
        self.language = self.task.language

    @property
    def n_inits(self) -> int:
        return len(self.init_states)

    def reset_to(self, init_idx: int, settle: int = 10):
        self.env.reset()
        obs = self.env.set_init_state(self.init_states[init_idx % self.n_inits])
        for _ in range(settle):
            obs, *_ = self.env.step(DUMMY_ACTION)
        return obs

    def step(self, a):
        return self.env.step(np.asarray(a, dtype=np.float64))

    def pos(self, name: str) -> np.ndarray:
        return np.array(self.base.sim.data.body_xpos[self.base.obj_body_id[name]])

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


class Tracker:
    """Per-step object interaction tracking. Stores the FIRST step at which each event happens (None = never),
    so success / touch rates at ANY horizon <= max_steps can be derived later from a single rollout."""

    LIFT_M, DISP_M, INB_STREAK = 0.05, 0.03, 5

    def __init__(self, lib: LiberoCF):
        self.lib, self.b = lib, lib.base
        self.gripper = self.b.robots[0].gripper
        self.names = lib.objects
        self.p0 = {n: lib.pos(n) for n in self.names}
        self.ev = {n: dict(touch=None, grasp=None, lift=None, disp=None, inb=None) for n in self.names}
        self._streak = {n: 0 for n in self.names}
        self.env_success_step = None
        st = self.b.object_states_dict
        self._region = st.get(f"{lib.basket}_contain_region")
        self._states = st

    def _in_basket(self, n) -> bool:
        try:
            r, o = self._region, self._states[n]
            return bool(r.check_contact(o) and r.check_contain(o))
        except Exception:  # fallback: xy near basket centre and low enough
            bp, op = self.lib.pos(self.lib.basket), self.lib.pos(n)
            return bool(np.linalg.norm(bp[:2] - op[:2]) < 0.06 and op[2] < bp[2] + 0.12)

    def update(self, t: int):
        b = self.b
        for n in self.names:
            e, obj = self.ev[n], b.get_object(n)
            if e["touch"] is None:
                try:
                    if b.check_contact(self.gripper, obj):
                        e["touch"] = t
                except Exception:
                    pass
            if e["grasp"] is None:
                try:
                    if b._check_grasp(gripper=self.gripper, object_geoms=obj):
                        e["grasp"] = t
                except Exception:
                    pass
            p = self.lib.pos(n)
            if e["lift"] is None and p[2] - self.p0[n][2] > self.LIFT_M:
                e["lift"] = t
            if e["disp"] is None and np.linalg.norm(p - self.p0[n]) > self.DISP_M:
                e["disp"] = t
            if e["inb"] is None:
                self._streak[n] = self._streak[n] + 1 if self._in_basket(n) else 0
                if self._streak[n] >= self.INB_STREAK:
                    e["inb"] = t - self.INB_STREAK + 1
        if self.env_success_step is None:
            try:
                if self.lib.env.check_success():
                    self.env_success_step = t
            except Exception:
                pass


# ----------------------------------------------------------------------------- rollout
ActFn = Callable[[dict, str, dict], np.ndarray]  # (raw_obs, instruction, ctx) -> chunk (T,7)


def run_episode(lib: LiberoCF, act_fn: ActFn, requested: str, init_idx: int, max_steps: int = 240,
                replan: int = 10, template: str = DEFAULT_TEMPLATE, instruction: Optional[str] = None,
                stop_on_faithful: bool = True, ctx_extra: Optional[dict] = None, frame_cb=None) -> dict:
    """Roll out one episode. Returns a log record (see vla_logs.py for the schema)."""
    instr = instruction or instruction_for(requested, template)
    obs = lib.reset_to(init_idx)
    trk = Tracker(lib)
    ctx = dict(lib=lib, requested=requested, original=lib.original, init_idx=init_idx, t=0, **(ctx_extra or {}))
    queue, t = [], 0
    while t < max_steps:
        if not queue:
            ctx["t"] = t
            chunk = np.asarray(act_fn(obs, instr, ctx))
            queue = [c for c in chunk[:replan]]
        a = np.clip(queue.pop(0), -1.0, 1.0)
        obs, _, _, _ = lib.step(a)
        t += 1
        trk.update(t)
        if frame_cb is not None:
            frame_cb(obs, t)
        if stop_on_faithful and trk.ev[requested]["inb"] is not None and requested != lib.original:
            break
        if stop_on_faithful and requested == lib.original and trk.env_success_step is not None:
            break
    return dict(
        suite=lib.suite, task_id=lib.task_id, task_name=lib.task_name, init_idx=init_idx,
        original=lib.original, requested=requested,
        role="original" if requested == lib.original else "distractor",
        instruction=instr, scene_objects=lib.objects, max_steps=max_steps, steps_run=t,
        env_success_step=trk.env_success_step, objs=trk.ev,
    )


class RunLogger:
    """Append-only JSONL. One line per episode; prints a running one-liner."""

    def __init__(self, path: str, meta: Optional[dict] = None, quiet: bool = False):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path, self.quiet, self.n, self.k = path, quiet, 0, 0
        if meta:
            with open(path + ".meta.json", "w") as f:
                json.dump(meta, f, indent=2, default=str)

    def log(self, rec: dict, **extra):
        rec = {**rec, **extra, "ts": time.time()}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        self.n += 1
        req = rec["objs"][rec["requested"]]
        ok = req["inb"] is not None
        self.k += int(ok)
        if not self.quiet:
            print(f"[{self.n:4d}] {rec.get('condition','?'):>14} task{rec['task_id']} init{rec['init_idx']:02d} "
                  f"req={rec['requested']:<22} faithful={'Y' if ok else 'n'} "
                  f"touch_req={req['touch']} touch_orig={rec['objs'][rec['original']]['touch']} "
                  f"(running faithful {self.k}/{self.n})", flush=True)
