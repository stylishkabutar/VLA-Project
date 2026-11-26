#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
training.py -- Options actor-critic on top of a frozen pi0.5 VLA (LIBERO)
==========================================================================

WHAT IS TRAINED
  The VLA (pi0.5, LeRobot port) is frozen. Three small networks are trained around it.

  OPTION  o = policy prompt (text)                      -- the ONLY thing the actor outputs

  STEERING VECTOR = EMBEDDING OF THE OPTION INSTRUCTION. It is not a separate actor output: it is the
  mean of the (frozen) SmolVLM token embeddings of the generated prompt, rescaled to rms 1. Changing
  the instruction therefore changes both what the VLA is told and how the policy network morphs the image.

  actor   (SmolVLM-500M)  sees the 2 camera views + the task text and generates the policy prompt
            (text). That text is (a) the VLA's language command and (b) after embedding, the
            steering vector fed to the policy network.
  policy network  (small CNN, FiLM-conditioned on the instruction embedding)  DETERMINISTIC
            image-to-image modulation f(views, emb(prompt)): per-colour-channel gain & bias on a
            coarse grid. The *modulated* views are what the VLA actually sees. Last layer is
            zero-initialised -> starts as the identity. It is part of the actor and is trained with
            the actor loss (gradient of Q through the modulated views).
  critic  (SmolVLM-256M + MLP head) sees the MODULATED views + task + option text and outputs
            * Q(s,o)       value of running option o from state s
            * beta(s,o)    probability that option o should stop at s
  (the steering vector is a function of the option text, so the critic does not need it as a
   separate input; it sees its effect in the modulated views.)

  Why this form (vs. a hypernetwork whose action would be the policy network's weights): the whole
  action space is just the instruction text, so there is no extra high-dimensional action to explore.

TIME STEP
  One time step = one VLA action chunk = `exec_steps` (10) simulator steps.
  Option 1 is the actor's first output at the start of the task. After every chunk the critic
  gives beta(s, o_current); the option is replaced (actor is called) iff beta > 0.5 OR the option
  has been running for --max_option_steps env steps. Same rule in training and eval.
  Reward = 1 on task success (from LIBERO), discount gamma per chunk, minus --step_cost for every chunk taken
  (a time penalty: finishing sooner is worth more, and a slow failure is worse than a fast one).

EPISODES
  Every task rollout is its own episode (own reward, return, length, success, own log row).
  One OUTER episode = one task-level episode for every task in the suite; the networks are
  updated once per outer episode on the batch of those task-level episodes.

LEARNING SIGNALS (all "standard actor-critic")
  Critic Q    : intra-option Bellman target
                  y = r + g * [ (1-b') Q(s',o) + b' V(s') ],  b' = realised switch at s',
                  V(s') ~ mean Q(s', fresh candidate options)
  Critic beta : option-critic termination objective = maximise the expected advantage gained by
                switching:  minimise  beta(s,o) * ( Q(s,o) - V(s) + switch_cost )   [no sampling needed]
                -> beta rises when a fresh option is worth more than the running one by > switch_cost
  Actor text  : policy gradient. Two candidate options are sampled at every state; the advantage
                is Q(c_i) - mean_j Q(c_j) (leave-one-out baseline).
  Policy net  : part of the actor. The critic sees the modulated views, so we ascend
                Q(f(views, emb(text)), text): the gradient flows through the (frozen) critic into the
                policy network's weights (deterministic-policy-gradient style, no sampling noise).

PIPELINE PER RUN
  0. initial stage (all before RL starts, so RL begins from the VLA's own performance):
       a) --warmup_episodes identity episodes: task text as prompt, no modulation (baseline SR)
       b) --explore_episodes episodes with RANDOM image modulations (identity prompt), so the critic
          sees what modulated views do to success
       c) critic pre-training on (a)+(b) by Monte-Carlo returns
       d) actor supervised warm-start: learn to emit the task text
       e) policy-network initialisation: --mod_init_steps steps of ascending the pre-trained critic,
          anchored to the identity by an L2 penalty (--mod_l2) so the VLA stays in-distribution
  1. eval at 0 training episodes  -> logs/eval/eval_after_00000_train_episodes.json
  2. loop: training episode = one rollout of EVERY task (sub-episodes), then one update.
     Eval every --eval_every episodes (all tasks, --eval_episodes init states), checkpoint every
     --ckpt_every episodes, stop gracefully before the PBS wall time (exit code 3 = resubmit).
  3. at the end: final eval + example videos (videos/final/*.mp4).

FILES WRITTEN (under <root>/runs/<run_name>/)
  logs/train/task_XX.csv                    per-task, per-episode training log
  logs/train_summary.csv                    per-episode aggregate (SR, losses, Q, beta, ...)
  logs/eval/eval_after_NNNNN_train_episodes.{json,csv}
  logs/eval_summary.csv
  ckpt/latest.pt, ckpt/prev.pt, ckpt/final.pt
  videos/final/task_XX_{success|fail}.mp4

USAGE
  python training.py --smoke                  # 2 tasks, tiny horizon: checks the whole pipeline in minutes
  python training.py --run_name run1          # real run (resumes automatically)
  python training.py --run_name run1 --mode video   # videos from the latest checkpoint
  python training.py --run_name run1 --mode eval    # eval of the latest checkpoint
"""
import argparse
import csv
import json
import math
import os
import signal
import sys
import textwrap
import time
import traceback
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
ACTOR_Q = "Task: {t}\nWrite the next instruction for the robot arm."
CRITIC_Q = "Task: {t}\nCurrent instruction: {p}\nHow well is the task going?"


# =============================================================================
# 0. Arguments
# =============================================================================
def get_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # ---- where things live
    p.add_argument("--root", default="/scratch/ep23b040")
    p.add_argument("--run_name", default="run1")
    p.add_argument("--mode", default="train", choices=["train", "eval", "video", "baseline", "baseline_eval"],
                   help="baseline = pure frozen VLA (task text as prompt, no actor/critic/modulation): pipeline sanity check")
    p.add_argument("--vla", default="pi05", choices=["pi05", "pi0"])
    p.add_argument("--vla_path", default=None)
    p.add_argument("--actor_path", default=None)
    p.add_argument("--critic_path", default=None)
    # ---- environment
    p.add_argument("--suite", default="libero_10", choices=["libero_10", "libero_goal", "libero_spatial", "libero_object"],
                   help="libero_10 = the real long-horizon suite; libero_goal = same scene, language-critical")
    p.add_argument("--n_tasks", type=int, default=10)
    p.add_argument("--num_envs", type=int, default=5, help="parallel simulators (RAM: ~2 GB each). 10 = all tasks at once")
    p.add_argument("--exec_steps", type=int, default=10, help="env steps executed per VLA chunk (LeRobot LIBERO uses 10)")
    p.add_argument("--max_steps", type=int, default=None, help="default: per-suite horizon")
    p.add_argument("--max_option_steps", type=int, default=150, help="force a new option after this many env steps")
    p.add_argument("--train_init_lo", type=int, default=10, help="train init states are drawn from [lo,50); eval uses [0,eval_episodes)")
    p.add_argument("--seed", type=int, default=0)
    # ---- schedule
    p.add_argument("--max_episodes", type=int, default=600)
    p.add_argument("--warmup_episodes", type=int, default=5)
    p.add_argument("--explore_episodes", type=int, default=3, help="initial episodes with random image modulations")
    p.add_argument("--explore_sigma", type=float, default=0.5, help="std of the random pre-tanh modulation params")
    p.add_argument("--mod_init_steps", type=int, default=100, help="policy-net initialisation steps through the pre-trained critic")
    p.add_argument("--mod_l2", type=float, default=0.1, help="anchor: penalty on |m|^2 keeps the modulation near identity")
    p.add_argument("--eval_every", type=int, default=40)
    p.add_argument("--eval_episodes", type=int, default=5, help="eval rollouts per task at each eval point (5-10)")
    p.add_argument("--ckpt_every", type=int, default=10)
    p.add_argument("--wall_hours", type=float, default=45.0, help="per-job budget; leave ~2h of the 47h for the last episode+save")
    p.add_argument("--max_total_hours", type=float, default=90.0, help="cumulative cap over all resumed jobs (<96h)")
    # ---- model
    p.add_argument("--actor_img", type=int, default=384, help="multiple of 64")
    p.add_argument("--critic_img", type=int, default=256, help="multiple of 64")
    p.add_argument("--max_new_tokens", type=int, default=24)
    p.add_argument("--text_temp", type=float, default=1.3, help="sampling temperature of the actor text (training rollouts only; eval is greedy)")
    p.add_argument("--text_top_p", type=float, default=1.0, help="nucleus cutoff for actor sampling; <1 makes a sharp actor fully deterministic")
    p.add_argument("--vla_denoise_steps", type=int, default=10)
    p.add_argument("--mod_grid", type=int, default=4)
    p.add_argument("--mod_gain", type=float, default=0.15, help="max relative gain change")
    p.add_argument("--mod_bias", type=float, default=0.08, help="max additive bias")
    # ---- RL
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--step_cost", type=float, default=0.01,
                   help="time penalty subtracted from the reward at EVERY chunk (10 env steps). 0 = old behaviour (reward only at success). "
                        "Must satisfy step_cost * (horizon / exec_steps) < 1 so that any success still beats any failure")
    p.add_argument("--switch_cost", type=float, default=0.02)
    p.add_argument("--beta_weight", type=float, default=5.0, help="weight of the termination loss")
    p.add_argument("--lr_critic", type=float, default=3e-5)
    p.add_argument("--lr_actor", type=float, default=1e-5)
    p.add_argument("--lr_mod", type=float, default=3e-4)
    p.add_argument("--critic_epochs", type=int, default=2)
    p.add_argument("--critic_bs", type=int, default=16)
    p.add_argument("--actor_states", type=int, default=64, help="states sampled per episode for the actor update")
    p.add_argument("--actor_bs", type=int, default=8)
    p.add_argument("--ent_text", type=float, default=0.02)
    p.add_argument("--mod_q_coef", type=float, default=1.0, help="weight of -Q in the policy-network loss")
    p.add_argument("--sft_steps", type=int, default=50, help="warm-start: actor learns to emit the task text")
    p.add_argument("--critic_warm_epochs", type=int, default=3)
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end test")
    a = p.parse_args()

    a.vla_path = a.vla_path or f"{a.root}/models/" + ("pi05_libero_finetuned_v044" if a.vla == "pi05" else "pi0_libero_finetuned")
    a.actor_path = a.actor_path or f"{a.root}/models/SmolVLM-500M-Instruct"
    a.critic_path = a.critic_path or f"{a.root}/models/SmolVLM-256M-Instruct"
    a.max_steps = a.max_steps or MAX_STEPS[a.suite]
    if a.smoke:
        a.n_tasks, a.num_envs, a.max_steps = 2, 2, 40
        a.warmup_episodes, a.sft_steps, a.critic_warm_epochs = 1, 2, 1
        a.explore_episodes, a.mod_init_steps = 1, 2
        a.max_episodes, a.eval_every, a.eval_episodes, a.ckpt_every = 2, 1, 1, 1
        a.actor_states, a.critic_epochs, a.run_name = 8, 1, "smoke"
    max_chunks = -(-a.max_steps // a.exec_steps)
    if a.step_cost < 0 or a.step_cost * max_chunks >= 1.0:
        p.error(f"--step_cost {a.step_cost} too large: step_cost * max_chunks = {a.step_cost * max_chunks:.2f} must be < 1 "
                f"(otherwise a slow success would be worth less than a failure)")
    return a


# =============================================================================
# 1. Small helpers
# =============================================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def chunks(seq, n):
    seq = list(seq)
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# =============================================================================
# 2. LIBERO simulators, one subprocess per slot (lock-step batching across tasks)
# =============================================================================
def _quat2axisangle(quat):
    q = np.array(quat, dtype=np.float64).copy()
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - q[3] ** 2)
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def _env_worker(conn, suite, res, seed):
    """Runs in its own process. Protocol: recv (cmd, arg) -> send reply."""
    try:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
        _orig_load = torch.load      # LIBERO init-state files need weights_only=False on torch>=2.6
        torch.load = lambda *a, **k: _orig_load(*a, **{**k, "weights_only": False})
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        bench = benchmark.get_benchmark_dict()[suite]()
        env, cur, init_states, lang = None, None, None, None

        def proc(obs):
            # same preprocessing as openpi/LeRobot LIBERO evaluation: rotate images 180 deg,
            # 8-d state = eef pos (3) + eef axis-angle (3) + gripper qpos (2)
            agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            state = np.concatenate([obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"]]).astype(np.float32)
            return agent, wrist, state

        while True:
            cmd, arg = conn.recv()
            if cmd == "close":
                break
            if cmd == "set_task":
                if arg != cur:
                    if env is not None:
                        env.close()
                    task = bench.get_task(arg)
                    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=res, camera_widths=res)
                    env.seed(seed + arg)
                    init_states = bench.get_task_init_states(arg)
                    lang, cur = task.language, arg
                conn.send(lang)
            elif cmd == "reset":
                env.reset()
                obs = env.set_init_state(init_states[arg % len(init_states)])
                for _ in range(10):      # let objects settle (standard LIBERO eval practice)
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                conn.send(proc(obs))
            elif cmd == "step":
                chunk, record = arg
                total, done, frames, n = 0.0, False, [], 0
                obs = None
                for act in chunk:
                    obs, rew, done, _ = env.step(np.clip(act, -1, 1).tolist())
                    total += float(rew)
                    n += 1
                    if record:
                        frames.append(np.stack([np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
                                                np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])]))
                    if done:
                        break
                conn.send((proc(obs), total, bool(done), n, frames))
    except Exception:
        conn.send(("__error__", traceback.format_exc()))


class EnvPool:
    def __init__(self, n, suite, res=256, seed=0):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n):
            parent, child = ctx.Pipe()
            pr = ctx.Process(target=_env_worker, args=(child, suite, res, seed + 100 * i), daemon=True)
            pr.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(pr)

    def send(self, i, cmd, arg=None):
        self.conns[i].send((cmd, arg))

    def recv(self, i):
        msg = self.conns[i].recv()
        if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "__error__":
            raise RuntimeError("env worker crashed:\n" + msg[1])
        return msg

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass


# =============================================================================
# 3. The frozen VLA (LeRobot pi0.5 / pi0)
# =============================================================================
class VLA:
    def __init__(self, a, device):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        if a.vla == "pi05":
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy as Policy
        else:
            from lerobot.policies.pi0.modeling_pi0 import PI0Policy as Policy
        cfg = PreTrainedConfig.from_pretrained(a.vla_path)
        # V100 has no bf16 tensor cores -> run the VLA in fp32 (fits easily in 32 GB)
        for k, v in dict(device=str(device), dtype="float32", compile_model=False, n_action_steps=a.exec_steps).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if hasattr(cfg, "num_inference_steps"):
            cfg.num_inference_steps = a.vla_denoise_steps
        self.policy = Policy.from_pretrained(a.vla_path, config=cfg).to(device).eval()
        self.policy.requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=a.vla_path)
        self.n = a.exec_steps
        self._dbg = True                                     # print one-time sanity statistics on the first call
        log("VLA dtype:", next(self.policy.parameters()).dtype,
            "| pre steps:", [type(x).__name__ for x in getattr(self.pre, "steps", [])],
            "| post steps:", [type(x).__name__ for x in getattr(self.post, "steps", [])])

    @torch.no_grad()
    def act(self, agent, wrist, state, tasks):
        """agent/wrist: (B,3,256,256) float in [0,1]; state: (B,8); tasks: list[str] -> (B,n,7) numpy"""
        batch = {"observation.images.image": agent.float().contiguous(),
                 "observation.images.image2": wrist.float().contiguous(),
                 "observation.state": state.float(),
                 "task": list(tasks)}
        batch = self.pre(batch)
        chunk = self.policy.predict_action_chunk(batch)      # (B, 50, 7), normalised
        raw = chunk
        chunk = self.post(chunk)                             # un-normalise
        if self._dbg:                                        # one-time sanity print: is the pipeline sane?
            self._dbg = False
            f = lambda x: " ".join(f"{v:+.2f}" for v in x.float().flatten().tolist())
            log(f"VLA DEBUG | prompt: '{tasks[0]}'",
                f"\n   agent img mean/std {agent.float().mean():.3f}/{agent.float().std():.3f} | wrist {wrist.float().mean():.3f}/{wrist.float().std():.3f}  (std~0 => black frames: EGL/rendering problem)",
                f"\n   raw state     : {f(state[0])}",
                f"\n   normed state  : {f(batch['observation.state'][0][:8])}",
                f"\n   model chunk (normalised) shape {tuple(raw.shape)}, first step: {f(raw[0, 0])}",
                f"\n   final chunk   (un-normalised) first step: {f(chunk[0, 0])}   (LIBERO actions should be roughly within [-1, 1])")
        return chunk[:, :self.n].float().cpu().numpy()


# =============================================================================
# 4. SmolVLM-based actor and critic
# =============================================================================
class VLMBase(nn.Module):
    """SmolVLM wrapper. Images are resized/normalised on the GPU and the <image> placeholders are
    expanded by hand, so there is no slow CPU image processing in the rollout loop."""

    def __init__(self, path, img_size, device):
        super().__init__()
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(path)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"                       # last position = last real token
        self.vlm = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=torch.float32)
        self.vlm.model.vision_model.requires_grad_(False)    # frozen vision tower: 3x cheaper backward
        cfg = self.vlm.config
        patch, scale = cfg.vision_config.patch_size, cfg.scale_factor
        assert img_size % (patch * scale) == 0, f"img size must be a multiple of {patch * scale}"
        n_tok = (img_size // patch) ** 2 // scale ** 2       # image tokens per view
        self.img_size = img_size
        self.img_str = "<fake_token_around_image><global-img>" + "<image>" * n_tok + "<fake_token_around_image>"
        self.eos_id = self.tok.convert_tokens_to_ids("<end_of_utterance>")
        if self.eos_id is None or self.eos_id == self.tok.unk_token_id:
            self.eos_id = self.tok.eos_token_id
        self.dev = device

    def build(self, views, texts):
        """views: uint8 (N,2,H,W,3) numpy; texts: list[str] -> model inputs on self.dev"""
        if isinstance(views, np.ndarray):                    # raw uint8 camera frames (N,2,H,W,3)
            v = torch.as_tensor(views).to(self.dev).permute(0, 1, 4, 2, 3).float() / 255.0
        else:                                                # float (N,2,3,H,W) in [0,1], e.g. modulated views
            v = views.to(self.dev).float()
        N = v.shape[0]
        v = v.flatten(0, 1)
        if v.shape[-1] != self.img_size:
            v = F.interpolate(v, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False, antialias=True)
        pv = ((v - 0.5) / 0.5).view(N, 2, 3, self.img_size, self.img_size)
        prompts = []
        for t in texts:
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": t}]}]
            s = self.proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
            prompts.append(s.replace("<image>", self.img_str))
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
        am = enc["attention_mask"]
        return dict(input_ids=enc["input_ids"], attention_mask=am, pixel_values=pv,
                    position_ids=(am.cumsum(-1) - 1).clamp(min=0))


class Actor(VLMBase):
    """views+task -> option text. Also provides the steering vector = embedding of an instruction."""

    def __init__(self, path, img_size, max_new, temp, device, top_p=1.0):
        super().__init__(path, img_size, device)
        self.max_new, self.temp, self.top_p = max_new, temp, top_p
        # frozen copy of the token-embedding table (the trainable one drifts during RL; the steering
        # vector of a given instruction must stay fixed)
        self.register_buffer("emb_table", self.vlm.get_input_embeddings().weight.detach().clone(), persistent=False)
        self.emb_dim = self.emb_table.shape[1]

    @torch.no_grad()
    def embed(self, texts):
        """Steering vector = embedding of the instruction: mean frozen token embedding, rescaled to rms 1.
        texts: list[str] -> (N, emb_dim) float, CPU."""
        enc = self.tok(list(texts), add_special_tokens=False, padding=True, return_tensors="pt").to(self.dev)
        m = enc["attention_mask"].unsqueeze(-1).float()
        e = (self.emb_table[enc["input_ids"]] * m).sum(1) / m.sum(1).clamp(min=1)
        return (F.normalize(e, dim=-1) * math.sqrt(e.shape[-1])).float().cpu()

    def gen_mask(self, ids):
        """1 for generated tokens up to and including the first EOS."""
        is_eos = (ids == self.eos_id).long()
        return ((is_eos.cumsum(-1) - is_eos) == 0).float()

    def encode_targets(self, texts):
        ids = torch.full((len(texts), self.max_new), self.tok.pad_token_id, dtype=torch.long)
        for i, t in enumerate(texts):
            x = self.tok(t, add_special_tokens=False)["input_ids"][: self.max_new - 1] + [self.eos_id]
            ids[i, : len(x)] = torch.tensor(x)
        return ids

    @torch.no_grad()
    def act(self, views, tasks, k=1, greedy=False):
        """Sample k options per state. Output is env-major: [env0-c0, env0-c1, env1-c0, ...]."""
        views = np.repeat(views, k, axis=0)
        tasks = [t for t in tasks for _ in range(k)]
        inp = self.build(views, [ACTOR_Q.format(t=t) for t in tasks])
        kw = dict(max_new_tokens=self.max_new, eos_token_id=self.eos_id, pad_token_id=self.tok.pad_token_id)
        kw.update(dict(do_sample=False) if greedy else dict(do_sample=True, temperature=self.temp, top_p=self.top_p))
        gen = self.vlm.generate(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                                pixel_values=inp["pixel_values"], **kw)
        ids = gen[:, inp["input_ids"].shape[1]:]
        if ids.shape[1] < self.max_new:                      # pad to fixed length
            ids = F.pad(ids, (0, self.max_new - ids.shape[1]), value=self.tok.pad_token_id)
        texts = [s.strip() for s in self.tok.batch_decode(ids, skip_special_tokens=True)]
        texts = [s if s else t for s, t in zip(texts, tasks)]   # never feed an empty command
        return dict(texts=texts, z=self.embed(texts), ids=ids.cpu())   # z = steering vector = embedding of the text

    def evaluate(self, views, tasks, ids, mask, tempered=False):
        """Teacher-forced pass with grad: returns token log-probs and token entropies of the generated text.
        tempered=True: log-probs/entropy of the distribution the samples were DRAWN from (logits / temp) - used by the
        policy gradient so it is on-policy. The SFT warm-start keeps tempered=False (it fits the raw model)."""
        inp = self.build(views, [ACTOR_Q.format(t=t) for t in tasks])
        P = inp["input_ids"].shape[1]
        full = torch.cat([inp["input_ids"], ids], 1)
        am = torch.cat([inp["attention_mask"], mask.long()], 1)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        h = self.vlm.model(input_ids=full, attention_mask=am, pixel_values=inp["pixel_values"],
                           position_ids=pos).last_hidden_state
        lg = self.vlm.lm_head(h[:, P - 1:-1]).float()
        logp = F.log_softmax(lg / self.temp if tempered else lg, -1)
        tok_logp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        ent = -(logp.exp() * logp).sum(-1)
        return tok_logp, ent


class Critic(VLMBase):
    """modulated views + task + option text -> (Q, beta-logit)."""

    def __init__(self, path, img_size, device):
        super().__init__(path, img_size, device)
        H = self.vlm.config.text_config.hidden_size
        self.head = nn.Sequential(nn.Linear(H, 256), nn.GELU(), nn.Linear(256, 2))
        with torch.no_grad():
            self.head[-1].weight.mul_(0.1)
            self.head[-1].bias.copy_(torch.tensor([0.0, -2.5]))   # beta starts at ~8% per chunk

    def forward(self, views, tasks, prompts):
        inp = self.build(views, [CRITIC_Q.format(t=t, p=p) for t, p in zip(tasks, prompts)])
        h = self.vlm.model(**inp).last_hidden_state[:, -1]
        o = self.head(h.float())
        return o[:, 0], o[:, 1]


class Modulator(nn.Module):
    """The 'policy network': deterministic f(views, z) -> modulation parameters m, where the steering
    vector z is the embedding of the option instruction (dim = LM hidden size).
    m = per view, per colour channel, a gain and a bias on a coarse grid (bilinearly upsampled).
    z enters through a learned projection + FiLM, so changing the instruction changes the output.
    Last layer is zero-initialised: the modulation starts as the identity. Trained by gradient
    through the critic (see actor_step)."""

    def __init__(self, emb_dim, grid, gain, bias):
        super().__init__()
        self.g, self.gain_s, self.bias_s = grid, gain, bias
        self.n = 2 * 2 * 3 * grid * grid                      # views x {gain,bias} x channels x grid^2
        self.cnn = nn.Sequential(nn.Conv2d(6, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.fc = nn.Linear(1024, 256)
        self.proj = nn.Linear(emb_dim, 128)                   # learned projection of the instruction embedding
        self.film = nn.Linear(128, 512)                       # ... enters the CNN features via FiLM
        self.out = nn.Linear(256, self.n)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, small, z):                              # small: (B,6,64,64) in [0,1]
        h = F.gelu(self.fc(self.cnn(small)))
        g, b = self.film(F.gelu(self.proj(z))).chunk(2, -1)
        return self.out(h * (1 + g) + b)

    def apply(self, imgs, m):                                 # imgs (B,2,3,H,W) in [0,1]
        B, V, _, H, W = imgs.shape
        m = m.view(B, V, 2, 3, self.g, self.g)
        gain = 1 + self.gain_s * torch.tanh(m[:, :, 0])
        bias = self.bias_s * torch.tanh(m[:, :, 1])
        up = lambda x: F.interpolate(x.reshape(B * V, 3, self.g, self.g), size=(H, W), mode="bilinear",
                                     align_corners=False).view(B, V, 3, H, W)
        return (imgs * up(gain) + up(bias)).clamp(0, 1)


# =============================================================================
# 5. The trainer: rollouts, updates, eval, videos, checkpoints
# =============================================================================
class Trainer:
    def __init__(self, a):
        self.a = a
        ngpu = torch.cuda.device_count()
        assert ngpu >= 1, "no GPU visible"
        torch.cuda.set_device(0)
        self.dev_vla = torch.device("cuda:0")                                  # frozen VLA (+ simulators' EGL)
        self.dev_rl = torch.device("cuda:1" if ngpu > 1 else "cuda:0")          # actor / critic / policy net
        self.n_tasks = a.n_tasks
        self.num_envs = min(a.num_envs, self.n_tasks)
        self.max_steps = a.max_steps
        self.rng = np.random.default_rng(a.seed)
        self.run = Path(a.root) / "runs" / a.run_name
        for d in ["logs/train", "logs/eval", "ckpt", "videos/final"]:
            (self.run / d).mkdir(parents=True, exist_ok=True)
        torch.manual_seed(a.seed)
        self.stop = False
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        self.job_t0 = time.time()
        self.st = dict(episode=0, hours=0.0, warmup_done=False, finished=False)

        log("starting simulators ...")
        self.pool = EnvPool(self.num_envs, a.suite, seed=a.seed)
        log("loading VLA", a.vla_path)
        self.vla = VLA(a, self.dev_vla)
        log("loading actor / critic")
        self.actor = Actor(a.actor_path, a.actor_img, a.max_new_tokens, a.text_temp, self.dev_rl, top_p=a.text_top_p).to(self.dev_rl)
        self.critic = Critic(a.critic_path, a.critic_img, self.dev_rl).to(self.dev_rl)
        self.mod = Modulator(self.actor.emb_dim, a.mod_grid, a.mod_gain, a.mod_bias).to(self.dev_rl)

        tr = lambda m: [p for p in m.parameters() if p.requires_grad]
        self.p_actor, self.p_critic = tr(self.actor) + tr(self.mod), tr(self.critic)      # policy net trains with the actor
        self.opt_actor = torch.optim.AdamW(
            [{"params": [p for p in self.actor.vlm.parameters() if p.requires_grad], "lr": a.lr_actor},
             {"params": self.mod.parameters(), "lr": a.lr_mod}], weight_decay=0.0)
        self.opt_critic = torch.optim.AdamW(
            [{"params": [p for p in self.critic.vlm.parameters() if p.requires_grad], "lr": a.lr_critic},
             {"params": self.critic.head.parameters(), "lr": a.lr_critic * 10}],
            weight_decay=0.0)
        self.scaler = {k: torch.cuda.amp.GradScaler() for k in ["actor", "critic"]}
        self.load_latest()

    # ------------------------------------------------------------------ utils
    def amp(self):
        return torch.autocast("cuda", dtype=torch.float16)

    def opt_step(self, loss, opt, params, key):
        opt.zero_grad(set_to_none=True)
        self.scaler[key].scale(loss).backward()
        self.scaler[key].unscale_(opt)
        gn = nn.utils.clip_grad_norm_(params, 1.0)
        self.scaler[key].step(opt)
        self.scaler[key].update()
        return float(gn)

    @staticmethod
    def set_grad(params, flag):
        for p in params:
            p.requires_grad_(flag)

    def mod_views(self, views, z, return_m=False):
        """Policy network: raw uint8 views (N,2,H,W,3) + steering vectors z = instruction embeddings (N,emb_dim)
        -> the views the VLA sees, float (N,2,3,H,W) in [0,1]. Differentiable w.r.t. the policy network."""
        dev = self.dev_rl
        imgs = torch.as_tensor(views).to(dev).permute(0, 1, 4, 2, 3).float() / 255.0
        small = F.interpolate(imgs.flatten(0, 1), size=(64, 64), mode="area").view(len(imgs), 6, 64, 64)
        m = self.mod(small, z.to(dev).float())
        out = self.mod.apply(imgs, m)
        return (out, m) if return_m else out

    @torch.no_grad()
    def critic_eval(self, views, tasks, prompts, z):
        mv = self.mod_views(views, z)
        with self.amp():
            q, bl = self.critic(mv, tasks, prompts)
        return q.float().cpu().numpy(), bl.float().cpu().numpy()

    # ------------------------------------------------------------------ option selection
    @torch.no_grad()
    def modulate(self, views, z, identity=False, random=False):
        """-> the views as the VLA sees them, float (N,2,3,H,W) in [0,1]."""
        if identity or random:
            imgs = torch.as_tensor(views).to(self.dev_rl).permute(0, 1, 4, 2, 3).float() / 255.0
            if random:                                        # explore stage: random modulation parameters
                imgs = self.mod.apply(imgs, torch.randn(len(imgs), self.mod.n, device=self.dev_rl) * self.a.explore_sigma)
            return imgs
        return self.mod_views(views, z)

    def decide(self, S, act, views, mode):
        """For every active env: keep the running option or ask the actor for a new one.
        Switch iff  beta(s, o) > 0.5,  or the option is older than --max_option_steps,  or no option
        exists yet (episode start: option 1). Same rule in train and eval."""
        a, B = self.a, len(act)
        tasks = [S[i]["task"] for i in act]
        cur = [S[i]["cur"] for i in act]                      # None at t=0, else dict(text, z)
        old = [S[i]["opt_steps"] for i in act]                # env steps the running option has been active
        ci = [j for j in range(B) if cur[j] is not None]
        out = [dict(has_cur=cur[j] is not None,
                    cur_text=cur[j]["text"] if cur[j] else None,
                    cur_z=cur[j]["z"] if cur[j] else None) for j in range(B)]

        if mode in ("warmup", "explore"):                     # prompt = task text, no switching
            ze = self.actor.embed(tasks)                      # steering vector = embedding of that text
            for j in range(B):
                out[j].update(text=tasks[j], z=ze[j], b=int(cur[j] is None), beta=0.0, q_cur=0.0, qc=np.zeros(2))
            return out

        if mode == "train":
            cand = self.actor.act(views, tasks, k=2)          # 2 fresh options per state: V(s) estimate + next option
            Vv = np.repeat(views, 2, axis=0)
            Tt = [t for t in tasks for _ in range(2)]
            Pp = list(cand["texts"])
            Zz = cand["z"]
            if ci:                                            # prepend (state, running option) pairs
                Vv = np.concatenate([views[ci], Vv])
                Tt = [tasks[j] for j in ci] + Tt
                Pp = [cur[j]["text"] for j in ci] + Pp
                Zz = torch.cat([torch.stack([cur[j]["z"] for j in ci]), Zz])
            q, bl = self.critic_eval(Vv, Tt, Pp, Zz)
            nc = len(ci)
            q_cur, beta = np.zeros(B), np.zeros(B)
            for k, j in enumerate(ci):
                q_cur[j], beta[j] = q[k], sigmoid(bl[k])
            qc = q[nc:].reshape(B, 2)
            for j in range(B):
                b = int(cur[j] is None or beta[j] > 0.5 or old[j] >= a.max_option_steps)
                out[j].update(b=b, beta=float(beta[j]), q_cur=float(q_cur[j]), qc=qc[j].copy(),
                              cand_ids=cand["ids"][2 * j:2 * j + 2].clone(), cand_texts=cand["texts"][2 * j:2 * j + 2],
                              text=cand["texts"][2 * j] if b else cur[j]["text"],
                              z=cand["z"][2 * j] if b else cur[j]["z"])
            return out

        # eval: greedy text, mean z; the actor is only called for envs that switch
        beta = np.zeros(B)
        if ci:
            _, bl = self.critic_eval(views[ci], [tasks[j] for j in ci], [cur[j]["text"] for j in ci],
                                     torch.stack([cur[j]["z"] for j in ci]))
            for k, j in enumerate(ci):
                beta[j] = sigmoid(bl[k])
        sw = [j for j in range(B) if cur[j] is None or beta[j] > 0.5 or old[j] >= a.max_option_steps]
        chosen = {}
        if sw:
            cand = self.actor.act(views[sw], [tasks[j] for j in sw], k=1, greedy=True)
            for k, j in enumerate(sw):
                chosen[j] = (cand["texts"][k], cand["z"][k])
        for j in range(B):
            text, z = chosen[j] if j in chosen else (cur[j]["text"], cur[j]["z"])
            out[j].update(text=text, z=z, b=int(j in chosen), beta=float(beta[j]))
        return out

    # ------------------------------------------------------------------ rollouts
    @torch.no_grad()
    def rollout(self, task_ids, init_idxs, mode, record=False):
        """Run len(task_ids) <= num_envs INDEPENDENT task-level episodes in lock-step (one per task).
        mode: 'warmup' (identity) | 'explore' (random modulation) | 'train' | 'eval' (deterministic)."""
        a, pool, n = self.a, self.pool, len(task_ids)
        for i, t in enumerate(task_ids):
            pool.send(i, "set_task", t)
        langs = [pool.recv(i) for i in range(n)]
        for i in range(n):
            pool.send(i, "reset", int(init_idxs[i]))
        obs = [pool.recv(i) for i in range(n)]
        S = [dict(tid=task_ids[i], task=langs[i], obs=obs[i], t=0, done=False, success=False, steps=None,
                  cur=None, opt_steps=0, n_chunks=0, traj=[], n_switch=0, betas=[], texts=[], opt_log=[], vid=[],
                  init=int(init_idxs[i])) for i in range(n)]

        while True:
            act = [i for i in range(n) if not S[i]["done"]]
            if not act:
                break
            views = np.stack([np.stack([S[i]["obs"][0], S[i]["obs"][1]]) for i in act])       # (B,2,256,256,3)
            states = np.stack([S[i]["obs"][2] for i in act])
            dec = self.decide(S, act, views, mode)
            mods = self.modulate(views, torch.stack([d["z"] for d in dec]), identity=(mode == "warmup"), random=(mode == "explore"))
            chunk = self.vla.act(mods[:, 0].to(self.dev_vla), mods[:, 1].to(self.dev_vla),
                                 torch.from_numpy(states).to(self.dev_vla), [d["text"] for d in dec])
            mod_u8 = (mods.permute(0, 1, 3, 4, 2) * 255).round().byte().cpu().numpy() if record else None      # (B,2,H,W,3)

            for j, i in enumerate(act):
                pool.send(i, "step", (chunk[j][: self.max_steps - S[i]["t"]], record))
            for j, i in enumerate(act):
                s, d = S[i], dec[j]
                o2, rew, done, nex, frames = pool.recv(i)
                if d["b"]:                                    # a new option started with this chunk
                    if s["cur"] is not None:
                        s["n_switch"] += 1
                    s["texts"].append(d["text"])
                    s["opt_log"].append([s["t"], d["text"]])      # [env step the option started at, its prompt]
                    s["opt_steps"] = 0
                s["betas"].append(d["beta"])
                s["cur"] = dict(text=d["text"], z=d["z"])
                if record:
                    s["vid"].append((frames, mod_u8[j], d["text"], d["beta"], d["b"]))
                s["t"] += nex
                s["opt_steps"] += nex
                s["n_chunks"] += 1
                trunc = (not done) and s["t"] >= self.max_steps
                if mode in ("train", "warmup", "explore"):
                    tr = dict(views=views[j].copy(), task=s["task"], text=d["text"], z=d["z"], b=d["b"], has_cur=d["has_cur"],
                              cur_text=d["cur_text"], cur_z=d["cur_z"], beta=d["beta"], q_cur=d["q_cur"], qc=d["qc"],
                              r=float(rew > 0) - self.a.step_cost, d=int(done or trunc))
                    if mode == "train":
                        tr.update(cand_ids=d["cand_ids"], cand_texts=d["cand_texts"])
                    if mode == "explore":                     # critic must see the views the VLA actually got
                        tr["mv"] = (mods[j].permute(0, 2, 3, 1) * 255).round().byte().cpu().numpy()
                    s["traj"].append(tr)
                s["obs"] = o2
                if done:
                    s["done"], s["success"], s["steps"] = True, True, s["t"]
                elif trunc:
                    s["done"], s["steps"] = True, self.max_steps
        return S

    def add_targets(self, traj, mode):
        """Per-transition learning targets, from the critic values stored at rollout time."""
        a = self.a
        if mode in ("warmup", "explore"):                     # Monte-Carlo return of the executed behaviour
            G = 0.0                                           # discounted return-to-go of the shaped reward (success bonus - step cost)
            for t in reversed(traj):
                G = t["r"] + a.gamma * G
                t["y"] = G
            return
        for j, t in enumerate(traj):
            v = 0.5 * (t["qc"][0] + t["qc"][1])               # V(s) ~ mean Q over fresh candidate options
            # termination objective coefficient: beta is pushed UP iff  V(s) - Q(s,o) > switch_cost
            t["beta_coef"] = float(t["q_cur"] - v + a.switch_cost) if t["has_cur"] else None
            if t["d"]:
                t["y"] = t["r"]
            else:                                             # intra-option Bellman backup with the realised switch b'
                nx = traj[j + 1]
                vn = 0.5 * (nx["qc"][0] + nx["qc"][1])
                t["y"] = t["r"] + a.gamma * ((1 - nx["b"]) * nx["q_cur"] + nx["b"] * vn)

    # ------------------------------------------------------------------ updates
    def critic_step(self, mb, use_beta):
        dev = self.dev_rl
        views = np.stack([x["views"] for x in mb])
        tasks = [x["task"] for x in mb]
        z = torch.stack([x["z"] for x in mb])
        y = torch.tensor([x["y"] for x in mb], device=dev, dtype=torch.float32)
        with torch.no_grad():
            mv = self.mod_views(views, z)                     # what the VLA saw (policy net is not trained here)
            for k, x in enumerate(mb):                        # explore-stage data: use the stored random modulation
                if x.get("mv") is not None:
                    mv[k] = torch.as_tensor(x["mv"]).to(dev).permute(0, 3, 1, 2).float() / 255.0
        with self.amp():
            q, bl = self.critic(mv, tasks, [x["text"] for x in mb])
        q = q.float()
        loss = F.smooth_l1_loss(q, y)
        out = {"q_loss": loss.item(), "q_mean": q.mean().item()}
        has = [k for k, x in enumerate(mb) if x["has_cur"]]
        if use_beta and has:
            bl = bl.float().clone()
            sw = [k for k in has if mb[k]["b"] == 1]          # option changed -> beta needs the *old* option as input
            if sw:
                zc = torch.stack([mb[k]["cur_z"] for k in sw])
                with torch.no_grad():
                    mvc = self.mod_views(views[sw], zc)
                with self.amp():
                    _, bl2 = self.critic(mvc, [tasks[k] for k in sw], [mb[k]["cur_text"] for k in sw])
                bl[sw] = bl2.float()
            coef = torch.tensor([mb[k]["beta_coef"] for k in has], device=dev, dtype=torch.float32)
            lb = (torch.sigmoid(bl[has]) * coef).mean()       # minimise beta*(Q - V + cost): maximise expected advantage of switching
            loss = loss + self.a.beta_weight * lb
            out["beta_loss"] = lb.item()
        out["gnorm_c"] = self.opt_step(loss, self.opt_critic, self.p_critic, "critic")
        return out

    def actor_step(self, mb):
        """Actor = text policy + policy network. Text: policy gradient. Policy network: ascend Q."""
        a = self.a
        views = np.repeat(np.stack([x["views"] for x in mb]), 2, axis=0)
        tasks = [x["task"] for x in mb for _ in range(2)]
        texts = [t for x in mb for t in x["cand_texts"]]
        ids = torch.cat([x["cand_ids"] for x in mb]).to(self.dev_rl)                           # (2B,L)
        mask = self.actor.gen_mask(ids)
        with self.amp():
            tok_logp, ent = self.actor.evaluate(views, tasks, ids, mask, tempered=True)
        z = self.actor.embed(texts)                                                            # steering vectors (fixed given the text)
        mv, m = self.mod_views(views, z, return_m=True)                                        # policy network (differentiable)
        with self.amp():
            q, _ = self.critic(mv, tasks, texts)                                               # critic params frozen here
        q = q.float().view(-1, 2)
        adv = (q - q.mean(1, keepdim=True)).detach().view(-1)                                  # leave-one-out baseline
        adv = adv / max(adv.std().item(), 0.05)
        lp = (tok_logp * mask).sum(1) / mask.sum(1).clamp(min=1)
        ent_t = (ent * mask).sum() / mask.sum().clamp(min=1)
        loss_text = -(adv * lp).mean()                                                         # text: policy gradient
        loss_q = -a.mod_q_coef * q.mean()                                                      # policy net: ascend Q (grad reaches only it)
        loss = loss_text + loss_q + a.mod_l2 * (m ** 2).mean() - a.ent_text * ent_t
        gn = self.opt_step(loss, self.opt_actor, self.p_actor, "actor")
        return {"actor_text_loss": loss_text.item(), "mod_q_loss": loss_q.item(), "text_entropy": ent_t.item(),
                "mod_abs_m2": (m ** 2).mean().item(), "gnorm_a": gn}

    def update(self, D):
        a, n, st = self.a, len(D), defaultdict(list)
        add = lambda d: [st[k].append(v) for k, v in d.items()]
        # 1) critic: Q (intra-option Bellman) and beta (termination objective)
        for _ in range(a.critic_epochs):
            for idx in chunks(self.rng.permutation(n), a.critic_bs):
                add(self.critic_step([D[k] for k in idx], use_beta=True))
        # 2) actor text (policy gradient) + actor z and policy network (gradient of Q through frozen critic)
        self.set_grad(self.p_critic, False)
        for idx in chunks(self.rng.choice(n, size=min(a.actor_states, n), replace=False), a.actor_bs):
            add(self.actor_step([D[k] for k in idx]))
        self.set_grad(self.p_critic, True)
        return {k: float(np.mean(v)) for k, v in st.items()}

    def warmup(self):
        a = self.a
        log(f"warm-up: {a.warmup_episodes} identity-option episodes (pure VLA baseline)")
        D = []
        for w in range(a.warmup_episodes):
            for wave in chunks(range(self.n_tasks), self.num_envs):
                init = [int(self.rng.integers(a.train_init_lo, 50)) for _ in wave]
                for r in self.rollout(list(wave), init, "warmup"):
                    self.add_targets(r["traj"], "warmup")
                    D += r["traj"]
                    self.log_task(0, "warmup", r, extra={"warmup_idx": w})
        log(f"explore stage: {a.explore_episodes} episodes with random image modulations")
        for w in range(a.explore_episodes):
            for wave in chunks(range(self.n_tasks), self.num_envs):
                init = [int(self.rng.integers(a.train_init_lo, 50)) for _ in wave]
                for r in self.rollout(list(wave), init, "explore"):
                    self.add_targets(r["traj"], "explore")
                    D += r["traj"]
                    self.log_task(0, "explore", r, extra={"warmup_idx": w})
        log(f"initial data: {len(D)} transitions. Critic Monte-Carlo pre-training ...")
        for ep in range(a.critic_warm_epochs):
            losses = []
            for idx in chunks(self.rng.permutation(len(D)), a.critic_bs):
                losses.append(self.critic_step([D[k] for k in idx], use_beta=False)["q_loss"])
            log(f"  critic warm epoch {ep}: q_loss {np.mean(losses):.4f}")
        log("actor supervised warm-start (emit the task text) ...")
        for s in range(a.sft_steps):
            idx = self.rng.choice(len(D), size=min(8, len(D)), replace=False)
            mb = [D[k] for k in idx]
            ids = self.actor.encode_targets([x["task"] for x in mb]).to(self.dev_rl)
            mask = self.actor.gen_mask(ids)
            with self.amp():
                lp, _ = self.actor.evaluate(np.stack([x["views"] for x in mb]), [x["task"] for x in mb], ids, mask)
            loss = -(lp * mask).sum() / mask.sum()
            self.opt_step(loss, self.opt_actor, self.p_actor, "actor")
            if s % 50 == 0:
                log(f"  sft step {s}: nll/token {loss.item():.3f}")
        mb = D[: min(4, len(D))]
        g = self.actor.act(np.stack([x["views"] for x in mb]), [x["task"] for x in mb], k=1, greedy=True)
        for x, t in zip(mb, g["texts"]):
            log(f"  actor greedy check | task: '{x['task']}'  ->  prompt: '{t}'")
        self.mod_init(D)
        self.st["warmup_done"] = True

    def mod_init(self, D):
        """Policy-network initial stage: ascend the pre-trained critic with the steering vector = embedding of the
        (task-text) options seen so far, anchored to the identity so the VLA's inputs stay in-distribution."""
        a = self.a
        log(f"policy-network initialisation: {a.mod_init_steps} steps")
        self.set_grad(self.p_critic, False)
        for s in range(a.mod_init_steps):
            idx = self.rng.choice(len(D), size=min(16, len(D)), replace=False)
            mb = [D[k] for k in idx]
            z = self.actor.embed([x["text"] for x in mb])
            mv, m = self.mod_views(np.stack([x["views"] for x in mb]), z, return_m=True)
            with self.amp():
                q, _ = self.critic(mv, [x["task"] for x in mb], [x["text"] for x in mb])
            loss = -q.float().mean() + a.mod_l2 * (m ** 2).mean()
            self.opt_step(loss, self.opt_actor, self.p_actor, "actor")
            if s % 25 == 0:
                log(f"  mod-init step {s}: Q {q.float().mean().item():.3f} | |m|^2 {(m ** 2).mean().item():.4f}")
        self.set_grad(self.p_critic, True)

    # ------------------------------------------------------------------ logging
    def log_task(self, ep, phase, r, extra=None):
        """One row per TASK-LEVEL episode: its own reward / return / length."""
        self.st["task_episodes"] = self.st.get("task_episodes", 0) + 1
        g, c, n = self.a.gamma, self.a.step_cost, r["n_chunks"]
        disc_ret = g ** (n - 1) if r["success"] else 0.0
        cost_sum = c * (n if g >= 1.0 else (1 - g ** n) / (1 - g))
        shaped_ret = disc_ret - cost_sum                       # what the critic is trained to predict at t=0
        row = dict(outer_episode=ep, task_episode=self.st["task_episodes"], phase=phase, init_state=r["init"],
                   success=int(r["success"]), reward=float(r["success"]), discounted_return=round(disc_ret, 4),
                   shaped_return=round(shaped_ret, 4), n_chunks=n,
                   length_env_steps=r["steps"], steps=r["steps"],
                   n_options=len(r["texts"]), n_switches=r["n_switch"],
                   mean_beta=float(np.mean(r["betas"])) if r["betas"] else 0.0,
                   options=json.dumps(r["opt_log"]), first_prompt=r["texts"][0] if r["texts"] else "", last_prompt=r["texts"][-1] if r["texts"] else "",
                   task=r["task"])
        row.update(extra or {})
        append_csv(self.run / "logs/train" / f"task_{r['tid']:02d}.csv", row)

    # ------------------------------------------------------------------ one training episode
    def train_episode(self):
        a, ep, t0 = self.a, self.st["episode"] + 1, time.time()
        D, res = [], []
        for wave in chunks(range(self.n_tasks), self.num_envs):
            init = [int(self.rng.integers(a.train_init_lo, 50)) for _ in wave]
            for r in self.rollout(list(wave), init, "train"):
                self.add_targets(r["traj"], "train")
                D += r["traj"]
                res.append(r)
                self.log_task(ep, "train", r)
        t_roll = time.time() - t0
        stats = self.update(D)
        succ = [r["success"] for r in res]
        row = dict(outer_episode=ep, success_rate=float(np.mean(succ)),
                   mean_steps_success=float(np.mean([r["steps"] for r in res if r["success"]])) if any(succ) else float("nan"),
                   mean_switches=float(np.mean([r["n_switch"] for r in res])),
                   mean_beta=float(np.mean([b for r in res for b in r["betas"]])),
                   n_transitions=len(D), rollout_s=round(t_roll, 1), total_s=round(time.time() - t0, 1))
        row.update({k: round(v, 5) for k, v in stats.items()})
        append_csv(self.run / "logs/train_summary.csv", row)
        log(f"episode {ep}: SR {row['success_rate']:.2f} | steps(succ) {row['mean_steps_success']:.0f} | "
            f"switches {row['mean_switches']:.1f} | q_loss {stats.get('q_loss', 0):.4f} | {row['total_s']:.0f}s")

    # ------------------------------------------------------------------ evaluation & videos
    def evaluate(self, after_eps, record=False, mode="eval"):
        """mode='eval': the trained system. mode='warmup': the plain frozen VLA (task text, identity modulation) on the
        SAME init states [0, eval_episodes) - the fair baseline for the comparison."""
        a = self.a
        prefix = "eval_after" if mode == "eval" else "baseline_eval"
        per_task = defaultdict(list)
        for e in range(a.eval_episodes):
            for wave in chunks(range(self.n_tasks), self.num_envs):
                for r in self.rollout(list(wave), [e] * len(wave), mode):
                    per_task[r["tid"]].append(dict(init_state=e, success=bool(r["success"]), steps=int(r["steps"]),
                                                   n_switches=r["n_switch"], prompts=r["texts"], options=r["opt_log"], task=r["task"]))
        summary = {}
        for tid, eps in sorted(per_task.items()):
            ok = [x for x in eps if x["success"]]
            summary[str(tid)] = dict(
                task=eps[0]["task"], success_rate=float(np.mean([x["success"] for x in eps])),
                mean_steps_success=float(np.mean([x["steps"] for x in ok])) if ok else None,
                mean_steps_all=float(np.mean([x["steps"] for x in eps])),
                mean_switches=float(np.mean([x["n_switches"] for x in eps])), episodes=eps)
        overall = float(np.mean([v["success_rate"] for v in summary.values()]))
        out = dict(after_training_episodes=after_eps, task_episodes_so_far=self.st.get("task_episodes", 0), suite=a.suite, eval_episodes_per_task=a.eval_episodes,
                   overall_success_rate=overall, tasks=summary)
        name = f"{prefix}_{after_eps:05d}_train_episodes"
        with open(self.run / "logs/eval" / f"{name}.json", "w") as f:
            json.dump(out, f, indent=1)
        for tid, v in summary.items():
            append_csv(self.run / "logs/eval" / f"{name}.csv",
                       dict(after_training_episodes=after_eps, task_id=tid, task=v["task"], success_rate=v["success_rate"],
                            mean_steps_success=v["mean_steps_success"], mean_steps_all=v["mean_steps_all"],
                            mean_switches=v["mean_switches"]))
        append_csv(self.run / ("logs/eval_summary.csv" if mode == "eval" else "logs/baseline_eval_summary.csv"),
                   dict(after_training_episodes=after_eps, overall_success_rate=overall))
        log(f"{'EVAL' if mode == 'eval' else 'BASELINE-EVAL'} after {after_eps} training episodes: SR {overall:.3f}  " +
            " ".join(f"t{k}:{v['success_rate']:.2f}" for k, v in summary.items()))
        return overall

    def make_videos(self, tag="final", mode="eval"):
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw
        vdir = self.run / "videos" / tag
        vdir.mkdir(parents=True, exist_ok=True)
        wins = []
        for wave in chunks(range(self.n_tasks), self.num_envs):
            for r in self.rollout(list(wave), [0] * len(wave), mode, record=True):
                wins.append(bool(r["success"]))
                frames, t_env, n_opt = [], 0, 0
                for fr_list, mod_img, text, beta, switched in r["vid"]:
                    n_opt += int(switched)
                    for f in fr_list:                         # f: raw cameras (2,H,W,3), one per env step
                        t_env += 1
                        canvas = Image.new("RGB", (512, 580))
                        d = ImageDraw.Draw(canvas)
                        head = f"[step {t_env} | option #{n_opt} | beta {beta:.2f}] VLA prompt: {text}"
                        d.text((4, 2), "\n".join(textwrap.wrap(head, 85)[:3]), fill=(255, 255, 0))
                        d.text((4, 44), "ENV CAMERAS (raw)   agentview | wrist", fill=(180, 180, 180))
                        d.text((4, 314), "WHAT THE VLA SEES (after policy network)   agentview | wrist", fill=(120, 255, 120))
                        canvas.paste(Image.fromarray(f[0]), (0, 58))
                        canvas.paste(Image.fromarray(f[1]), (256, 58))
                        canvas.paste(Image.fromarray(mod_img[0]), (0, 328))
                        canvas.paste(Image.fromarray(mod_img[1]), (256, 328))
                        frames.append(np.asarray(canvas))
                path = vdir / f"task_{r['tid']:02d}_{'success' if r['success'] else 'fail'}.mp4"
                imageio.mimsave(str(path), frames, fps=20, macro_block_size=1)
                log("video:", path, "| steps:", r["steps"], "| success:", bool(r["success"]))
        log(f"[{tag}] success {sum(wins)}/{len(wins)} tasks (init state 0)")

    # ------------------------------------------------------------------ checkpoints
    @staticmethod
    def _trainable_sd(m):
        names = {n for n, p in m.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in m.state_dict().items() if k in names}

    def save(self, name="latest"):
        d = self.run / "ckpt"
        ck = dict(actor=self._trainable_sd(self.actor), critic=self._trainable_sd(self.critic), mod=self.mod.state_dict(),
                  opt_actor=self.opt_actor.state_dict(), opt_critic=self.opt_critic.state_dict(),
                  scaler={k: v.state_dict() for k, v in self.scaler.items()}, st=self.st, args=vars(self.a))
        tmp = d / "tmp.pt"
        torch.save(ck, tmp)
        if name == "latest" and (d / "latest.pt").exists():
            os.replace(d / "latest.pt", d / "prev.pt")
        os.replace(tmp, d / f"{name}.pt")
        log(f"checkpoint saved: {d / (name + '.pt')}")

    def load_latest(self):
        p = self.run / "ckpt" / "latest.pt"
        if not p.exists():
            return
        log("resuming from", p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(ck["actor"], strict=False)
        self.critic.load_state_dict(ck["critic"], strict=False)
        self.mod.load_state_dict(ck["mod"])
        self.opt_actor.load_state_dict(ck["opt_actor"])
        self.opt_critic.load_state_dict(ck["opt_critic"])
        for k, v in ck["scaler"].items():
            self.scaler[k].load_state_dict(v)
        self.st = ck["st"]
        self.rng = np.random.default_rng(self.a.seed + 1000 * self.st["episode"])

    # ------------------------------------------------------------------ main loop
    def train(self):
        a, st = self.a, self.st
        if st["finished"]:
            log("run already finished; use --mode video / --mode eval")
            return 0
        if not st["warmup_done"]:
            self.warmup()
            self.evaluate(0)
            self.save()
        last = time.time()
        while st["episode"] < a.max_episodes and st["hours"] < a.max_total_hours:
            self.train_episode()
            st["episode"] += 1
            st["hours"] += (time.time() - last) / 3600
            last = time.time()
            ep = st["episode"]
            if ep % a.eval_every == 0:
                self.evaluate(ep)
                st["hours"] += (time.time() - last) / 3600
                last = time.time()
            if ep % a.ckpt_every == 0:
                self.save()
            if self.stop or (time.time() - self.job_t0) / 3600 > a.wall_hours:
                self.save()
                log("wall-clock budget reached -> checkpointed, exiting with code 3 (re-submit to continue)")
                return 3
        log("training finished -> final eval + videos")
        if st["episode"] % a.eval_every != 0:
            self.evaluate(st["episode"])
        self.save("final")
        st["finished"] = True
        self.save()
        self.make_videos("final")
        return 0


def main():
    a = get_args()
    tr = Trainer(a)
    code = 0
    try:
        if a.mode == "train":
            code = tr.train()
        elif a.mode == "eval":
            tr.evaluate(tr.st["episode"])
        elif a.mode == "baseline_eval":
            tr.evaluate(0, mode="warmup")                 # frozen VLA on the same eval init states as the RL evals
        elif a.mode == "baseline":
            tr.make_videos("baseline", mode="warmup")      # frozen VLA only: identity prompt, no modulation
        else:
            tr.make_videos("manual")
    finally:
        tr.pool.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
