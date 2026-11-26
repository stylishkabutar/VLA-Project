"""
scripted_expert.py -- APPROACH A data: valid counterfactual demonstrations in LIBERO-Object.

For every scene (task, init state) and every object in it, a waypoint controller picks THAT object and drops it in the
basket. A demo is kept only if the simulator confirms the requested object ended in the basket (replay-validated), so
"put milk in basket" is never supervised with a soup trajectory. The marker pixel of the target is stored per frame so
Approach C can draw it at train time.

  python scripted_expert.py --tasks 0 1 2 3 4 5 6 7 8 9 --inits 0 1 2 3 4 5 6 7 --out data/cf_demos
  -> data/cf_demos/t{task}_i{init}_{object}.npz  + data/cf_demos/yield.json (success rate per object/task)

TUNE FIRST: --grasp_dz / --hover / --lift_z are guesses for LIBERO's object origins. Run with --tasks 0 --inits 2 and
check the printed yield (and --debug) before generating thousands of demos. The controller assumes robosuite OSC_POSE
delta control: action 1.0 ~ 5 cm target offset (LIBERO default), gripper -1 open / +1 close.
"""
import argparse
import json
import os

import numpy as np

from demo_io import save_episode
from vla_common import LiberoCF, instruction_for, obs_to_inputs


class ScriptedPlace:
    PH = ("hover", "descend", "close", "lift", "transport", "lower", "release", "retreat")

    def __init__(self, lib: LiberoCF, target: str, hover=0.12, grasp_dz=0.0, lift_z=0.22, place_dz=0.16,
                 kp=0.8, max_phase_steps=80):
        self.lib, self.target = lib, target
        self.hover, self.grasp_dz, self.lift_dz, self.place_dz, self.kp = hover, grasp_dz, lift_z, place_dz, kp
        self.ph, self.k, self.maxk = 0, 0, max_phase_steps
        self.z_start = None
        self.trace = []                       # per finished phase: steps used, timed out?, eef-object distance, object rise

    def _center(self):
        from markers import object_center
        return object_center(self.lib, self.target)

    def _move(self, eef, tgt, grip):
        a = np.zeros(7, dtype=np.float32)
        a[:3] = np.clip(self.kp * (tgt - eef) / 0.05, -1, 1)
        a[6] = grip
        return a

    def act(self, obs):
        eef = np.asarray(obs["robot0_eef_pos"])
        obj, basket = self._center(), self.lib.pos(self.lib.basket)
        if self.z_start is None:
            self.z_start = float(obj[2])
        ph, self.k = self.PH[self.ph], self.k + 1
        nxt = False
        if ph == "hover":
            tgt = obj + np.array([0, 0, self.hover]); a = self._move(eef, tgt, -1)
            nxt = np.linalg.norm(tgt[:2] - eef[:2]) < 0.01 and abs(tgt[2] - eef[2]) < 0.015
        elif ph == "descend":
            tgt = obj + np.array([0, 0, self.grasp_dz]); a = self._move(eef, tgt, -1)
            nxt = abs(tgt[2] - eef[2]) < 0.008
        elif ph == "close":
            a = self._move(eef, eef, +1); nxt = self.k >= 15
        elif ph == "lift":
            tgt = np.array([eef[0], eef[1], self.z_start + self.lift_dz]); a = self._move(eef, tgt, +1)
            nxt = eef[2] > tgt[2] - 0.01
        elif ph == "transport":
            tgt = np.array([basket[0], basket[1], self.z_start + self.lift_dz]); a = self._move(eef, tgt, +1)
            nxt = np.linalg.norm(tgt[:2] - eef[:2]) < 0.012
        elif ph == "lower":
            tgt = np.array([basket[0], basket[1], basket[2] + self.place_dz]); a = self._move(eef, tgt, +1)
            nxt = abs(tgt[2] - eef[2]) < 0.01
        elif ph == "release":
            a = self._move(eef, eef, -1); nxt = self.k >= 15
        else:  # retreat
            tgt = eef + np.array([0, 0, 0.1]); a = self._move(eef, tgt, -1); nxt = self.k >= 10
        if nxt or self.k >= self.maxk:
            self.trace.append(dict(phase=ph, steps=self.k, timeout=not nxt, eef_obj=float(np.linalg.norm(eef - obj)),
                                   obj_rise=float(obj[2] - self.z_start), eef_z=float(eef[2])))
            self.ph, self.k = self.ph + 1, 0
        return a, self.ph >= len(self.PH)


def collect(lib: LiberoCF, init_idx: int, target: str, info: dict = None, frames: list = None, **kw):
    """Returns (episode dict, success bool)."""
    from markers import project_raw, object_center
    from vla_common import Tracker
    obs = lib.reset_to(init_idx)
    ctrl, trk = ScriptedPlace(lib, target, **kw), Tracker(lib)
    A, S, I0, I1, UV = [], [], [], [], []
    H, W = obs["agentview_image"].shape[:2]
    rise = 0.0
    for t in range(400):
        a, done = ctrl.act(obs)
        imgs, st = obs_to_inputs(obs)
        r, c, _ = project_raw(lib.base, object_center(lib, target), "agentview", H, W)
        I0.append(imgs[0]); I1.append(imgs[1]); S.append(st); A.append(a)
        UV.append([H - 1 - r, W - 1 - c])            # marker coords in the ROTATED (policy-view) frame
        if info is not None:
            rise = max(rise, float(object_center(lib, target)[2] - ctrl.z_start))
        if frames is not None:
            frames.append(np.concatenate([imgs[0], imgs[1]], axis=1))
        obs, *_ = lib.step(a)
        trk.update(t + 1)
        if done:
            break
    ok = trk.ev[target]["inb"] is not None
    if info is not None:
        info.update(trace=ctrl.trace, ev=dict(trk.ev[target]), max_rise=rise, steps=len(A), finished=bool(done))
    return dict(img0=np.stack(I0), img1=np.stack(I1), state=np.stack(S), action=np.stack(A), uv=np.array(UV, np.float32),
                task=instruction_for(target), target=target, original=lib.original, task_id=lib.task_id,
                init_idx=init_idx, scene_objects=np.array(lib.objects)), ok


def explain(info):
    """One-line guess of WHERE a failed attempt went wrong (from tracker events + independent object-height tracking)."""
    ev, rise = info["ev"], info["max_rise"]
    if ev["touch"] is None and ev["grasp"] is None and rise < 0.01:
        return "gripper never touched the object: check xy alignment / --hover / --grasp_dz (or the Tracker contact call)"
    if ev["grasp"] is None and rise < 0.05:
        return "contact but no two-finger grasp and the object never rose: --grasp_dz too high/low, or fingers closed on the edge"
    if rise < 0.05:
        return "grasp reported but the object never rose 5 cm: slipped during 'close'/'lift' (lower --grasp_dz, check gripper sign)"
    return "object was lifted but did not end in the basket: dropped during 'transport' or released at the wrong place/height (see phases)"


def show_debug(tid, init, tgt, info, frames, outdir, ok=False):
    print(f"   events {info['ev']}  max object rise {100*info['max_rise']:.1f} cm  finished_all_phases={info['finished']}")
    for p in info["trace"]:
        print(f"     {p['phase']:<10} {p['steps']:3d} steps {'TIMEOUT' if p['timeout'] else 'ok     '} "
              f"eef-obj {100*p['eef_obj']:5.1f} cm  obj rise {100*p['obj_rise']:5.1f} cm  eef z {p['eef_z']:.3f}")
    if not ok:
        print("   ->", explain(info))
    if frames:
        from PIL import Image
        os.makedirs(outdir, exist_ok=True)
        sub = list(frames[::10])                       # one frame every 10 steps, 4 per row (agent view | wrist view)
        while len(sub) % 4:
            sub.append(sub[-1])
        sheet = np.concatenate([np.concatenate(sub[i:i + 4], axis=1) for i in range(0, len(sub), 4)], axis=0)[::2, ::2]
        Image.fromarray(sheet).save(os.path.join(outdir, f"t{tid}_i{init}_{tgt}.png"))
        try:
            import imageio
            imageio.mimwrite(os.path.join(outdir, f"t{tid}_i{init}_{tgt}.mp4"), frames, fps=20)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="+", default=[0])
    ap.add_argument("--inits", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default="data/cf_demos")
    ap.add_argument("--hover", type=float, default=0.12)
    ap.add_argument("--grasp_dz", type=float, default=0.0)
    ap.add_argument("--lift_z", type=float, default=0.22)
    ap.add_argument("--max_targets", type=int, default=99)
    ap.add_argument("--debug", action="store_true", help="per-phase trace + where it failed + frames (png contact sheet, mp4 if imageio)")
    ap.add_argument("--debug_dir", default="debug_demos")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    yld = {}
    for tid in a.tasks:
        lib = LiberoCF("libero_object", tid)
        for init in a.inits:
            for tgt in lib.objects[: a.max_targets]:
                fn = os.path.join(a.out, f"t{tid}_i{init}_{tgt}.npz")
                if os.path.exists(fn):
                    continue
                info, frames = ({}, []) if a.debug else (None, None)
                ep, ok = collect(lib, init, tgt, info=info, frames=frames, hover=a.hover, grasp_dz=a.grasp_dz, lift_z=a.lift_z)
                yld.setdefault(tgt, [0, 0]); yld[tgt][1] += 1
                if ok:
                    yld[tgt][0] += 1
                    save_episode(fn, ep)
                print(f"task{tid} init{init} {tgt:<22} {'KEEP' if ok else 'drop'} ({len(ep['action'])} steps)", flush=True)
                if a.debug:
                    show_debug(tid, init, tgt, info, frames, a.debug_dir, ok)
        lib.close()
    json.dump({k: dict(kept=v[0], tried=v[1]) for k, v in yld.items()}, open(os.path.join(a.out, "yield.json"), "w"), indent=2)
    print("yield per object:", {k: f"{v[0]}/{v[1]}" for k, v in yld.items()})


if __name__ == "__main__":
    main()
