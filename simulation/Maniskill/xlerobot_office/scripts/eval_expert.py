"""Run the scripted handover expert for a number of seeds and report success / failure reasons.

  cd simulation/Maniskill && XLE_HW=xle040 XLE_CALIB=none PYTHONPATH=. \
      python xlerobot_office/scripts/eval_expert.py --env XLeOffice-HandoverBox-v1 --seeds 20 --video 3
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

import xlerobot_office  # noqa: F401
from xlerobot_office.expert import HandoverConfig, ScriptedHandover


class FrameRecorder(gym.Wrapper):
    def __init__(self, env, every=2):
        super().__init__(env)
        self.every, self.frames, self.n = every, [], 0

    def step(self, a):
        out = self.env.step(a)
        self.n += 1
        if self.n % self.every == 0:
            third = self.env.render()[0].cpu().numpy()
            head = out[0]["sensor_data"]["fetch_head"]["rgb"][0].cpu().numpy() if "sensor_data" in out[0] else None
            if head is not None:
                from PIL import Image
                head = np.asarray(Image.fromarray(head).resize((third.shape[0] * head.shape[1] // head.shape[0], third.shape[0])))
                third = np.concatenate([third, head], 1)
            self.frames.append(third)
        return out


ARM_LINKS = ("Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw")


class ContactMonitor(gym.Wrapper):
    """Max contact impulse per (arm link, other body) pair, other = the other arm or anything but the object
    being handed over (desk, container, ...): the arms should never touch each other or the scene."""

    def __init__(self, env, min_impulse=1e-4):
        super().__init__(env)
        self.min_impulse, self.pairs, self.first, self.n = min_impulse, {}, {}, 0

    def step(self, a):
        out = self.env.step(a)
        self.n += 1
        u = self.env.unwrapped
        for c in u.scene.px.get_contacts():
            n = [b.entity.name for b in c.bodies]
            arm = [x.removesuffix("_2") in ARM_LINKS for x in n]
            if not any(arm) or any(x.endswith("_pick") for x in n):
                continue
            # same-arm pairs count too: PhysX already drops jointed (adjacent) links, so these are self-collisions
            imp = sum(float(np.linalg.norm(p.impulse)) for p in c.points)
            if imp > self.min_impulse:
                # collision shape index on the link (Fixed_Jaw: 0 stock, 1 finger, 2 printed body, 3 wrist camera)
                n = [f"{x}#{list(bd.collision_shapes).index(sh)}" if ar else x
                     for x, ar, bd, sh in zip(n, arm, c.bodies, c.shapes)]
                key = "|".join(sorted(n))
                self.pairs[key] = round(max(self.pairs.get(key, 0.0), imp), 4)
                self.first.setdefault(key, self.n)
        return out


class JointTravel(gym.Wrapper):
    """Motion complexity: summed |joint change| (deg) of each arm's wrist roll and of all its joints."""

    ROLL = {"right": "Wrist_Roll", "left": "Wrist_Roll_2"}

    def __init__(self, env):
        super().__init__(env)
        self.q, self.roll, self.total = None, {}, {}

    def step(self, a):
        out = self.env.step(a)
        u = self.env.unwrapped
        q = u.agent.robot.get_qpos()[0].cpu().numpy()
        if self.q is not None:
            for arm, ik in u.ik.items():
                dq = np.degrees(np.abs(q[ik.qidx] - self.q[ik.qidx]))
                self.roll[arm] = self.roll.get(arm, 0.0) + float(dq[-1])
                self.total[arm] = self.total.get(arm, 0.0) + float(dq.sum())
        self.q = q
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="XLeOffice-HandoverBox-v1")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--video", type=int, default=0, help="record the first N episodes")
    ap.add_argument("--out", default="/tmp/office_expert")
    ap.add_argument("--giver", default="random")
    ap.add_argument("--cfg", nargs="*", default=[], help="HandoverConfig overrides key=value (python literal)")
    ap.add_argument("--contacts", action="store_true", help="report arm contacts with the other arm / scene")
    ap.add_argument("--objects", default=None, help="comma list of pick categories (default: the task's)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    rows = []
    for k, seed in enumerate(range(args.seed_start, args.seed_start + args.seeds)):
        rec = k < args.video
        env = gym.make(args.env, obs_mode="rgb" if rec else "none", sim_backend="cpu", num_envs=1,
                       render_mode="rgb_array" if rec else None, render_backend="gpu" if rec else "none",
                       control_mode="pd_joint_pos_dual_arm", background=None, giver=args.giver,
                       pick_groups=args.objects.split(",") if args.objects else None)
        env = trav = JointTravel(env)
        if args.contacts:
            env = mon = ContactMonitor(env)
        if rec:
            env = FrameRecorder(env)
        t0 = time.time()
        env.reset(seed=seed, options=dict(reconfigure=True))
        u = env.unwrapped
        meta = u.episode_metadata()
        cfg = HandoverConfig(**{k: ast.literal_eval(v) for k, v in (kv.split("=", 1) for kv in args.cfg)})
        ex = ScriptedHandover(env, np.random.RandomState(seed), cfg)
        ok, steps, reason = ex.run()
        stats[reason] += 1
        row = dict(seed=seed, ok=ok, reason=reason, steps=steps, secs=round(time.time() - t0, 1), giver=meta["giver"],
                   obj=meta["objects"]["pick"]["category"], diag=ex.diag)
        row["travel"] = {a: dict(roll=round(trav.roll.get(a, 0)), all=round(trav.total.get(a, 0))) for a in ("left", "right")}
        if args.contacts:
            # with the expert segment running at the first contact
            seg = lambda n: max((m for m in ex.marks if m[0] < n), default=(0, "?"))[1]  # noqa: E731
            row["contacts"] = {k: [v, seg(mon.first[k])] for k, v in mon.pairs.items()}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if rec and env.frames:
            import imageio
            imageio.mimsave(out / f"{args.env}_{seed}_{'ok' if ok else reason.replace(' ', '_')}.mp4", env.frames, fps=15)
        env.close()
    n_ok = sum(r["ok"] for r in rows)
    print(f"success {n_ok}/{len(rows)}", dict(stats))
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[(r["obj"], r["giver"])][0] += r["ok"]
        by[(r["obj"], r["giver"])][1] += 1
    print({f"{o}/{g}": f"{a}/{b}" for (o, g), (a, b) in sorted(by.items())})
    (out / f"{args.env}_results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
