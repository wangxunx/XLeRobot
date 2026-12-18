"""Run the scripted handover expert for a number of seeds and report success / failure reasons.

  cd simulation/Maniskill && XLE_HW=xle040 XLE_CALIB=none PYTHONPATH=. \
      python xlerobot_office/scripts/eval_expert.py --env XLeOffice-HandoverBox-v1 --seeds 20 --video 3
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

import xlerobot_office  # noqa: F401
from xlerobot_office.expert import ScriptedHandover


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="XLeOffice-HandoverBox-v1")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--video", type=int, default=0, help="record the first N episodes")
    ap.add_argument("--out", default="/tmp/office_expert")
    ap.add_argument("--giver", default="random")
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
        if rec:
            env = FrameRecorder(env)
        t0 = time.time()
        env.reset(seed=seed, options=dict(reconfigure=True))
        u = env.unwrapped
        meta = u.episode_metadata()
        ex = ScriptedHandover(env, np.random.RandomState(seed))
        ok, steps, reason = ex.run()
        stats[reason] += 1
        row = dict(seed=seed, ok=ok, reason=reason, steps=steps, secs=round(time.time() - t0, 1), giver=meta["giver"],
                   obj=meta["objects"]["pick"]["category"], diag=ex.diag)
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
