"""Composite check: sim render | 3DGS background | composite, for every robot camera.

Needs the GS server (gs/server.py) running.
  cd simulation/Maniskill && XLE_HW=xle040 XLE_CALIB=none PYTHONPATH=. python xlerobot_office/scripts/check_gs.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import xlerobot_office  # noqa: F401
from xlerobot_office.expert import ScriptedHandover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="XLeOffice-HandoverBox-v1")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", default="0,150,250", help="expert steps at which to snapshot")
    ap.add_argument("--out", default="/tmp/office_gs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    snaps = sorted(int(x) for x in args.steps.split(","))
    for seed in (int(x) for x in args.seeds.split(",")):
        env = gym.make(args.env, obs_mode="rgb+depth+segmentation", sim_backend="cpu", num_envs=1,
                       control_mode="pd_joint_pos_dual_arm", background="gs")
        env.reset(seed=seed, options=dict(reconfigure=True))
        u = env.unwrapped
        rows = []

        def snap(tag):
            obs = u.get_obs()
            comp = u.composite_sensor_images(obs)
            tiles = []
            for cam, img in comp.items():
                sim = obs["sensor_data"][cam]["rgb"][0].cpu().numpy()
                h = 300
                rs = lambda a: np.asarray(Image.fromarray(a).resize((a.shape[1] * h // a.shape[0], h)))  # noqa: E731
                tiles += [rs(sim), rs(img)]
            rows.append(np.concatenate(tiles, 1))

        orig = ScriptedHandover._step
        todo = list(snaps)

        def step(self, q):
            orig(self, q)
            while todo and self.steps >= todo[0]:
                snap(todo.pop(0))

        ScriptedHandover._step = step
        if todo and todo[0] == 0:
            snap(todo.pop(0))
        ok, n, reason = ScriptedHandover(env, np.random.RandomState(seed)).run()
        ScriptedHandover._step = orig
        Image.fromarray(np.concatenate(rows, 0)).save(out / f"{args.env}_{seed}.png")
        print(seed, ok, reason, "->", out / f"{args.env}_{seed}.png")
        env.close()


if __name__ == "__main__":
    main()
