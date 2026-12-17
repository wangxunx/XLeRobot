"""Render the office scene from the robot cameras and the third-person camera (sanity check).

  cd simulation/Maniskill && XLE_HW=xle040 XLE_CALIB=none PYTHONPATH=. python xlerobot_office/scripts/check_scene.py --out /tmp/office_scene
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import xlerobot_office  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="XLeOffice-Empty-v1")
    ap.add_argument("--out", default="/tmp/office_scene")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--background", default="mesh", choices=["mesh", "none"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = gym.make(args.env, obs_mode="rgb", sim_backend="cpu", num_envs=1, render_mode="rgb_array",
                   control_mode="pd_joint_pos_dual_arm", background=None if args.background == "none" else "mesh")
    obs, _ = env.reset(seed=args.seed)
    u = env.unwrapped
    for _ in range(10):
        obs, *_ = env.step(u.hold_action())
    tiles = []
    for cam, d in obs["sensor_data"].items():
        img = d["rgb"][0].cpu().numpy()
        Image.fromarray(img).save(out / f"{cam}.png")
        tiles.append(np.asarray(Image.fromarray(img).resize((480, 360))))
    third = env.render()[0].cpu().numpy()
    Image.fromarray(third).save(out / "third_person.png")
    tiles.append(np.asarray(Image.fromarray(third).resize((480, 360))))
    Image.fromarray(np.concatenate(tiles, 1)).save(out / f"all_{args.background}.png")
    p = u.agent.robot.pose.p[0].cpu().numpy()
    print("robot base", p.round(3))
    print("saved", out)


if __name__ == "__main__":
    main()
