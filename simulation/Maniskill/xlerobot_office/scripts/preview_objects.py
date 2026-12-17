"""Spawn every office object category on the desk and render it (sanity check of sizes / looks).

  cd simulation/Maniskill && XLE_HW=xle040 XLE_CALIB=none PYTHONPATH=. python xlerobot_office/scripts/preview_objects.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import sapien
import torch
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from PIL import Image

from xlerobot_office.objects import build_object
from xlerobot_office.office_env import XLeRobotOfficeEnv

LAYOUT = [  # category, (x, y) on the desk (world), yaw
    ("marker", (0.12, 0.20), 0.3), ("eraser", (0.22, 0.12), -0.4), ("glue_stick", (0.10, 0.05), 0.0),
    ("bread", (0.25, -0.02), 0.5), ("pen_cup", (0.12, -0.12), 0.0), ("storage_box", (0.24, -0.25), 0.2),
]


@register_env("XLeOffice-ObjectPreview-v1", max_episode_steps=100)
class PreviewEnv(XLeRobotOfficeEnv):
    def _load_scene(self, options):
        super()._load_scene(options)
        rng = np.random.RandomState(self._preview_seed)
        self.objs = [build_object(self.scene, f"o{i}", c, rng, i) for i, (c, _, _) in enumerate(LAYOUT)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([-0.15, 0.0, 1.20], [0.20, -0.02, 0.75])
        return CameraConfig("render_camera", pose, 960, 720, np.deg2rad(55), 0.01, 100)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        for o, (_, xy, yaw) in zip(self.objs, LAYOUT):
            o.actor.set_pose(Pose.create_from_pq(p=torch.tensor([[xy[0], xy[1], self.desk_top_z - o.lo[2] + 0.002]]),
                                                 q=torch.tensor([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/office_objects")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--background", default="none")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.seeds):
        PreviewEnv._preview_seed = seed
        env = gym.make("XLeOffice-ObjectPreview-v1", obs_mode="rgb", sim_backend="cpu", num_envs=1, render_mode="rgb_array",
                       control_mode="pd_joint_pos_dual_arm", background=None if args.background == "none" else "mesh")
        obs, _ = env.reset(seed=seed)
        u = env.unwrapped
        for _ in range(45):
            obs, *_ = env.step(u.hold_action())
        for o in u.objs:
            p = o.actor.pose.p[0].cpu().numpy()
            print(f"seed {seed} {o.category:12s} {o.model:32s} size {np.round(o.hi - o.lo, 3)} z {p[2]:.3f}")
        third = env.render()[0].cpu().numpy()
        head = obs["sensor_data"]["fetch_head"]["rgb"][0].cpu().numpy()
        rows.append(np.concatenate([np.asarray(Image.fromarray(third).resize((640, 480))), np.asarray(Image.fromarray(head).resize((640, 480)))], 1))
        env.close()
    Image.fromarray(np.concatenate(rows, 0)).save(out / f"objects_{args.background}.png")
    print("saved", out)


if __name__ == "__main__":
    main()
