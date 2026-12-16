"""Render the sim robot in the exact pose of a real capture and compare the three cameras.

Real captures (xle_sim_compare/poses/<pose>/{joints.json, head.png, left_wrist.png, right_wrist.png},
scene.json) come from capture_pose.py on the robot. The sim scene copies scene.json: floor, desk top,
foam block + 10x7 checkerboard (25 mm squares) in front of the base. Joint readings (raw ticks) are
mapped to sim joint angles with a per-joint (offset, direction) table: sim = dir * (raw - offset) * 2pi/4096
(+ jaw: URDF-zero shift between simulation/xlerobot/xlerobot.urdf and the ManiSkill URDF).

  XLE_HW=v040 python compare_real.py --poses-dir ~/project/XLeRobot/xle_sim_compare --out /tmp/cmp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

TICK = 2 * np.pi / 4096
# Jaw zero: simulation/xlerobot/xlerobot.urdf has the Jaw origin yaw 2.9532, ManiSkill 3.33 (and the
# rpy roll of pi flips the joint direction): q_ms = q_repo + 0.3768. Fully closed (repo -0.3745) = 0.
JAW_SHIFT = 3.33 - 2.9531853

# real joint -> (sim joint, servo key in joints.json)
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIM_RIGHT = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]  # ManiSkill arm 1 (y < 0) = right
SIM_LEFT = ["Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2"]


def default_zero(capture: dict) -> dict:
    """(offset, direction) per real joint. Right arm: hand-measured URDF zero from the capture; the
    left arm reuses the right arm's directions and offsets (unmeasured, to be fitted)."""
    rz = capture["right_arm_zero"]
    z = {}
    for side in ("right", "left"):
        for j in ARM_JOINTS:
            z[f"{side}_arm_{j}"] = (rz[j]["offset"], rz[j]["direction"])
    return z


def sim_qpos(capture: dict, zero: dict, jaw_closed_raw: dict, head: dict, qpos_names: list[str]) -> np.ndarray:
    raw = {k: v["raw"] for k, v in capture["joints"].items()}
    q = np.zeros(len(qpos_names), dtype=np.float32)
    idx = {n: i for i, n in enumerate(qpos_names)}
    for side, names in (("right", SIM_RIGHT), ("left", SIM_LEFT)):
        for j, n in zip(ARM_JOINTS, names):
            off, d = zero[f"{side}_arm_{j}"]
            q[idx[n]] = d * (raw[f"{side}_arm_{j}"] - off) * TICK
        jaw = "Jaw" if side == "right" else "Jaw_2"
        q[idx[jaw]] = -0.374533 + (raw[f"{side}_arm_gripper"] - jaw_closed_raw[side]) * TICK + JAW_SHIFT
    q[idx["head_pan_joint"]] = head["pan_dir"] * (raw["head_motor_1"] - head["pan_zero_raw"]) * TICK
    q[idx["head_tilt_joint"]] = np.radians(head["tilt_deg"])
    return q


def build_env(scene: dict, sizes: dict, fovs: dict, device: str):
    import gymnasium as gym
    import sapien
    import torch
    import xlerobot_kitchen  # noqa: F401  (registers the agent)
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.structs.pose import Pose
    from xlerobot_kitchen.scene_builder import CART_FRONT_X

    @register_env("XLeRealCompare-v1", max_episode_steps=10)
    class RealCompareEnv(BaseEnv):
        SUPPORTED_ROBOTS = ["xlerobot_front"]

        def __init__(self, *a, **k):
            super().__init__(*a, robot_uids="xlerobot_front", **k)

        def _load_agent(self, options):
            super()._load_agent(options, sapien.Pose())

        def _load_scene(self, options):
            s = self.scene
            def box(name, half, pos, rgb, kinematic=True):
                b = s.create_actor_builder()
                mat = sapien.render.RenderMaterial(base_color=[*rgb, 1.0], roughness=0.8)
                b.add_box_visual(half_size=half, material=mat)
                b.initial_pose = sapien.Pose(pos)
                return b.build_static(name=name)
            box("floor", [3, 3, 0.005], [0, 0, -0.005], (0.45, 0.47, 0.5))
            desk_h, front = scene["desk_height_m"], CART_FRONT_X
            box("desk", [0.3, 0.8, 0.01], [front + 0.3, 0, desk_h - 0.01], (0.85, 0.78, 0.65))
            top = scene["board_surface_height_m"]
            near = front + scene["board_near_edge_from_base_front_m"]
            sq = scene["board_square_m"]
            ny, nx = 10, 7  # squares across (robot y) x along (robot x)
            box("foam", [0.135, 0.17, (top - desk_h) / 2 - 0.0005], [near + nx * sq / 2, scene["board_lateral_offset_m"], (top + desk_h) / 2 - 0.0005], (1.0, 0.85, 0.9))
            box("paper", [0.11, 0.145, 0.0004], [near + nx * sq / 2, scene["board_lateral_offset_m"], top - 0.0004], (0.97, 0.97, 0.97))
            for i in range(nx):
                for j in range(ny):
                    if (i + j) % 2 == self.black_parity:
                        y = scene["board_lateral_offset_m"] + (j - ny / 2 + 0.5) * sq
                        box(f"sq{i}_{j}", [sq / 2, sq / 2, 0.0003], [near + (i + 0.5) * sq, y, top + 0.0003], (0.03, 0.03, 0.03))

        def _load_lighting(self, options):
            self.scene.set_ambient_light([0.55, 0.55, 0.55])
            self.scene.add_directional_light([0.3, 0.2, -1], [0.7, 0.7, 0.7])

        def _initialize_episode(self, env_idx, options):
            pass

        def evaluate(self):
            return {}

        def _get_obs_extra(self, info):
            return {}

    import mani_skill.envs.sapien_env  # noqa
    RealCompareEnv.black_parity = scene.get("black_parity", 0)
    from xlerobot_kitchen import robot as _robot
    if _robot.HW == "xle040":  # calibrated intrinsics of the real cameras
        cfgs = _robot.sensor_overrides(sizes)
    else:
        cfgs = {c: dict(width=w, height=h, fov=fovs[c]) for c, (w, h) in sizes.items()}
    return gym.make("XLeRealCompare-v1", obs_mode="rgb", sim_backend="cpu", render_backend=device, sensor_configs=cfgs,
                    control_mode="pd_joint_pos_dual_arm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default=None, help="json with zero/head/fov overrides")
    args = ap.parse_args()
    from PIL import Image, ImageDraw
    from xlerobot_kitchen import robot as _robot
    from xlerobot_kitchen.kitchen_env import QPOS_NAMES
    from xlerobot_kitchen.to_lerobot import pick_render_devices

    root = Path(args.poses_dir)
    scene = json.loads((root / "scene.json").read_text())
    poses = sorted(p.name for p in (root / "poses").iterdir() if (p / "joints.json").exists())
    caps = {p: json.loads((root / "poses" / p / "joints.json").read_text()) for p in poses}
    prm = json.loads(Path(args.params).read_text()) if args.params else {}
    zero = default_zero(caps[poses[0]])
    if prm.get("mapping") == "midrange":  # so101_new_calib: zero = LeRobot calibration mid-range
        dirs = prm.get("dirs", {})
        for k, v in caps[poses[0]]["joints"].items():
            if "_arm_" in k and not k.endswith("gripper"):
                lo, hi = v["calib_range"]
                zero[k] = ((lo + hi) / 2, dirs.get(k.split("_arm_")[1], 1))
    zero.update({k: tuple(v) for k, v in prm.get("zero", {}).items()})
    closed = prm.get("jaw_closed_raw", {"right": 1769, "left": 2076})
    head = dict(pan_zero_raw=2033, pan_dir=-1, tilt_deg=scene["head_camera"]["pose_estimate"]["pitch_down_deg"])
    head.update(prm.get("head", {}))
    hfx = scene["head_camera"]["intrinsics_estimate"]["fy"]
    fovs = {"fetch_head": 2 * np.arctan(240 / hfx),
            "fetch_left_arm_camera": np.radians(prm.get("wrist_vfov_deg", _robot.XlerobotFront.WRIST_FOVY_DEG)),
            "fetch_right_arm_camera": np.radians(prm.get("wrist_vfov_deg", _robot.XlerobotFront.WRIST_FOVY_DEG))}
    sizes = {c: (640, 480) for c in fovs}
    scene["black_parity"] = prm.get("black_parity", 0)
    env = build_env(scene, sizes, fovs, pick_render_devices(1)[0])
    env.reset(seed=0)
    u = env.unwrapped
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = [("head", "fetch_head"), ("left_wrist", "fetch_left_arm_camera"), ("right_wrist", "fetch_right_arm_camera")]
    rows = []
    for p in poses:
        q = sim_qpos(caps[p], zero, closed, head, QPOS_NAMES)
        u.agent.robot.set_qpos(q[None])
        u.scene.update_render()
        row = []
        for real_name, uid in cams:
            s = u.scene.sensors[uid]
            s.capture()
            sim = Image.fromarray(s.get_obs(rgb=True)["rgb"][0].cpu().numpy()).convert("RGB")
            real = Image.open(root / "poses" / p / f"{real_name}.png").convert("RGB")
            blend = Image.blend(real, sim, 0.5)
            for im, t in ((real, "REAL"), (sim, "SIM"), (blend, "50/50")):
                ImageDraw.Draw(im).text((6, 6), f"{p} {real_name} {t}", fill=(255, 0, 0))
            row.append((real, sim, blend))
            sim.save(out / f"{p}_{real_name}_sim.png")
        rows.append(row)
        print(p, {n: round(float(q[i]), 3) for i, n in enumerate(QPOS_NAMES) if abs(q[i]) > 1e-4})
    for k, (real_name, _) in enumerate(cams):
        sheet = Image.new("RGB", (640 * 3, 480 * len(rows)))
        for i, row in enumerate(rows):
            for j, im in enumerate(row[k]):
                sheet.paste(im, (640 * j, 480 * i))
        sheet.save(out / f"compare_{real_name}.jpg", quality=88)
    print("wrote", out)


if __name__ == "__main__":
    main()
