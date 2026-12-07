"""M2 acceptance: the three kitchen PnP tasks (CPU backend).

Per task and seed: layout found (count kitchen rebuilds), instruction, initial state is not
a success, pick object teleported to the goal -> success after settling, teleported to a
wrong spot -> no success. Saves the initial head-camera / third-person views.

  python check_tasks.py --seeds 10 --out /tmp/xle_m2
"""

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import xlerobot_kitchen  # noqa: E402,F401
from mani_skill.utils.structs.pose import Pose  # noqa: E402

TASKS = ["XLeKitchen-PnPBread-v1", "XLeKitchen-PnPFruit-v1", "XLeKitchen-PnPMug-v1"]


def teleport(u, obj, wxyz, yaw_q=None):
    q = obj.actor.pose.q if yaw_q is None else yaw_q
    obj.actor.set_pose(Pose.create_from_pq(p=torch.tensor(np.array([wxyz]), dtype=torch.float32), q=q))
    obj.actor.set_linear_velocity(torch.zeros(1, 3))
    obj.actor.set_angular_velocity(torch.zeros(1, 3))


def arms_up(env, u):
    """Teleport both arms straight up (grippers above the cart, behind the counter edge) so
    teleported objects cannot hit them; no sweeping motion through the scene."""
    import torch as _t
    from xlerobot_kitchen.kitchen_env import QIDX
    q = u.agent.robot.get_qpos()[0].numpy().copy()
    for sfx in ("", "_2"):
        for j, v in (("Rotation", 0.0), ("Pitch", 1.57), ("Elbow", 0.0), ("Wrist_Pitch", 0.0)):
            q[QIDX[j + sfx]] = v
    u.agent.robot.set_qpos(_t.tensor(q[None], dtype=_t.float32))
    u.agent.robot.set_qvel(_t.zeros(1, len(q)))
    a = u.hold_action(q)
    for _ in range(10):
        env.step(a)
    return a


def settle(env, u, n=45):
    a = u.hold_action(u.agent.robot.get_qpos()[0].numpy())
    for _ in range(n):
        _, _, _, _, info = env.step(a)
    return {k: bool(v[0]) if hasattr(v, "__len__") else v for k, v in info.items() if k in ("success", "on_target", "is_grasped", "fail")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--out", default="/tmp/xle_m2")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in args.tasks:
        env = gym.make(task, sim_backend="cpu", obs_mode="rgb", render_mode="rgb_array",
                       control_mode="pd_joint_pos_dual_arm")
        u = env.unwrapped
        stats = dict(n=0, init_success=0, goal_success=0, wrong_success=0, secs=0.0)
        for seed in range(args.seeds):
            t0 = time.time()
            obs, info = env.reset(seed=seed, options=dict(reconfigure=True))
            stats["secs"] += time.time() - t0
            stats["n"] += 1
            meta = u.episode_metadata()
            init = settle(env, u, 15)
            stats["init_success"] += init["success"]
            if seed < 4:
                Image.fromarray(obs["sensor_data"]["fetch_head"]["rgb"][0].numpy()).save(out / f"{task}_{seed}_head.png")
                Image.fromarray(env.render()[0].numpy()).save(out / f"{task}_{seed}_view.png")
            pick, tgt = u.task_objs["pick"], u.task_objs["target"]
            top = u.scene_builder.counter_top_z[0]
            # goal: drop the object onto the place point (in-container tasks: above the target centre)
            gp = u.place_point.copy()
            # arms out of the way, then drop just above the container rim
            arms_up(env, u)
            gp[2] = (top + tgt.height + 0.005 - pick.lo[2]) if "Mug" not in task else (top - pick.lo[2] + 0.005)
            teleport(u, pick, gp, yaw_q=torch.tensor([[1.0, 0, 0, 0]]))
            goal = settle(env, u)
            stats["goal_success"] += goal["success"]
            # wrong spot: mirror of the place point to the other side of the target, on the counter
            tp = tgt.actor.pose.p[0].numpy()
            wrong = 2 * tp[:2] - u.place_point[:2] if "Mug" in task else u.to_world(u.to_robot(tp) + [0, 0.12 * (1 if u.arm == "right" else -1)])
            teleport(u, pick, [wrong[0], wrong[1], top - pick.lo[2] + 0.005], yaw_q=torch.tensor([[1.0, 0, 0, 0]]))
            bad = settle(env, u)
            stats["wrong_success"] += bad["success"]
            print(f"{task} seed {seed}: arm={meta['arm']:5s} '{meta['instruction']}' "
                  f"pick={meta['objects']['pick']['model']} target={meta['objects']['target']['model']} "
                  f"init={init['success']} goal={goal['success']} wrong={bad['success']} reset={time.time() - t0:.1f}s")
        env.close()
        summary[task] = stats
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
