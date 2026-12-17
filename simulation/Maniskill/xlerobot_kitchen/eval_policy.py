"""Closed-loop evaluation of an openpi policy (e.g. pi0.5) in the XLeRobot kitchen tasks.

The policy runs in openpi's websocket server (scripts/serve_policy.py, separate venv / GPU);
this client steps the ManiSkill env (CPU physics, GPU rendering) and talks to it:

  observation -> policy:  observation/head, observation/left_wrist, observation/right_wrist
                          (rendered at the dataset resolution), observation/state (17, real-robot
                          units via joint_map.yaml), prompt (the episode instruction)
  policy -> env:          action chunk [H, 17] in real-robot units -> pd_joint_pos_dual_arm
                          actions (degrees -> rad, gripper 0..100 -> jaw rad, head absolute ->
                          normalised delta, or held still with the default --hold-head); the first --execute steps are run, then replan.

Seeds default to a held-out range (collection used 100000+ / 200000+ / 400000+).

  python eval_policy.py --tasks XLeKitchen-PnPFruit-v1 --episodes 50 --port 8000 --out /tmp/eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

TASKS = ["XLeKitchen-PnPBread-v1", "XLeKitchen-PnPFruit-v1", "XLeKitchen-PnPMug-v1"]


class ActionMapper:
    """Inverse of to_lerobot.JointMap: real-robot action (17) -> sim controller action (16)."""

    def __init__(self, jm, hold_head: bool = True):
        from xlerobot_kitchen.kitchen_env import ARM1, ARM2, GRIPPER_ACTION_SCALE, JAW_RANGE

        self.jm, self.arm1, self.arm2, self.hold_head = jm, ARM1, ARM2, hold_head
        self.scale, self.jaw_range = GRIPPER_ACTION_SCALE, JAW_RANGE
        self.idx = {spec["sim"]: i for i, spec in enumerate(jm.keys)}

    def _rad(self, a, sim):
        spec = self.jm.keys[self.idx[sim]]
        return np.radians(a[self.idx[sim]] / spec["sign"] + spec["offset_deg"])

    def __call__(self, a, qpos, qidx) -> np.ndarray:
        out = np.zeros(16, dtype=np.float32)
        out[0:5] = [self._rad(a, n) for n in self.arm1]
        out[5:10] = [self._rad(a, n) for n in self.arm2]
        for k, jaw in ((10, "Jaw"), (11, "Jaw_2")):
            q = self.jm.gripper_rad(self.jm.keys[self.idx[jaw]], np.clip(a[self.idx[jaw]], 0, 100))
            out[k] = np.clip(q, *self.jaw_range) / self.scale
        # pi05_xlerobot_kitchen predicts the 12 arm dims only (head/base come back as 0): keep the head still.
        for k, j in ((12, "head_pan_joint"), (13, "head_tilt_joint")):  # delta controller, +-0.1 rad/step
            out[k] = 0.0 if self.hold_head else np.clip((self._rad(a, j) - qpos[qidx[j]]) / 0.1, -1, 1)
        out[14] = a[self.idx["base_forward"]]
        out[15] = np.radians(a[self.idx["base_yaw"]])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--episodes", type=int, default=50, help="per task")
    ap.add_argument("--seed-start", type=int, default=900000)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--execute", type=int, default=10, help="actions executed per chunk before replanning")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--policy-head", action="store_true", help="follow the policy's head actions instead of holding the head")
    ap.add_argument("--render-device", default="auto")
    ap.add_argument("--video-dir", default=None, help="save head-camera mp4 of the first episodes here")
    ap.add_argument("--videos", type=int, default=3)
    ap.add_argument("--out", default="/tmp/xle_eval_policy.jsonl")
    args = ap.parse_args()

    import gymnasium as gym
    import xlerobot_kitchen  # noqa: F401
    from openpi_client import websocket_client_policy
    from xlerobot_kitchen import robot as _robot
    from xlerobot_kitchen.kitchen_env import QPOS_NAMES
    from xlerobot_kitchen.to_lerobot import JointMap, encode_video, pick_render_devices

    jm = JointMap()
    mapper = ActionMapper(jm, hold_head=not args.policy_head)
    qidx = {n: i for i, n in enumerate(QPOS_NAMES)}
    device = pick_render_devices(1)[0] if args.render_device == "auto" else args.render_device
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    print(f"[eval] policy server metadata: {client.get_server_metadata()} | render {device}", flush=True)

    sizes = {"fetch_head": (360, 480), "fetch_left_arm_camera": (240, 320), "fetch_right_arm_camera": (240, 320)}
    cam_key = {"fetch_head": "observation/head", "fetch_left_arm_camera": "observation/left_wrist",
               "fetch_right_arm_camera": "observation/right_wrist"}
    results = []
    out_f = open(args.out, "a")
    for task in args.tasks:
        env = gym.make(task, sim_backend="cpu", obs_mode="rgb", control_mode="pd_joint_pos_dual_arm",
                       reconfiguration_freq=1, render_backend=device, max_episode_steps=args.max_steps,
                       sensor_configs=_robot.sensor_overrides({c: (w, h) for c, (h, w) in sizes.items()}))
        u = env.unwrapped
        for k in range(args.episodes):
            seed = args.seed_start + k
            arm = ("left", "right")[k % 2]
            try:
                obs, _ = env.reset(seed=seed, options=dict(arm=arm))
            except RuntimeError as e:  # e.g. no counter fits the robot for this seed's kitchen layout
                print(f"[eval] {task} {k + 1}/{args.episodes} seed={seed} {arm:5s} SKIPPED (reset failed: {e})",
                      flush=True)
                continue
            t0, steps, success, infer_t, frames = time.time(), 0, False, [], []
            while steps < args.max_steps and not success:
                qpos = obs["agent"]["qpos"][0].cpu().numpy().astype(np.float64)
                qvel = obs["agent"]["qvel"][0].cpu().numpy().astype(np.float64)
                element = {cam_key[c]: obs["sensor_data"][c]["rgb"][0].cpu().numpy() for c in sizes}
                element["observation/state"] = jm.state(qpos, qvel, qidx)
                element["prompt"] = u.instruction
                ti = time.time()
                chunk = np.asarray(client.infer(element)["actions"])
                infer_t.append(time.time() - ti)
                for a in chunk[: args.execute]:
                    q = u.agent.robot.get_qpos()[0].cpu().numpy()
                    obs, _, _, _, info = env.step(mapper(a, q, qidx))
                    steps += 1
                    if k < args.videos and args.video_dir:
                        frames.append(obs["sensor_data"]["fetch_head"]["rgb"][0].cpu().numpy())
                    if bool(info["success"][0]):
                        success = True
                        break
                    if steps >= args.max_steps:
                        break
            r = dict(task=task, seed=seed, arm=arm, instruction=u.instruction, success=success, steps=steps,
                     secs=round(time.time() - t0, 1), infer_ms=round(1000 * float(np.mean(infer_t)), 1),
                     pick=u.task_objs["pick"].category)
            results.append(r)
            out_f.write(json.dumps(r) + "\n")
            out_f.flush()
            print(f"[eval] {task} {k + 1}/{args.episodes} seed={seed} {arm:5s} success={success} steps={steps} "
                  f"infer={r['infer_ms']}ms '{u.instruction}'", flush=True)
            if frames:
                Path(args.video_dir).mkdir(parents=True, exist_ok=True)
                encode_video(frames, Path(args.video_dir) / f"{task}_{seed}_{'ok' if success else 'fail'}.mp4")
        env.close()
    for task in args.tasks:
        rs = [r for r in results if r["task"] == task]
        if rs:
            print(f"[eval] {task}: success {sum(r['success'] for r in rs)}/{len(rs)} = {np.mean([r['success'] for r in rs]):.0%}")
    print(f"[eval] ALL: {np.mean([r['success'] for r in results]):.0%} over {len(results)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
