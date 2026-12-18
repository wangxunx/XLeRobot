#!/usr/bin/env python3
"""Bring the XLeRobot arms back after deploy_real.py: current pose -> v6 start pose -> rest pose, slowly,
then (optionally) release the torque. Motors are driven in raw ticks like deploy_real.py.

  conda activate lerobot; cd ~/project/xle_openpi
  python park.py --robot xle2                 # to the start pose, then to the rest pose, then ask about the torque
  python park.py --robot xle1 --only-start    # stop at the v6 start pose (arms above the desk, grippers down)
  python park.py --robot xle1 --release       # just release the torque (support the arms first)

Rest pose default: the folded pose read before the 2026-12-18 runs (override with --rest).
"""
import argparse
import json
import time

import numpy as np

from deploy_real import ARM, ROBOTS, SIDES, V6_START, Robot, Units, ramp

REST = {"left_arm_shoulder_pan": 1630, "left_arm_shoulder_lift": 909, "left_arm_elbow_flex": 3050, "left_arm_wrist_flex": 1962,
        "left_arm_wrist_roll": 1760, "left_arm_gripper": 2048, "head_motor_1": 1970, "head_motor_2": 2009,
        "right_arm_shoulder_pan": 1313, "right_arm_shoulder_lift": 936, "right_arm_elbow_flex": 3023,
        "right_arm_wrist_flex": 1902, "right_arm_wrist_roll": 1592, "right_arm_gripper": 2054}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=sorted(ROBOTS))
    ap.add_argument("--only-start", action="store_true")
    ap.add_argument("--release", action="store_true", help="only release the torque")
    ap.add_argument("--rest", default=None, help="json dict of raw targets for the rest pose")
    ap.add_argument("--seconds", type=float, default=6.0, help="duration of each leg")
    a = ap.parse_args()
    prof = ROBOTS[a.robot]
    robot = Robot(prof["ports"], prof["limits"])
    motors = list(REST)
    raw = robot.read()
    print("present raw:", {k: int(v) for k, v in raw.items()})
    if not a.release:
        u = Units({k: float(v) for k, v in prof["closed_raw"].items()})
        start = {}
        for side in SIDES:
            for k, j in enumerate(ARM):
                start[f"{side}_arm_{j}"] = u.joint_raw(f"{side}_arm_{j}", V6_START[side][k])
            start[f"{side}_arm_gripper"] = u.grip_raw(side, V6_START[side][5])
        start["head_motor_1"], start["head_motor_2"] = raw["head_motor_1"], raw["head_motor_2"]  # head: leg 2
        if a.robot != "xle2" and not a.rest and not a.only_start:
            print("the default rest pose was recorded on xle2: stopping at the start pose (use --rest for another one)")
            a.only_start = True
        rest = dict(REST, **(json.loads(a.rest) if a.rest else {}))
        legs = [("v6 start pose", start)] + ([] if a.only_start else [("rest pose", rest)])
        for name, tgt in legs:
            d = {m: abs(tgt[m] - raw[m]) * 360 / 4095 for m in motors}
            print(f"next: {name}; largest moves (deg):", dict(sorted(((m, round(v, 1)) for m, v in d.items()), key=lambda x: -x[1])[:4]))
            if input(f"Type 'go' + Enter to move to the {name} ({a.seconds:.0f} s): ").strip() != "go":
                break
            robot.torque(True, motors)  # no-op for motors already on (goal = present first)
            ramp(robot, tgt, a.seconds)
            time.sleep(0.5)
            raw = robot.read()
    ans = input("Support the arms, then Enter = release the torque, 'k' + Enter = keep holding: ")
    if ans.strip().lower() != "k":
        robot.torque(False, motors)
        print("torque released")
    else:
        print("torque kept on")
    robot.close()


if __name__ == "__main__":
    main()
