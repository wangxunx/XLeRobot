"""Read-only arm pose capture for the joint-map check (run on the robot computer, LeRobot env).

Reads every arm / head joint as LeRobot reports it with use_degrees=True (arms and head in degrees,
grippers 0..100, from this robot's calibration file) at ~10 Hz. When an arm has moved > MOVE_DEG away from
where it was at the start (or at its last capture) and then stays still (< STILL_DEG for STILL_S seconds),
the joints of all motors and every camera are captured for that arm; up to --poses captures per arm (plus
one of the start pose). Ends when both arms have them (or --timeout). Nothing is written to the motors:
hold the (torque-free) arm in each pose by hand.

  python capture_arm_pose.py --calib <json> --port-left <bus> --port-right <bus> --cams <head> <left> <right> \\
      --out ~/xle_office_check/armpose
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MOVE_DEG, STILL_DEG, STILL_S, HZ = 15.0, 1.5, 2.0, 10


def bus_for(side, port, calib):
    names = [f"{side}_arm_{j}" for j in ARM] + (["head_motor_1", "head_motor_2"] if side == "left" else [])
    motors = {n: Motor(calib[n]["id"], "sts3215", MotorNormMode.RANGE_0_100 if n.endswith("gripper") else MotorNormMode.DEGREES)
              for n in names}
    b = FeetechMotorsBus(port, motors, calibration={n: MotorCalibration(**calib[n]) for n in names})
    b.connect()
    return b


def grab(cams, out, tag):
    for name, dev in cams.items():
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frame = None
        for _ in range(15):
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        if frame is not None:
            cv2.imwrite(str(out / f"{tag}_{name}.jpg"), frame)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--port-left", required=True)
    ap.add_argument("--port-right", required=True)
    ap.add_argument("--cams", nargs=3, required=True, metavar=("HEAD", "LEFT_WRIST", "RIGHT_WRIST"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--once", action="store_true", help="read and print the joints once, then exit")
    ap.add_argument("--poses", type=int, default=1, help="captures per arm")
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    calib = json.loads(Path(a.calib).expanduser().read_text())
    buses = {"left": bus_for("left", a.port_left, calib), "right": bus_for("right", a.port_right, calib)}
    cams = dict(zip(("head", "left_wrist", "right_wrist"), a.cams))

    def read():
        v = {}
        for b in buses.values():
            v.update({k: round(float(x), 2) for k, x in b.sync_read("Present_Position").items()})
        return v

    def arm_vec(v, side):
        return np.array([v[f"{side}_arm_{j}"] for j in ARM[:5]])

    try:
        v0 = read()
        print("start:", json.dumps(v0), flush=True)
        if a.once:
            return
        (out / "start.json").write_text(json.dumps(v0, indent=1))
        grab(cams, out, "start")
        start = {s: arm_vec(v0, s) for s in buses}  # reference for "moved": the last capture of that arm
        hist = {s: deque(maxlen=int(STILL_S * HZ)) for s in buses}
        t0 = time.time()
        count = {s: 0 for s in buses}
        while min(count.values()) < a.poses and time.time() - t0 < a.timeout:
            v = read()
            for s in buses:
                x = arm_vec(v, s)
                hist[s].append(x)
                if count[s] >= a.poses or len(hist[s]) < hist[s].maxlen:
                    continue
                h = np.array(hist[s])
                moved = np.abs(x - start[s]).max() > MOVE_DEG
                still = (h.max(0) - h.min(0)).max() < STILL_DEG
                if moved and still:
                    tag = f"{s}_arm" if a.poses == 1 else f"{s}_arm_{count[s]:02d}"
                    grab(cams, out, tag)
                    v_after = read()
                    rec = dict(joints=v, joints_after_capture=v_after, t=round(time.time() - t0, 1))
                    (out / f"{tag}.json").write_text(json.dumps(rec, indent=1))
                    count[s] += 1
                    start[s] = x  # the next pose must differ from this one
                    hist[s].clear()
                    print(f"captured {tag}:", json.dumps({k: x for k, x in v.items() if k.startswith(s)}), flush=True)
            time.sleep(1.0 / HZ)
    finally:
        for b in buses.values():
            b.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
