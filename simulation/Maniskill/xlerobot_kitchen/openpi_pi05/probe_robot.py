#!/usr/bin/env python3
"""Read-only discovery of a XLeRobot 0.4.0 setup for deploy_real.py (no torque, no motion, no calibration writes).

  conda activate lerobot
  python probe_robot.py                  # buses + cameras + raw positions, frames saved to ./probe_out/
  python probe_robot.py --identify-cams  # also: cover the left / right wrist camera when asked
  python probe_robot.py --grippers       # gripper readings with the fingertips just touching (= sim "closed")

Prints a ROBOTS entry for deploy_real.py.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

OUT = Path("probe_out")
NAMES_LEFT = [f"left_arm_{j}" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")] + ["head_motor_1", "head_motor_2"]
NAMES_RIGHT = [f"right_arm_{j}" for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]


def scan_bus(dev):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    motors = {f"id{i}": Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for i in range(1, 11)}
    b = FeetechMotorsBus(dev, motors)
    try:
        b.connect(handshake=False)
    except TypeError:
        b.connect()
    found = {}
    for i in range(1, 11):
        try:
            found[i] = int(b.read("Present_Position", f"id{i}", normalize=False))
        except Exception:  # noqa: BLE001 - absent ID
            pass
    try:
        b.disconnect(disable_torque=False)
    except TypeError:
        b._close()
    return found


def cameras():
    cams = []
    for p in sorted(glob.glob("/dev/v4l/by-path/*-video-index0")):
        if "usbv2" in p:  # duplicate alias of the same device
            continue
        dev = os.path.realpath(p)
        name = Path(f"/sys/class/video4linux/{Path(dev).name}/name").read_text().strip() if os.path.exists(f"/sys/class/video4linux/{Path(dev).name}/name") else "?"
        if "usb" not in p:
            continue
        cams.append((p, dev, name))
    return cams


def grab(path, n=30):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    f = None
    for _ in range(n):
        ok, fr = cap.read()
        if ok:
            f = fr
    cap.release()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--identify-cams", action="store_true")
    ap.add_argument("--grippers", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    print("== serial buses")
    ports = {}
    for dev in sorted(glob.glob("/dev/serial/by-id/*")):
        found = scan_bus(dev)
        role = "left (left arm + head)" if {7, 8} <= set(found) else "right (right arm + wheels)" if {9, 10} <= set(found) else "?"
        print(f"  {dev}\n     IDs -> raw {found}  => {role}")
        if role.startswith("left"):
            ports["left"] = (dev, found)
        elif role.startswith("right"):
            ports["right"] = (dev, found)

    print("== cameras (frames in probe_out/)")
    cams = cameras()
    frames = {}
    for p, dev, name in cams:
        f = grab(p)
        frames[p] = f
        tag = p.split("usb-")[-1].replace(":1.0-video-index0", "")
        if f is not None:
            g = f.copy()
            cv2.putText(g, f"usb {tag} ({Path(dev).name})", (10, 30), 0, 0.9, (0, 255, 255), 2)
            cv2.imwrite(str(OUT / f"cam_{tag}.jpg"), g)
        print(f"  {p} -> {dev} [{name}] frame {'ok' if f is not None else 'FAILED'}")

    roles = {}
    if a.identify_cams and cams:
        base = {p: float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()) for p, f in frames.items() if f is not None}
        for role in ("left_wrist", "right_wrist"):
            input(f"Cover the {role.replace('_', ' ')} camera completely with a hand, then press Enter ")
            now = {p: float(cv2.cvtColor(grab(p, 15), cv2.COLOR_BGR2GRAY).mean()) for p in base}
            drop = {p: base[p] - now[p] for p in base}
            best = max(drop, key=drop.get)
            roles[role] = best
            print(f"  {role}: {best}  (brightness drop {drop[best]:.0f}; others {[round(v) for k, v in drop.items() if k != best]})")
            input("Uncover it, then press Enter ")
        rest = [p for p in base if p not in roles.values()]
        if len(rest) == 1:
            roles["head"] = rest[0]
            print(f"  head: {rest[0]}")

    closed = {}
    if a.grippers and ports:
        input("Close both grippers by hand until the fingertips JUST touch - do not squeeze (the fin-ray fingers "
              "compress by 30-45 ticks), then press Enter ")
        for side, (dev, _) in ports.items():
            closed[side] = scan_bus(dev).get(6)
            print(f"  {side} gripper raw (fingertips touching): {closed[side]}")

    print("\n== suggested deploy_real.py ROBOTS entry (check the camera roles on the frames!)")
    cl = closed.get("left", ports.get("left", (None, {}))[1].get(6))
    cr = closed.get("right", ports.get("right", (None, {}))[1].get(6))
    entry = dict(ports={s: v[0] for s, v in ports.items()},
                 cams={k: roles.get(k, "<fill in>") for k in ("head", "left_wrist", "right_wrist")},
                 closed_raw={"left": cl, "right": cr}, limits="ref")
    print('    "xleN": ' + json.dumps(entry, indent=8).replace("\n", "\n    ") + ",")
    print("closed_raw above = " + ("the --grippers readings (fingertips just touching)." if closed else
          "the readings at the start: only valid if the fingertips were just touching - better run with --grippers."))


if __name__ == "__main__":
    main()
