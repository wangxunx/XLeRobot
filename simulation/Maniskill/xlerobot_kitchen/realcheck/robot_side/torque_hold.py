#!/usr/bin/env python3
"""Hold the XLeRobot arms in place with torque on, and show live joint readings (mechanical play check).

Locks each selected motor at its current position (Goal_Position = Present_Position, then torque on),
so nothing moves when the torque comes on. Then prints, ~5 times a second, every joint's raw reading,
its change since locking (ticks and degrees) and Present_Load.

Play check: push the link gently both ways.
  - reading changes a little and springs back           -> normal servo compliance
  - link visibly moves but the reading stays (|d| < ~3)  -> mechanical play between encoder and link
    (loose horn screw, motor loose in its bracket, arm base loose on the chassis)

  python torque_hold.py                 # both arms (grippers and head stay free)
  python torque_hold.py --arm left      # one arm
  python torque_hold.py --with-gripper  # also hold the grippers
Ctrl-C: asks before releasing the torque (support the arm first, it drops when released).
Stop any other program that uses the motor buses (teleop, capture_pose.py) before running this.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_pose import ARM, CALIB, PORTS, make_bus  # noqa: E402

DEG = 360 / 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["left", "right", "both"], default="both")
    ap.add_argument("--with-gripper", action="store_true")
    a = ap.parse_args()
    sides = ["left", "right"] if a.arm == "both" else [a.arm]
    joints = [j for j in ARM if a.with_gripper or j != "gripper"]
    calib = json.loads(CALIB.read_text())
    buses = {s: make_bus(s, calib) for s in sides}
    for b in buses.values():
        b.connect()
    held = {s: [f"{s}_arm_{j}" for j in joints] for s in sides}
    locked = {}
    try:
        for s, b in buses.items():
            pos = b.sync_read("Present_Position", held[s], normalize=False)
            b.sync_write("Goal_Position", {m: int(v) for m, v in pos.items()}, normalize=False)
            b.enable_torque(held[s])
            locked.update(pos)
        print("torque ON, holding:", ", ".join(m for s in sides for m in held[s]))
        print("push the links gently; Ctrl-C to finish\n")
        while True:
            lines = []
            for s, b in buses.items():
                pos = b.sync_read("Present_Position", held[s], normalize=False)
                try:
                    load = b.sync_read("Present_Load", held[s], normalize=False)
                except Exception:  # noqa: BLE001 - register missing on some firmware / lerobot versions
                    load = {m: float("nan") for m in held[s]}
                for m in held[s]:
                    d = pos[m] - locked[m]
                    lines.append(f"{m:24s} raw {pos[m]:6.0f}  d {d:+5.0f} ticks ({d * DEG:+6.2f} deg)  load {load[m]:6.0f}")
            print("\n".join(lines) + f"\n{'-' * 70}", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ans = input("\nsupport the arm(s), then Enter = release torque, 'k' + Enter = keep torque on and exit: ")
        except (EOFError, KeyboardInterrupt):
            ans = ""
        for s, b in buses.items():
            if ans.strip().lower() != "k":
                b.disable_torque(held[s])
            try:
                b.disconnect(disable_torque=False)  # torque state already set above
            except TypeError:
                b._close()
        print("torque", "kept ON" if ans.strip().lower() == "k" else "released")


if __name__ == "__main__":
    main()
