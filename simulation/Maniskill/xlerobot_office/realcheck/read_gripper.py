"""Read-only gripper range check on a real XLeRobot (run on the robot computer, in the LeRobot env).

Reads both gripper motors ~20 times a second and prints, live, the raw ticks and the value LeRobot
reports as ``<side>_arm_gripper.pos`` (0..100 from this robot's calibration file). While it runs, close
each gripper fully (fingers just touching, no squeezing) and open it fully, a few times. Ctrl+C prints
the closed / open readings to send back. Nothing is ever written to the motors (torque is left as it is,
so move the grippers the way you normally do; with torque off they can be moved by hand).

  python read_gripper.py --calib ~/.cache/huggingface/lerobot/calibration/robots/<robot>/<name>.json \\
      --port-left /dev/serial/by-id/<left bus> --port-right /dev/serial/by-id/<right bus> --name robotA
"""

import argparse
import json
import time
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

DEFAULT_CALIB = Path.home() / ".cache/huggingface/lerobot/calibration/robots/xlerobot_2wheels/my_xlerobot_2wheels_lab.json"
DEFAULT_PORTS = {"left": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94086562-if00",
                 "right": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94082059-if00"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=str(DEFAULT_CALIB))
    ap.add_argument("--port-left", default=DEFAULT_PORTS["left"])
    ap.add_argument("--port-right", default=DEFAULT_PORTS["right"])
    ap.add_argument("--name", default="robot", help="label for the printed result (e.g. robotA)")
    ap.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0: until Ctrl+C)")
    ap.add_argument("--out", default=None, help="also write the result JSON here, refreshed every second")
    a = ap.parse_args()
    calib = json.loads(Path(a.calib).expanduser().read_text())
    buses = {}
    for side, port in (("left", a.port_left), ("right", a.port_right)):
        m = f"{side}_arm_gripper"
        c = calib[m]
        buses[side] = FeetechMotorsBus(port, {m: Motor(c["id"], "sts3215", MotorNormMode.RANGE_0_100)},
                                       calibration={m: MotorCalibration(**c)})
        buses[side].connect()
    seen = {s: [] for s in buses}
    torque = {s: b.read("Torque_Enable", f"{s}_arm_gripper") for s, b in buses.items()}
    print("gripper torque enabled:", torque, "(0 = free, can be moved by hand)")
    print(f"calibration ranges: " + ", ".join(f"{s}: {calib[f'{s}_arm_gripper']['range_min']}..{calib[f'{s}_arm_gripper']['range_max']}"
                                               for s in buses))
    print("close and open each gripper fully a few times; Ctrl+C when done")
    t0 = last_write = time.time()
    try:
        while not a.duration or time.time() - t0 < a.duration:
            line = []
            for s, b in buses.items():
                raw = b.sync_read("Present_Position", normalize=False)[f"{s}_arm_gripper"]
                pos = b.sync_read("Present_Position")[f"{s}_arm_gripper"]
                seen[s].append((raw, pos))
                line.append(f"{s}: raw {raw:5d}  pos {pos:6.1f}")
            print("  " + "   ".join(line), end="\r", flush=True)
            if a.out and time.time() - last_write > 1.0:
                Path(a.out).write_text(json.dumps(summary(a, calib, seen, torque), indent=1))
                last_write = time.time()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for b in buses.values():
            b.disconnect(disable_torque=False)
    print()
    result = summary(a, calib, seen, torque)
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def summary(a, calib, seen, torque):
    result = {"robot": a.name, "calib": str(a.calib), "gripper_torque_enabled": torque}
    for s, v in seen.items():
        if not v:
            continue
        raws = [r for r, _ in v]
        lo, hi = min(raws), max(raws)
        pos_at = {r: p for r, p in v}
        c = calib[f"{s}_arm_gripper"]
        result[s] = dict(raw_min=lo, raw_max=hi, pos_at_raw_min=round(pos_at[lo], 1), pos_at_raw_max=round(pos_at[hi], 1),
                         calib_range=[c["range_min"], c["range_max"]], samples=len(v), last_raw=raws[-1])
    return result


if __name__ == "__main__":
    main()
