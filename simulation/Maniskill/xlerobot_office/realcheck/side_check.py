"""Read-only left/right check of the arm buses with the cameras (run on the robot computer).

Captures every camera once with all grippers closed, then waits until exactly one gripper is held open
(gripper.pos > 50 for ~1 s while the other stays < 20) and captures every camera again. Which bus saw
the open gripper, which side of the head image shows it and which wrist camera sees its own fingers open
must agree. Nothing is written to the motors.

  python side_check.py --calib <lerobot calibration json> --port-a <bus A> --port-b <bus B> \\
      --cams /dev/v4l/by-path/... [...] --out ~/xle_office_check/sidecheck
"""

import argparse
import json
import time
from pathlib import Path

import cv2

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


def grab(cams):
    out = {}
    for name, dev in cams.items():
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        frame = None
        for _ in range(15):  # let exposure settle
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        out[name] = frame
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--port-a", required=True)
    ap.add_argument("--port-b", required=True)
    ap.add_argument("--cams", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    calib = json.loads(Path(a.calib).expanduser().read_text())
    # both buses carry a motor with id 6 = gripper; its calibration is the same per side up to a few ticks,
    # use the left entry for the 0..100 conversion of both (only the open / closed decision matters here)
    c = calib["left_arm_gripper"]
    buses = {}
    for tag, port in (("A", a.port_a), ("B", a.port_b)):
        buses[tag] = FeetechMotorsBus(port, {"g": Motor(c["id"], "sts3215", MotorNormMode.RANGE_0_100)},
                                      calibration={"g": MotorCalibration(**c)})
        buses[tag].connect()
    cams = {f"cam{i}_{Path(d).name.split('usb-0:')[-1].split(':')[0] if 'usb-0:' in d else Path(d).name}": d
            for i, d in enumerate(a.cams)}
    read = lambda: {t: round(float(b.sync_read("Present_Position")["g"]), 1) for t, b in buses.items()}  # noqa: E731
    result = {"ports": {"A": a.port_a, "B": a.port_b}, "cams": cams, "baseline": read()}
    for name, img in grab(cams).items():
        if img is not None:
            cv2.imwrite(str(out / f"baseline_{name}.jpg"), img)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("baseline", result["baseline"], "- now hold ONE gripper open", flush=True)
    t0, held = time.time(), 0
    while time.time() - t0 < a.timeout:
        r = read()
        opened = [t for t, v in r.items() if v > 50]
        closed = [t for t, v in r.items() if v < 20]
        held = held + 1 if len(opened) == 1 and len(closed) == 1 else 0
        if held >= 10:
            result["open_reading"] = r
            result["open_bus"] = opened[0]
            result["open_port"] = result["ports"][opened[0]]
            for name, img in grab(cams).items():
                if img is not None:
                    cv2.imwrite(str(out / f"open_{name}.jpg"), img)
            result["after_capture"] = read()
            break
        time.sleep(0.1)
    for b in buses.values():
        b.disconnect(disable_torque=False)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
