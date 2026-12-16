"""Read-only snapshot of all XLeRobot joints plus the three cameras, for real-vs-sim comparison.

Never writes to the motors (no torque change), so arms can be posed by hand before capturing.

Usage:
    python capture_pose.py <pose_name> [--note "..."] [--board "..."]
    python capture_pose.py --live [--prefix arm_board_] [--note "..."]
        live preview window (needs the local desktop); SPACE = capture <prefix>NN, Q/ESC = quit
    --board-type charuco (default) | checker
Output: poses/<pose_name>/{joints.json, head.png, left_wrist.png, right_wrist.png}

Boards:
  charuco - calib/charuco_7x5_35mm_A4.pdf: 7x5 squares of 35 mm, ArUco DICT_4X4_50 markers of 26 mm
            (24 inner corners, each identified by id: partial views are fine). A camera counts as
            "board OK" with >= CHARUCO_MIN_CORNERS corners.
  checker - calib/checkerboard_9x6_25mm_A4.pdf: 9x6 inner corners, only full views are detected.
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

ROOT = Path(__file__).resolve().parent
CALIB = Path.home() / ".cache/huggingface/lerobot/calibration/robots/xlerobot_2wheels/my_xlerobot_2wheels_lab.json"
RIGHT_ZERO = Path("/home/amd/project/xle_act_deploy/right_arm_zero.json")

PORTS = {
    "left": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94086562-if00",
    "right": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94082059-if00",
}
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
BUS_MOTORS = {
    "left": [f"left_arm_{j}" for j in ARM] + ["head_motor_1", "head_motor_2"],
    "right": [f"right_arm_{j}" for j in ARM],
}
CAMERAS = {
    "head": "/dev/v4l/by-path/pci-0000:c5:00.0-usb-0:2.2.3:1.0-video-index0",
    "left_wrist": "/dev/v4l/by-path/pci-0000:c5:00.0-usb-0:2.4:1.0-video-index0",
    "right_wrist": "/dev/v4l/by-path/pci-0000:c5:00.0-usb-0:2.2.2:1.0-video-index0",
}
W, H, FPS = 640, 480, 30
TICKS_PER_REV = 4096


def make_bus(side, calib):
    motors, cal = {}, {}
    for name in BUS_MOTORS[side]:
        c = calib[name]
        mode = MotorNormMode.RANGE_0_100 if name.endswith("gripper") else MotorNormMode.RANGE_M100_100
        motors[name] = Motor(c["id"], "sts3215", mode)
        cal[name] = MotorCalibration(**c)
    return FeetechMotorsBus(PORTS[side], motors, calibration=cal)


def read_joints(buses, n):
    raw = {m: [] for b in buses.values() for m in b.motors}
    for _ in range(n):
        for b in buses.values():
            for m, v in b.sync_read("Present_Position", normalize=False).items():
                raw[m].append(v)
        time.sleep(0.01)
    return raw


def open_cameras():
    caps = {}
    for name, path in CAMERAS.items():
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {name}: {path}")
        caps[name] = cap
    for _ in range(40):
        for cap in caps.values():
            cap.grab()
    return caps


def camera_props(cap):
    props = {
        "width": cv2.CAP_PROP_FRAME_WIDTH,
        "height": cv2.CAP_PROP_FRAME_HEIGHT,
        "fps": cv2.CAP_PROP_FPS,
        "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
        "exposure": cv2.CAP_PROP_EXPOSURE,
        "gain": cv2.CAP_PROP_GAIN,
        "brightness": cv2.CAP_PROP_BRIGHTNESS,
        "sharpness": cv2.CAP_PROP_SHARPNESS,
        "auto_wb": cv2.CAP_PROP_AUTO_WB,
        "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    }
    return {k: cap.get(p) for k, p in props.items()}


PATTERN = (9, 6)  # checkerboard inner corners
CHARUCO = dict(squares=(7, 5), square_m=0.035, marker_m=0.026, dictionary="DICT_4X4_50")
CHARUCO_MIN_CORNERS = 6
BOARD_TYPE = "charuco"  # set from --board-type in main()
_charuco_detector = None


# From the head camera (~0.5 m) a 26 mm marker is ~17 px wide (2-3 px per data cell) and the default
# ArUco settings decode only a few of them. Tuned thresholds + marker refinement + 2x upscaling bring the
# head view from 0-10 to 14-24 of 24 corners (PnP reprojection 0.2-0.4 px, so no false ids).
CHARUCO_UPSCALE = 2


def charuco_detector():
    global _charuco_detector
    if _charuco_detector is None:
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CHARUCO["dictionary"]))
        board = cv2.aruco.CharucoBoard(CHARUCO["squares"], CHARUCO["square_m"], CHARUCO["marker_m"], d)
        dp = cv2.aruco.DetectorParameters()
        dp.adaptiveThreshWinSizeMin, dp.adaptiveThreshWinSizeMax, dp.adaptiveThreshWinSizeStep = 3, 33, 2
        dp.minMarkerPerimeterRate = 0.01
        dp.polygonalApproxAccuracyRate = 0.06
        dp.perspectiveRemovePixelPerCell = 10
        dp.perspectiveRemoveIgnoredMarginPerCell = 0.2
        dp.errorCorrectionRate = 0.8
        dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        cp = cv2.aruco.CharucoParameters()
        cp.tryRefineMarkers = True
        _charuco_detector = cv2.aruco.CharucoDetector(board, cp, dp)
    return _charuco_detector


def _detect_charuco(frame):
    """{"ids", "corners_px", "marker_ids", "marker_corners_px"} (original-image pixels) or None."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = CHARUCO_UPSCALE
    if k > 1:
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    cc, ci, mc, mi = charuco_detector().detectBoard(g)
    if ci is None or len(ci) == 0:
        return None
    # pixel centres: x_orig = (x_up + 0.5) / k - 0.5
    to_orig = lambda a: ((np.asarray(a, dtype=np.float64).reshape(-1, 2) + 0.5) / k - 0.5).round(3).tolist()
    return {
        "ids": ci.ravel().astype(int).tolist(),
        "corners_px": to_orig(cc),
        "marker_ids": [] if mi is None else mi.ravel().astype(int).tolist(),
        "marker_corners_px": [] if mc is None else [to_orig(m) for m in mc],
        "detector": f"tuned ArUco params, tryRefineMarkers, {k}x upscale",
    }


def detect_board(frame):
    if BOARD_TYPE == "charuco":
        return _detect_charuco(frame)
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, PATTERN, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, c = cv2.findChessboardCornersSB(g, PATTERN, flags=cv2.CALIB_CB_EXHAUSTIVE)
    return c.reshape(-1, 2).round(3).tolist() if ok else None


def detect_board_fast(frame):
    """Nx2 corner pixels for the preview, or None."""
    if BOARD_TYPE == "charuco":
        r = _detect_charuco(frame)
        return None if r is None else np.asarray(r["corners_px"])
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, PATTERN, flags=cv2.CALIB_CB_EXHAUSTIVE)
    return c.reshape(-1, 2) if ok else None


def board_ok(found) -> bool:
    if found is None:
        return False
    n = len(found["ids"]) if isinstance(found, dict) else len(found)
    return n >= (CHARUCO_MIN_CORNERS if BOARD_TYPE == "charuco" else 1)


def snapshot(buses, caps, calib, right_zero, pose_name, note="", board="", samples=15):
    out_dir = ROOT / "poses" / pose_name
    before = read_joints(buses, samples)
    t_img = time.time()
    for cap in caps.values():
        cap.grab()
    frames = {name: cap.retrieve()[1] for name, cap in caps.items()}
    cam_props = {name: camera_props(cap) for name, cap in caps.items()}
    after = read_joints(buses, samples)
    torque = {m: int(b.read("Torque_Enable", m, normalize=False)) for b in buses.values() for m in b.motors}

    joints = {}
    for side, b in buses.items():
        for m in b.motors:
            s = before[m] + after[m]
            raw = float(np.mean(s))
            c = calib[m]
            lo, hi = c["range_min"], c["range_max"]
            bounded = min(hi, max(lo, raw))
            if m.endswith("gripper"):
                obs = (bounded - lo) / (hi - lo) * 100
            else:
                obs = (bounded - lo) / (hi - lo) * 200 - 100
            entry = {
                "id": c["id"],
                "bus": side,
                "raw": round(raw, 1),
                "raw_std": round(float(np.std(s)), 2),
                "raw_drift_during_capture": round(float(np.mean(after[m]) - np.mean(before[m])), 1),
                "lerobot_obs": round(obs, 3),
                "lerobot_obs_mode": "RANGE_0_100" if m.endswith("gripper") else "RANGE_M100_100",
                "deg_from_calib_mid": round((raw - (lo + hi) / 2) * 360 / (TICKS_PER_REV - 1), 2),
                "calib_range": [lo, hi],
                "torque_enabled": torque[m],
            }
            joint = m.removeprefix("right_arm_")
            if side == "right" and right_zero and joint in right_zero:
                off, d = right_zero[joint]["offset"], right_zero[joint]["direction"]
                entry["rad_urdf_estimate"] = round(d * (raw - off) * 2 * math.pi / TICKS_PER_REV, 4)
            joints[m] = entry

    corners = {name: detect_board(f) for name, f in frames.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, f in frames.items():
        cv2.imwrite(str(out_dir / f"{name}.png"), f)

    scene_file = ROOT / "scene.json"
    scene = json.loads(scene_file.read_text()) if scene_file.exists() else {}
    record = {
        "pose_name": pose_name,
        "note": note,
        "board": board or scene.pop("board", ""),
        "scene": scene,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "image_timestamp_unix": t_img,
        "observation": {f"{m}.pos": joints[m]["lerobot_obs"] for m in joints},
        "joints": joints,
        "cameras": {
            name: {
                "file": f"{name}.png",
                "device": path,
                "resolution": [W, H],
                "fourcc": "MJPG",
                "saved_color_order": "BGR (cv2.imwrite PNG; lerobot feeds RGB to policies)",
                "capture_props": cam_props[name],
                "board_corners_px": corners[name],
            }
            for name, path in CAMERAS.items()
        },
        "conventions": {
            "raw": "STS3215 Present_Position ticks (homing offset already applied), 4096 ticks/rev",
            "lerobot_obs": "exactly what XLerobot2Wheels.get_observation() returns with use_degrees=False",
            "deg_from_calib_mid": "what use_degrees=True would return: (raw - (min+max)/2) * 360/4095",
            "rad_urdf_estimate": "right arm only: dir*(raw-offset)*2pi/4096 from hand-measured URDF zero "
                                 "(xle_act_deploy/right_arm_zero.json); left arm and head have no measured zero",
            "board_corners_px": (f"ChArUco {CHARUCO}: dict with charuco corner ids (0..23, row-major) + their pixel "
                                 "coordinates and the detected ArUco marker ids/corners; null if no corner was found"
                                 if BOARD_TYPE == "charuco" else
                                 "54 inner corners (9x6) from findChessboardCornersSB, row-major along the 9-corner "
                                 "axis; null if the full board was not detected"),
            "board_type": BOARD_TYPE,
        },
        "calibration_file": str(CALIB),
        "right_arm_zero": right_zero,
    }
    (out_dir / "joints.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))

    print(f"saved {out_dir}")
    for m, j in joints.items():
        extra = f"  rad {j['rad_urdf_estimate']:+.3f}" if "rad_urdf_estimate" in j else ""
        print(f"  {m:24s} raw {j['raw']:7.1f}  obs {j['lerobot_obs']:+8.2f}  deg {j['deg_from_calib_mid']:+7.1f}"
              f"  torque {j['torque_enabled']}{extra}")
    if BOARD_TYPE == "charuco":
        print("  charuco corners:", {n: (0 if c is None else len(c["ids"])) for n, c in corners.items()})
    else:
        print("  full board detected:", {n: c is not None for n, c in corners.items()})
    moving = [m for m, j in joints.items() if abs(j["raw_drift_during_capture"]) > 3 or j["raw_std"] > 3]
    if moving:
        print("WARNING: joints moved during capture, re-capture this pose:", moving)
    return corners, moving


def next_name(prefix):
    n = 1
    while (ROOT / "poses" / f"{prefix}{n:02d}").exists():
        n += 1
    return f"{prefix}{n:02d}"


def live(buses, caps, calib, right_zero, args):
    win = "XLeRobot capture  [SPACE]=capture  [Q]=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    found, msg, i = {}, "", 0
    while True:
        frames = {name: cap.read()[1] for name, cap in caps.items()}
        name_i = list(frames)[i % len(frames)]
        found[name_i] = detect_board_fast(frames[name_i])
        i += 1
        tiles = []
        for name, f in frames.items():
            v = f.copy()
            c = found.get(name)
            n = 0 if c is None else len(c)
            ok = n >= (CHARUCO_MIN_CORNERS if BOARD_TYPE == "charuco" else 1)
            col = (0, 200, 0) if ok else ((0, 165, 255) if n else (0, 0, 255))  # green / orange / red (BGR)
            if c is not None:
                for x, y in c:
                    cv2.circle(v, (int(x), int(y)), 4, col, -1)
            cv2.rectangle(v, (0, 0), (W - 1, H - 1), col, 6)
            label = (f"{name}: {n} corners" + (" OK" if ok else "")) if BOARD_TYPE == "charuco" else \
                f"{name}: {'BOARD OK' if ok else 'no full board'}"
            cv2.putText(v, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
            tiles.append(v)
        view = np.hstack(tiles)
        try:
            g = buses["right"].sync_read("Present_Position", normalize=False)["right_arm_gripper"]
            status, color = f"next: {next_name(args.prefix)}   right gripper raw {g}   {msg}", (255, 255, 255)
        except ConnectionError:
            status, color = "MOTORS NOT RESPONDING - check robot power, captures disabled", (0, 0, 255)
            g = None
        bar = np.zeros((50, view.shape[1], 3), np.uint8)
        cv2.putText(bar, status, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow(win, np.vstack([view, bar]))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" ") and g is not None:
            name = next_name(args.prefix)
            try:
                corners, moving = snapshot(buses, caps, calib, right_zero, name, args.note, args.board, args.samples)
            except ConnectionError as e:
                msg = "capture FAILED (motors not responding), nothing saved"
                print(e)
                continue
            ok = [n for n, c in corners.items() if board_ok(c)]
            msg = f"saved {name}, board in: {','.join(ok) or 'none'}" + ("  MOVED - redo" if moving else "")
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pose_name", nargs="?")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--prefix", default="arm_board_")
    ap.add_argument("--note", default="")
    ap.add_argument("--board", default="", help="board type / size / placement relative to base")
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--board-type", choices=["charuco", "checker"], default="charuco")
    args = ap.parse_args()
    if not args.live and not args.pose_name:
        ap.error("give a pose_name or --live")
    global BOARD_TYPE
    BOARD_TYPE = args.board_type

    calib = json.loads(CALIB.read_text())
    right_zero = json.loads(RIGHT_ZERO.read_text()) if RIGHT_ZERO.exists() else None
    buses = {s: make_bus(s, calib) for s in PORTS}
    for b in buses.values():
        b.connect()
    caps = open_cameras()
    try:
        if args.live:
            live(buses, caps, calib, right_zero, args)
        else:
            snapshot(buses, caps, calib, right_zero, args.pose_name, args.note, args.board, args.samples)
    finally:
        for cap in caps.values():
            cap.release()
        for b in buses.values():
            b._close()


if __name__ == "__main__":
    main()
