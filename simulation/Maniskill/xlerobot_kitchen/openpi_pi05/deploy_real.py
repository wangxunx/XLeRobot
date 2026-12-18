#!/usr/bin/env python3
"""Run a pi0.5 XLeRobot kitchen policy (openpi policy server) on the real XLeRobot.

The policy server applies exactly the training transforms (quantile normalisation, delta actions relative to
the state sent with each request, absolute grippers, resize-with-pad); this client only does robot I/O:

  * motors are read/written in raw ticks (no LeRobot normalisation modes, no calibration writes);
  * raw ticks <-> the dataset units of v6 (LeRobot use_degrees values of the robot the sim data was
    calibrated on, REF_RANGES below): joint value = (raw - ref_mid) * 360/4095; the joints of this robot are
    assumed to read the same raw value in the same physical pose (LeRobot homing = calibration middle pose,
    the option-A assumption of the v6 joint map); grippers are aligned at the fully closed reading;
  * the wrist rolls never move in v6 (range < 0.3 deg): the state sent always carries the v6 value and the
    rolls are held at the v6 start pose;
  * the arms (and head) are first moved slowly to the v6 start pose (every v6 episode starts there);
  * actions are executed at the dataset rate (30 fps), --exec-steps of every 30-step chunk, with a per-step
    rate limit and the joint limits of this robot's calibration file.

  python openpi/scripts/serve_policy.py --port 8000 policy:checkpoint --policy.config pi05_xlerobot_kitchen_v6 \
      --policy.dir <checkpoint dir with model.safetensors + assets/>          # xle_openpi venv
  conda activate lerobot
  python deploy_real.py --robot xle1 --task "put the bread on the plate" --dry-run   # cameras + inference, no motion
  python deploy_real.py --robot xle1 --task "put the bread on the plate"             # start pose, Enter, run

Keys while running: Ctrl-C stops and holds the arms (then asks before releasing the torque).
"""
import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TICKS_PER_DEG = 4095 / 360
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIDES = ("left", "right")

# LeRobot calibration ranges of the robot the v6 sim data was mapped to (xle_sim_compare/poses_charuco,
# 2026-12-16); v6 values = (raw - (min + max) / 2) * 360 / 4095, grippers 100 * (raw - min) / (max - min)
REF_RANGES = {
    "left_arm_shoulder_pan": [877, 2744], "left_arm_shoulder_lift": [1195, 3538], "left_arm_elbow_flex": [625, 2814],
    "left_arm_wrist_flex": [884, 3162], "left_arm_wrist_roll": [1206, 4033], "left_arm_gripper": [2045, 3492],
    "head_motor_1": [0, 4091], "head_motor_2": [1491, 2760],
    "right_arm_shoulder_pan": [1274, 3385], "right_arm_shoulder_lift": [958, 3311], "right_arm_elbow_flex": [976, 3178],
    "right_arm_wrist_flex": [918, 3197], "right_arm_wrist_roll": [1225, 4075], "right_arm_gripper": [1713, 3163],
}
REF_CLOSED_RAW = {"left": 2076, "right": 1769}  # fully closed grippers of that robot
# v6: every episode starts here (dataset units); head = mean over episodes (tilt jitter +-5 deg in the data)
V6_START = {"left": [8.04, -92.97, 91.33, 54.74, -47.42, 2.14], "right": [-20.22, -72.58, 59.90, 51.71, -50.11, 3.86],
            "head": [-0.83, 9.28]}
DATASET_FPS = 30

# Robots (--robot, required). Add a new robot with probe_robot.py (ports, cameras, closed grippers).
# limits: raw joint ranges used for clipping: "ref" = REF_RANGES (the reference robot), or the path of that robot's
# LeRobot calibration json (range_min / range_max). The calibration-file path of the 2026-12-18 robot PC held xle2's
# calibration from 2026-12-17: never let LeRobot "restore" it on xle1.
_V4L = "/dev/v4l/by-path/pci-0000:c5:00.0-usb-0:{}:1.0-video-index0"
_TTY = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_{}-if00"
ROBOTS = {
    # the robot the v6 sim data / option-A joint map / plan-B calibration were made on (2026-12-15..16).
    # OBSOLETE since its LeRobot re-calibration on 2026-12-17 14:40 (use xle1b); kept for the record.
    "xle1": dict(ports={"left": _TTY.format("5C94086562"), "right": _TTY.format("5C94082059")},
                 cams={"head": _V4L.format("2.2.3"), "left_wrist": _V4L.format("2.4"), "right_wrist": _V4L.format("2.2.2")},
                 closed_raw={"left": 2076, "right": 1769}, limits="ref"),
    # xle1 after it was RE-CALIBRATED with LeRobot on 2026-12-17 14:40 (new homing offsets: the raw frame of the
    # v6 / plan-A / plan-B calibration is gone, same raw-equivalence assumption as xle2). HP ZBook PC (~/xunwang2).
    "xle1b": dict(ports={"left": _TTY.format("5C94086562"), "right": _TTY.format("5C94082059")},
                  cams={"head": _V4L.format("2.2.3"), "left_wrist": _V4L.format("2.4"), "right_wrist": _V4L.format("2.2.2")},
                  closed_raw={"left": 2032, "right": 2041},  # fingertips touching (probe 2026-12-18 14:50)
                  limits=str(Path.home() / ".cache/xlerobot/.cache/huggingface/lerobot/calibration/robots/xlerobot_2wheels/my_xlerobot_2wheels_lab.json")),
    # second robot (LeRobot calibration 2026-12-17 21:29), deploy tests 2026-12-18
    "xle2": dict(ports={"left": _TTY.format("5C93208417"), "right": _TTY.format("5C93152111")},
                 cams={"head": _V4L.format("2.2.3"), "left_wrist": _V4L.format("2.4"), "right_wrist": _V4L.format("2.2.4")},
                 closed_raw={"left": 2050, "right": 2075},  # fingertips just touching (probe 2026-12-18 14:00)
                 limits=str(Path.home() / ".cache/huggingface/lerobot/calibration/robots/xlerobot_2wheels/my_xlerobot_2wheels_lab.json")),
}
DEFAULT_PORTS = ROBOTS["xle2"]["ports"]  # backwards compatibility (park.py --robot overrides)
DEFAULT_CAMS = ROBOTS["xle2"]["cams"]
IMAGE_SIZE = {"head": (480, 360), "left_wrist": (320, 240), "right_wrist": (320, 240)}  # v6 resolutions (w, h)
# STS3215 IDs of the XLeRobot 0.4.0 buses (left bus: left arm + head, right bus: right arm + wheels 9/10)
MOTOR_IDS = {**{f"{s}_arm_{j}": i + 1 for s in ("left", "right") for i, j in
                enumerate(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"])},
             "head_motor_1": 7, "head_motor_2": 8}


def ref_mid(name):
    lo, hi = REF_RANGES[name]
    return (lo + hi) / 2


class Units:
    """raw ticks of this robot <-> v6 dataset units."""

    def __init__(self, closed_raw):
        self.closed = closed_raw  # this robot's fully closed gripper readings

    def joint_value(self, name, raw):
        return (raw - ref_mid(name)) / TICKS_PER_DEG

    def joint_raw(self, name, value):
        return value * TICKS_PER_DEG + ref_mid(name)

    def grip_value(self, side, raw):
        lo, hi = REF_RANGES[f"{side}_arm_gripper"]
        return 100 * (raw - self.closed[side] + REF_CLOSED_RAW[side] - lo) / (hi - lo)

    def grip_raw(self, side, value):
        lo, hi = REF_RANGES[f"{side}_arm_gripper"]
        return self.closed[side] - REF_CLOSED_RAW[side] + lo + value / 100 * (hi - lo)


class Camera(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {path}")
        self.frame, self.t, self.lock, self.running = None, 0.0, threading.Lock(), True

    def run(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t = f, time.time()

    def latest(self):
        with self.lock:
            return self.frame, self.t

    def stop(self):
        self.running = False
        self.join(timeout=2.0)
        self.cap.release()


class Robot:
    """Raw-tick access to both buses (left: left arm + head, right: right arm)."""

    def __init__(self, ports, limits="ref"):
        from lerobot.motors import Motor, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
        names = {"left": [f"left_arm_{j}" for j in ARM + ["gripper"]] + ["head_motor_1", "head_motor_2"],
                 "right": [f"right_arm_{j}" for j in ARM + ["gripper"]]}
        if limits == "ref":
            self.limits = {m: tuple(REF_RANGES[m]) for side in SIDES for m in names[side]}
        else:
            cal = json.loads(Path(limits).read_text())
            self.limits = {m: (cal[m]["range_min"], cal[m]["range_max"]) for side in SIDES for m in names[side]}
        self.buses = {s: FeetechMotorsBus(ports[s], {m: Motor(MOTOR_IDS[m], "sts3215", MotorNormMode.RANGE_M100_100)
                                                     for m in names[s]}) for s in SIDES}
        for b in self.buses.values():
            b.connect()
        self.names = names

    def read(self):
        out = {}
        for b in self.buses.values():
            out.update({k: float(v) for k, v in b.sync_read("Present_Position", normalize=False).items()})
        return out

    def write(self, goals):
        for s, b in self.buses.items():
            g = {m: int(round(np.clip(v, *self.limits[m]))) for m, v in goals.items() if m in self.names[s]}
            if g:
                b.sync_write("Goal_Position", g, normalize=False)

    def torque(self, on, motors=None):
        for s, b in self.buses.items():
            ms = [m for m in self.names[s] if motors is None or m in motors]
            if not ms:
                continue
            if on:
                pos = b.sync_read("Present_Position", ms, normalize=False)
                b.sync_write("Goal_Position", {m: int(v) for m, v in pos.items()}, normalize=False)
                b.enable_torque(ms)
            else:
                b.disable_torque(ms)

    def close(self):
        for b in self.buses.values():
            try:
                b.disconnect(disable_torque=False)
            except TypeError:
                b._close()


def ramp(robot, target, seconds, fps=30):
    """Move every motor in ``target`` (raw) linearly from its present position."""
    start = robot.read()
    n = max(1, int(seconds * fps))
    for k in range(1, n + 1):
        f = k / n
        robot.write({m: start[m] + f * (v - start[m]) for m, v in target.items()})
        time.sleep(1 / fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True, choices=sorted(ROBOTS), help="xle1 = the calibrated robot, xle2 = the second one")
    ap.add_argument("--task", required=True, help="prompt, best one of the v6 task strings")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dry-run", action="store_true", help="no torque / no motion: cameras + inference + logs only")
    ap.add_argument("--max-chunks", type=int, default=40)
    ap.add_argument("--exec-steps", type=int, default=15, help="actions executed per 30-step chunk (at 30 fps)")
    ap.add_argument("--anchor", choices=["cmd", "state"], default="cmd",
                    help="joint targets = (last commanded position | measured position at the request) + the chunk's "
                         "delta; 'cmd' avoids the creep from the servos' steady-state error under gravity")
    ap.add_argument("--no-frames", action="store_true", help="do not save the camera frames of every request")
    ap.add_argument("--max-step-deg", type=float, default=1.5, help="per-step joint change limit (30 fps)")
    ap.add_argument("--max-step-grip", type=float, default=4.0, help="per-step gripper change limit (0..100 units)")
    ap.add_argument("--start-seconds", type=float, default=6.0)
    ap.add_argument("--no-head", action="store_true", help="leave the head where it is")
    ap.add_argument("--closed-raw", default=None, help="override: fully closed gripper raw readings L,R")
    ap.add_argument("--left-port", default=None)
    ap.add_argument("--right-port", default=None)
    ap.add_argument("--cam-head", default=None)
    ap.add_argument("--cam-left", default=None)
    ap.add_argument("--cam-right", default=None)
    a = ap.parse_args()
    prof = ROBOTS[a.robot]
    a.left_port = a.left_port or prof["ports"]["left"]
    a.right_port = a.right_port or prof["ports"]["right"]
    a.cam_head = a.cam_head or prof["cams"]["head"]
    a.cam_left = a.cam_left or prof["cams"]["left_wrist"]
    a.cam_right = a.cam_right or prof["cams"]["right_wrist"]
    a.closed_raw = a.closed_raw or f"{prof['closed_raw']['left']},{prof['closed_raw']['right']}"
    print(f"robot {a.robot}: ports {a.left_port.split('Serial_')[-1][:10]}/{a.right_port.split('Serial_')[-1][:10]}, "
          f"closed grippers {a.closed_raw}, limits from {prof['limits']}")

    # openpi checkout next to this script (W=<install dir>), else the default install dir
    for cand in (HERE / "openpi/packages/openpi-client/src", Path.home() / "project/xle_openpi/openpi/packages/openpi-client/src"):
        if cand.is_dir():
            sys.path.insert(0, str(cand))
            break
    from openpi_client import websocket_client_policy

    cl, cr = (float(v) for v in a.closed_raw.split(","))
    units = Units({"left": cl, "right": cr})
    log_dir = HERE / "deploy_logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / "log.jsonl", "a")
    print("log:", log_dir)

    cams = {k: Camera(p) for k, p in (("head", a.cam_head), ("left_wrist", a.cam_left), ("right_wrist", a.cam_right))}
    for c in cams.values():
        c.start()
    time.sleep(2.0)  # let auto exposure settle

    def images():
        out = {}
        for k, c in cams.items():
            f, t = c.latest()
            if f is None or time.time() - t > 0.5:
                raise RuntimeError(f"camera {k}: no fresh frame")
            out[k] = cv2.cvtColor(cv2.resize(f, IMAGE_SIZE[k], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return out

    robot = Robot({"left": a.left_port, "right": a.right_port}, prof["limits"])
    raw = robot.read()

    def state_v6(raw):
        s = []
        for side in SIDES:
            for k, j in enumerate(ARM):
                m = f"{side}_arm_{j}"
                s.append(V6_START[side][4] if j == "wrist_roll" else units.joint_value(m, raw[m]))
            s.append(units.grip_value(side, raw[f"{side}_arm_gripper"]))
        return np.array(s + V6_START["head"] + [0.0, 0.0, 0.0], dtype=np.float32)

    # v6 start pose in this robot's raw ticks
    start_raw = {}
    for side in SIDES:
        for k, j in enumerate(ARM):
            start_raw[f"{side}_arm_{j}"] = units.joint_raw(f"{side}_arm_{j}", V6_START[side][k])
        start_raw[f"{side}_arm_gripper"] = units.grip_raw(side, V6_START[side][5])
    if not a.no_head:
        start_raw["head_motor_1"] = units.joint_raw("head_motor_1", V6_START["head"][0])
        start_raw["head_motor_2"] = units.joint_raw("head_motor_2", V6_START["head"][1])
    print("present raw:", {k: int(v) for k, v in raw.items()})
    print("v6 start raw:", {k: int(round(v)) for k, v in start_raw.items()})
    print("present state (v6 units):", np.round(state_v6(raw)[:12], 1).tolist())

    client = websocket_client_policy.WebsocketClientPolicy(host=a.host, port=a.port)
    print("server metadata:", client.get_server_metadata())

    if a.dry_run:
        imgs = images()
        for k, im in imgs.items():
            cv2.imwrite(str(log_dir / f"sent_{k}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        for i in range(3):
            st = state_v6(robot.read())
            t0 = time.time()
            chunk = np.asarray(client.infer({"observation/state": st, "observation/head": imgs["head"],
                                             "observation/left_wrist": imgs["left_wrist"],
                                             "observation/right_wrist": imgs["right_wrist"], "prompt": a.task})["actions"])
            dt = time.time() - t0
            print(f"[dry] inference {dt * 1000:.0f} ms; chunk {chunk.shape}; first/last target - state (deg / grip):")
            print("   ", np.round(chunk[0, :12] - st[:12], 1).tolist())
            print("   ", np.round(chunk[-1, :12] - st[:12], 1).tolist())
            log.write(json.dumps(dict(t=time.time(), dry=True, state=st.tolist(), chunk=chunk[:, :12].tolist(), infer_s=dt)) + "\n")
            imgs = images()
        print("dry run done; images sent to the policy:", log_dir)
        for c in cams.values():
            c.stop()
        robot.close()
        return

    motors = list(start_raw)
    dist = {m: abs(start_raw[m] - raw[m]) / TICKS_PER_DEG for m in motors}
    print("distance to the start pose (deg / raw/11.4 for grippers):", {m: round(d, 1) for m, d in dist.items()})
    if input("Support the arms if needed. Type 'go' + Enter to switch the torque on and move there: ").strip() != "go":
        for c in cams.values():
            c.stop()
        robot.close()
        return
    robot.torque(True, motors)
    print(f"torque ON. Moving to the v6 start pose in {a.start_seconds:.0f} s ...")
    ramp(robot, start_raw, a.start_seconds)
    time.sleep(0.5)
    print("at start pose:", np.round(state_v6(robot.read())[:12], 1).tolist())
    for k, im in images().items():
        cv2.imwrite(str(log_dir / f"start_{k}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    input("Check the arms and the scene, then press Enter to start the policy (Ctrl-C aborts) ")

    hold_roll = {f"{s}_arm_wrist_roll": start_raw[f"{s}_arm_wrist_roll"] for s in SIDES}
    cmd = robot.read()
    cmd.update({m: float(np.clip(v, *robot.limits[m])) for m, v in start_raw.items()})  # last ramp command
    frames_dir = log_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    try:
        for n in range(a.max_chunks):
            raw = robot.read()
            st = state_v6(raw)
            imgs = images()
            base_cmd = dict(cmd)  # commanded positions at the request (anchor of the chunk's deltas)
            if not a.no_frames:
                for k_, im in imgs.items():
                    cv2.imwrite(str(frames_dir / f"{n:03d}_{k_}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 85])
            t0 = time.time()
            chunk = np.asarray(client.infer({"observation/state": st, "observation/head": imgs["head"],
                                             "observation/left_wrist": imgs["left_wrist"],
                                             "observation/right_wrist": imgs["right_wrist"], "prompt": a.task})["actions"])
            dt = time.time() - t0
            log.write(json.dumps(dict(t=t0, chunk_i=n, state=st.tolist(), chunk=chunk[:, :12].tolist(), infer_s=dt,
                                      anchor=a.anchor, raw={m: raw[m] for m in cmd if m in raw},
                                      cmd={m: float(v) for m, v in base_cmd.items()})) + "\n")
            log.flush()
            print(f"chunk {n}: inference {dt * 1000:.0f} ms; target-state step0 {np.round(chunk[0, :12] - st[:12], 1).tolist()}")
            for k in range(min(a.exec_steps, len(chunk))):
                t_step = time.time()
                goal = dict(hold_roll)
                for si, side in enumerate(SIDES):
                    base = 6 * si
                    for jj, j in enumerate(ARM[:4]):
                        m = f"{side}_arm_{j}"
                        if a.anchor == "cmd":  # chunk delta (target - state sent) applied to the commanded position
                            tgt = base_cmd[m] + (chunk[k, base + jj] - st[base + jj]) * TICKS_PER_DEG
                        else:
                            tgt = units.joint_raw(m, chunk[k, base + jj])
                        lim = a.max_step_deg * TICKS_PER_DEG
                        goal[m] = cmd[m] + np.clip(tgt - cmd[m], -lim, lim)
                    m = f"{side}_arm_gripper"
                    tgt = units.grip_raw(side, chunk[k, base + 5])
                    lim = a.max_step_grip / 100 * np.diff(REF_RANGES[m])[0]
                    goal[m] = cmd[m] + np.clip(tgt - cmd[m], -lim, lim)
                robot.write(goal)
                cmd.update(goal)
                time.sleep(max(0.0, 1 / DATASET_FPS - (time.time() - t_step)))
    except KeyboardInterrupt:
        print("\nstopped - holding position")
    finally:
        for c in cams.values():
            c.stop()
        try:
            ans = input("support the arms, then Enter = release torque, 'k' + Enter = keep holding and exit: ")
        except (EOFError, KeyboardInterrupt):
            ans = "k"
        if ans.strip().lower() != "k":
            robot.torque(False, motors)
        robot.close()
        log.close()
        print("log:", log_dir)


if __name__ == "__main__":
    main()
