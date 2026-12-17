#!/usr/bin/env python3
"""Run a pi0.5 XLeRobot kitchen policy (openpi websocket server) on the real XLeRobot 0.4.0.

Checkpoint: hf wangxun1010/pi05_xlerobot_kitchen_v6 (openpi config pi05_xlerobot_kitchen_v6), trained on sim data
whose joint values are exactly what this robot reads with its LeRobot calibration (joint_map_xle040.yaml):
  arms / head: deg = (raw - (range_min + range_max) / 2) * 360 / 4095      grippers: 100 * (raw - min) / (max - min)
This script reads / writes raw ticks and converts with the same formulas (independent of LeRobot's norm modes).

Policy I/O: observation/head 360x480, observation/{left,right}_wrist 240x320 (uint8 RGB, resized from the 640x480
cameras), observation/state (17), prompt -> actions [30, 17] absolute targets at 30 fps. Only the arm + gripper
dims are used; the head is held still and the base never moves.

Every training episode starts from one fixed rest pose (START below, head tilt 5-15 deg) with only ONE arm doing
the task. Put the robot in front of a table at the sim work height (0.74 m) with the object within reach of that arm.

  # server on the same machine (openpi + openpi_xlerobot.patch from the HF repo):
  #   python scripts/serve_policy.py --port 8000 policy:checkpoint \
  #       --policy.config pi05_xlerobot_kitchen_v6 --policy.dir <checkpoint dir>
  python run_pi05.py --arm left --prompt "put the apple in the bowl" --goto-start          # move to START (slow)
  python run_pi05.py --arm left --prompt "put the apple in the bowl"                       # dry run: no motor writes
  python run_pi05.py --arm left --prompt "put the apple in the bowl" --execute             # run the policy
  python run_pi05.py ... --execute --async      # infer the next chunk while executing (for slow inference)

Safety: only --arm is driven, the other arm and the head are held where they are (torque on). Targets are clamped
to the calibration range and to --max-step-deg / --max-step-grip per 30 Hz step (training data: <= 4.6 deg and
<= 14 per step). The first chunk must start within --max-first-dev deg of the current pose, else abort.
--goto-start also writes XLerobot.configure()'s position PID (P 16, I 0, D 43) with the torque briefly off; --execute
only locks the motors where they are. Ctrl-C: hold position, then asks before releasing the torque (answer 'k' to
keep holding, e.g. after --goto-start).
Stop any other program that uses the motor buses or cameras first.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_pose import ARM, BUS_MOTORS, CALIB, CAMERAS, FPS, H, W, make_bus  # noqa: E402

STATE_KEYS = [f"left_arm_{j}" for j in ARM] + [f"right_arm_{j}" for j in ARM] + ["head_motor_1", "head_motor_2"]
# observation.state (17) = STATE_KEYS (.pos) + x.vel, y.vel, theta.vel (always 0: the base never moves)
START = {  # first frame of every v6 training episode (LeRobot use_degrees units, grippers 0..100)
    "left_arm_shoulder_pan": 8.0, "left_arm_shoulder_lift": -93.0, "left_arm_elbow_flex": 91.3,
    "left_arm_wrist_flex": 54.7, "left_arm_wrist_roll": -47.4, "left_arm_gripper": 2.1,
    "right_arm_shoulder_pan": -20.2, "right_arm_shoulder_lift": -72.6, "right_arm_elbow_flex": 59.9,
    "right_arm_wrist_flex": 51.7, "right_arm_wrist_roll": -50.1, "right_arm_gripper": 3.9,
    "head_motor_1": -0.8, "head_motor_2": 9.7,  # head tilt varies 4.7..14.6 in training
}
IMG_SIZES = {"head": (480, 360), "left_wrist": (320, 240), "right_wrist": (320, 240)}  # (w, h) as trained
DT = 1.0 / 30


class Units:
    """raw ticks <-> LeRobot use_degrees values, per motor, from the LeRobot calibration file."""

    def __init__(self, calib):
        self.c = {m: (calib[m]["range_min"], calib[m]["range_max"]) for m in STATE_KEYS}

    def value(self, m, raw):
        lo, hi = self.c[m]
        if m.endswith("gripper"):
            return 100.0 * (raw - lo) / (hi - lo)
        return (raw - (lo + hi) / 2) * 360.0 / 4095

    def raw(self, m, v):
        lo, hi = self.c[m]
        r = lo + v / 100.0 * (hi - lo) if m.endswith("gripper") else v * 4095 / 360.0 + (lo + hi) / 2
        return int(round(min(hi, max(lo, r))))


class Camera(threading.Thread):
    """Keeps only the newest frame of one V4L2 camera (no stale buffered frames)."""

    def __init__(self, name, path):
        super().__init__(daemon=True)
        self.name, self.frame, self.t, self.lock, self.stop = name, None, 0.0, threading.Lock(), False
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {name}: {path}")
        self.cap = cap

    def run(self):
        while not self.stop:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t = f, time.time()

    def get(self):
        """RGB uint8 at the training resolution, and the frame age in seconds."""
        with self.lock:
            f, t = self.frame, self.t
        if f is None:
            raise RuntimeError(f"no frame from camera {self.name}")
        if f.shape[:2] != (H, W):
            raise RuntimeError(f"camera {self.name} gives {f.shape[1]}x{f.shape[0]}, expected {W}x{H}")
        rgb = cv2.cvtColor(cv2.resize(f, IMG_SIZES[self.name], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return rgb, time.time() - t


class Robot:
    def __init__(self, units):
        calib = json.loads(CALIB.read_text())
        self.units, self.buses = units, {s: make_bus(s, calib) for s in ("left", "right")}
        self.side = {m: s for s, ms in BUS_MOTORS.items() for m in ms}
        for b in self.buses.values():
            b.connect()

    def read(self):
        v = {}
        for s, b in self.buses.items():
            for m, r in b.sync_read("Present_Position", normalize=False).items():
                if m in self.units.c:
                    v[m] = self.units.value(m, r)
        return v

    def state17(self, v):
        return np.array([v[m] for m in STATE_KEYS] + [0.0, 0.0, 0.0], dtype=np.float32)

    def write(self, targets):
        for s, b in self.buses.items():
            g = {m: self.units.raw(m, x) for m, x in targets.items() if self.side[m] == s}
            if g:
                b.sync_write("Goal_Position", g, normalize=False)

    def configure(self, motors):
        """Same position-mode PID as XLerobot.configure() (P 16, I 0, D 43); motors must be torque-free."""
        for s, b in self.buses.items():
            ms = [m for m in motors if self.side[m] == s]
            if not ms:
                continue
            b.disable_torque(ms)
            for m in ms:
                for reg, val in (("P_Coefficient", 16), ("I_Coefficient", 0), ("D_Coefficient", 43)):
                    b.write(reg, m, val)

    def hold(self, motors):
        """Goal = Present, then torque on: nothing moves."""
        for s, b in self.buses.items():
            ms = [m for m in motors if self.side[m] == s]
            if ms:
                pos = b.sync_read("Present_Position", ms, normalize=False)
                b.sync_write("Goal_Position", {m: int(p) for m, p in pos.items()}, normalize=False)
                b.enable_torque(ms)

    def release(self, motors):
        for s, b in self.buses.items():
            ms = [m for m in motors if self.side[m] == s]
            if ms:
                b.disable_torque(ms)

    def close(self):
        for b in self.buses.values():
            try:
                b.disconnect(disable_torque=False)
            except TypeError:
                b._close()
            except Exception:  # noqa: BLE001
                pass


def goto(robot, targets, speed_dps, grip_speed=30.0):
    """Linear interpolation from the current pose to `targets` at <= speed_dps (grippers: grip_speed units/s)."""
    cur = robot.read()
    d = {m: targets[m] - cur[m] for m in targets}
    t_total = max(abs(x) / (grip_speed if m.endswith("gripper") else speed_dps) for m, x in d.items())
    n = max(1, int(np.ceil(t_total / DT)))
    print(f"moving to start pose in {n * DT:.1f} s (max |d| {max(abs(x) for x in d.values()):.1f})")
    t0 = time.time()
    for i in range(1, n + 1):
        robot.write({m: cur[m] + d[m] * i / n for m in targets})
        time.sleep(max(0.0, t0 + i * DT - time.time()))
    time.sleep(0.5)
    after = robot.read()
    for m in targets:
        print(f"  {m:24s} target {targets[m]:+7.1f}  now {after[m]:+7.1f}")


def make_obs(cams, state, prompt):
    obs = {"observation/state": state, "prompt": prompt}
    ages = {}
    for name, cam in cams.items():
        obs[f"observation/{name}"], ages[name] = cam.get()
    return obs, ages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right"], required=True, help="the arm that does the task")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--execute", action="store_true", help="drive the motors (default: dry run)")
    ap.add_argument("--goto-start", action="store_true", help="only move both arms + head to START, then hold")
    ap.add_argument("--start-speed", type=float, default=15.0, help="deg/s for --goto-start")
    ap.add_argument("--head-tilt", type=float, default=START["head_motor_2"], help="head tilt for --goto-start")
    ap.add_argument("--steps-per-chunk", type=int, default=10, help="sync mode: actions executed per inference")
    ap.add_argument("--async", dest="async_", action="store_true",
                    help="infer the next chunk while executing; actions are aligned to the observation time")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--max-step-deg", type=float, default=5.0)
    ap.add_argument("--max-step-grip", type=float, default=15.0)
    ap.add_argument("--max-first-dev", type=float, default=15.0, help="abort if chunk[0] is this far (deg) off")
    ap.add_argument("--max-start-dev", type=float, default=10.0, help="warn if the pose is this far off START")
    ap.add_argument("--no-configure", action="store_true", help="--goto-start: skip writing the PID registers")
    ap.add_argument("--log-dir", default=str(Path(__file__).resolve().parent / "pi05_runs"))
    a = ap.parse_args()

    calib = json.loads(CALIB.read_text())
    units = Units(calib)
    robot = Robot(units)
    task = [f"{a.arm}_arm_{j}" for j in ARM]
    other = [f"{'right' if a.arm == 'left' else 'left'}_arm_{j}" for j in ARM]
    head = ["head_motor_1", "head_motor_2"]
    torque = []
    run_dir = Path(a.log_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    log = dict(t=[], state=[], cmd=[], infer=[])
    try:
        if a.execute or a.goto_start:
            torque = task + other + head
            if a.goto_start and not a.no_configure:  # --execute never drops the torque (arms may be at START)
                input("PID setup turns the arm/head torque OFF briefly: support the arms (or let them rest), Enter...")
                robot.configure(torque)
            robot.hold(torque)
            print("torque ON (holding current pose):", ", ".join(torque))
        if a.goto_start:
            tgt = {m: START[m] for m in torque}
            tgt["head_motor_2"] = a.head_tilt
            input("Enter = move both arms + head to the training start pose (clear the workspace)...")
            goto(robot, tgt, a.start_speed)
            return

        v = robot.read()
        dev = {m: v[m] - START[m] for m in task + other}
        bad = {m: round(x, 1) for m, x in dev.items() if abs(x) > (30 if m.endswith("gripper") else a.max_start_dev)}
        print("pose vs START:", " ".join(f"{m.split('_arm_')[0][0]}.{m.split('_arm_')[1]}={x:+.1f}" for m, x in dev.items()))
        if bad:
            print(f"[warn] far from the training start pose: {bad} -> run with --goto-start first")
        print(f"head tilt {v['head_motor_2']:+.1f} deg (training 4.7..14.6)")

        from openpi_client import websocket_client_policy

        client = websocket_client_policy.WebsocketClientPolicy(host=a.host, port=a.port)
        print("server metadata:", client.get_server_metadata())
        cams = {n: Camera(n, p) for n, p in CAMERAS.items()}
        for c in cams.values():
            c.start()
        time.sleep(1.0)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "args.json").write_text(json.dumps(vars(a), indent=1))

        def infer(state):
            obs, ages = make_obs(cams, state, a.prompt)
            t = time.time()
            chunk = np.asarray(client.infer(obs)["actions"], dtype=np.float64)
            dt = time.time() - t
            log["infer"].append(dict(t=t, latency=dt, cam_age=ages))
            cv2.imwrite(str(run_dir / f"head_{len(log['infer']):04d}.jpg"), obs["observation/head"][..., ::-1])
            return chunk, dt

        # warm-up (first call compiles / allocates), dry
        v = robot.read()
        chunk, dt = infer(robot.state17(v))
        print(f"warm-up inference {dt * 1000:.0f} ms, chunk {chunk.shape}")
        first_dev = {m: chunk[0][STATE_KEYS.index(m)] - v[m] for m in task if not m.endswith("gripper")}
        print("chunk[0] - state (task arm):", {m.split("_arm_")[1]: round(x, 1) for m, x in first_dev.items()})
        if max(abs(x) for x in first_dev.values()) > a.max_first_dev:
            raise SystemExit(f"[abort] first action is > {a.max_first_dev} deg from the current pose: check the "
                             "calibration file / joint convention before running with --execute")

        last = {m: v[m] for m in task}
        n_steps = int(a.max_seconds * 30)

        def step_to(target_row):
            """Clamp one action row to max step / calibration range and send it (task arm only)."""
            cmd = {}
            for m in task:
                lim = a.max_step_grip if m.endswith("gripper") else a.max_step_deg
                x = float(target_row[STATE_KEYS.index(m)])
                cmd[m] = last[m] + float(np.clip(x - last[m], -lim, lim))
            if a.execute:
                robot.write(cmd)
            last.update(cmd)
            return cmd

        def record(cmd, vv):
            log["t"].append(time.time())
            log["state"].append([vv[m] for m in STATE_KEYS])
            log["cmd"].append([cmd[m] for m in task])

        mode = "EXECUTE" if a.execute else "DRY RUN (motors untouched)"
        print(f"{mode}: arm {a.arm}, prompt {a.prompt!r}, {'async' if a.async_ else f'sync {a.steps_per_chunk}/chunk'}, "
              f"{a.max_seconds:.0f} s; Ctrl-C to stop")
        t_next, k = time.time(), 0
        if not a.async_:
            while k < n_steps:
                v = robot.read()
                chunk, dt = infer(robot.state17(v))
                print(f"[{k / 30:5.1f}s] infer {dt * 1000:4.0f} ms | target {a.arm} "
                      + " ".join(f"{x:+6.1f}" for x in chunk[min(a.steps_per_chunk, len(chunk)) - 1][
                          [STATE_KEYS.index(m) for m in task]]), flush=True)
                t_next = time.time()
                for row in chunk[: a.steps_per_chunk]:
                    cmd = step_to(row)
                    k += 1
                    t_next += DT
                    time.sleep(max(0.0, t_next - time.time()))
                    record(cmd, robot.read() if k % 3 == 0 else v)
        else:
            shared = dict(chunk=chunk, k_obs=0, state=robot.state17(v), k=0, stop=False, err=None)
            lock = threading.Lock()

            def worker():
                try:
                    while not shared["stop"]:
                        with lock:
                            st, k_obs = shared["state"].copy(), shared["k"]
                        c, d = infer(st)
                        with lock:
                            shared["chunk"], shared["k_obs"] = c, k_obs
                        print(f"[{k_obs / 30:5.1f}s] infer {d * 1000:4.0f} ms (chunk ready at step "
                              f"{shared['k']}, skipping {shared['k'] - k_obs})", flush=True)
                except Exception as e:  # noqa: BLE001
                    shared["err"] = e

            th = threading.Thread(target=worker, daemon=True)
            th.start()
            t_next = time.time()
            while k < n_steps:
                if shared["err"]:
                    raise shared["err"]
                with lock:
                    c, i = shared["chunk"], k - shared["k_obs"]
                cmd = step_to(c[min(i, len(c) - 1)])  # past the chunk end: hold its last target
                k += 1
                t_next += DT
                time.sleep(max(0.0, t_next - time.time()))
                v = robot.read()
                with lock:
                    shared["state"], shared["k"] = robot.state17(v), k
                record(cmd, v)
            shared["stop"] = True
        print("done (time limit)")
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        if log["t"] or log["infer"]:
            run_dir.mkdir(parents=True, exist_ok=True)
            np.savez(run_dir / "log.npz", t=np.array(log["t"]), state=np.array(log["state"]),
                     cmd=np.array(log["cmd"]), state_keys=np.array(STATE_KEYS))
            (run_dir / "infer.json").write_text(json.dumps(log["infer"], indent=1))
            lat = [x["latency"] for x in log["infer"]]
            print(f"log -> {run_dir} | inference mean {np.mean(lat) * 1000:.0f} ms, max {np.max(lat) * 1000:.0f} ms")
        if torque:
            robot.hold(torque)  # stop where we are
            try:
                ans = input("support the arms, then Enter = release torque, 'k' + Enter = keep holding and exit: ")
            except (EOFError, KeyboardInterrupt):
                ans = "k"
            if ans.strip().lower() != "k":
                robot.release(torque)
            print("torque", "kept ON" if ans.strip().lower() == "k" else "released")
        robot.close()


if __name__ == "__main__":
    main()
