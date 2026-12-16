#!/usr/bin/env python3
"""Mechanical play check of one XLeRobot arm with its wrist camera and the ChArUco board.

The arm is held with torque on (Goal_Position = Present_Position first, so it does not move). The wrist
camera looks at the ChArUco board lying still on the desk; every frame taken while the encoders are
steady gives the camera pose relative to the board (PnP, ~0.05 deg / ~0.3 mm noise).

1. Push test (no kinematic model needed): whenever two steady moments have the same encoder readings
   (all 5 joints within +-1 tick), the camera pose must be the same. Any difference is play between the
   encoders and the links (loose horn / motor bracket / arm base). Push the links gently by hand and
   watch "PLAY (same readings)".
2. Single-joint sweep (keys 1-5 = shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll):
   the servo moves that joint 0 -> +A -> 0 -> -A -> 0 (A = --amp deg, slowly) while the others hold.
     scale: camera rotation between +A and -A vs the encoder change (a pure single-joint rotation
            turns the camera by exactly the joint angle, whatever the camera mount)
     return: camera pose difference between the two returns to 0 (approached from + and from -)
   Pass: |scale diff| < 0.5 deg and return difference < 0.3 deg.

  conda activate lerobot; cd ~/project/xle_sim_compare
  python play_check.py --arm left            # opens a window on the robot desktop (not over SSH)
3. Hand-eye capture (plan B, --session NAME): t toggles the arm torque (support the arm before
   releasing it), pose the arm by hand, t again to lock it, take the hand off, wait for STEADY, press c.
   c first SETTLES the arm (each joint servo-driven 3.5 deg away and back, hands off: hand posing leaves
   0.5-4 deg of play between encoders and links that the encoders cannot see; servo-driven motion puts
   it in a repeatable state, see the sweep test) and then records ~0.6 s of steady frames; it saves only if the encoders did not change, the camera pose
   spread is < 0.3 deg / 2 mm, >= 12 corners and PnP error < 1 px. The window shows the joint ranges
   covered so far (green when enough). Saved to handeye/<session>/<arm>_NN/{wrist.png,capture.json}.

   s = settle only (no capture): shows how much the camera moved during the settle (pre/post).
Keys: 1-5 sweep a joint | t torque on/off | c settle + capture (with --session) | s settle only |
      r reset push statistics |
      q / ESC quit (asks before releasing torque).
Before a sweep: camera ~20-35 cm above the board, board fully visible, nothing within ~5 cm of the arm.
Log (every steady sample + sweep results): play_logs/<arm>_<time>.jsonl
"""
import argparse
import collections
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_pose as cp  # noqa: E402

ROOT = Path(__file__).resolve().parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
DEG = 360 / 4096
STEADY_S = 0.4        # encoders unchanged (+-1 tick) for this long before a frame counts as steady
FRAME_AGE_S = 0.12    # use the frame taken this long ago (inside the steady window)
MIN_CORNERS = 10
SPEED_DEG_S = 12.0
SETTLE_TICKS = 40     # settle: each joint servo-driven 3.5 deg back and to the goal again (hands off)
SETTLE_DWELL_S = 0.35
DWELL_S = 1.5         # wait at each sweep stop before measuring
MEASURE_S = 0.8


def rot_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T @ Rb)[0])))


class Camera(threading.Thread):
    """Reads frames continuously; keeps the last ~0.5 s with their arrival times."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cp.W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cp.H)
        self.cap.set(cv2.CAP_PROP_FPS, cp.FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {path}")
        self.frames = collections.deque(maxlen=16)
        self.lock = threading.Lock()
        self.running = True

    def run(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frames.append((time.time(), f))

    def frame_at(self, t):
        with self.lock:
            if not self.frames:
                return None, None
            return min(self.frames, key=lambda tf: abs(tf[0] - t))

    def latest(self):
        with self.lock:
            return self.frames[-1] if self.frames else (None, None)


class Pose:
    def __init__(self, K, D):
        self.K, self.D = K, D
        board = cp.charuco_detector().getBoard()
        self.P = np.asarray(board.getChessboardCorners(), dtype=np.float64)

    def __call__(self, frame):
        r = cp._detect_charuco(frame)
        if r is None or len(r["ids"]) < MIN_CORNERS:
            return None, r
        obj = self.P[r["ids"]]
        img = np.asarray(r["corners_px"], dtype=np.float64)
        ok, rv, tv = cv2.solvePnP(obj, img, self.K, self.D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None, r
        rv, tv = cv2.solvePnPRefineLM(obj, img, self.K, self.D, rv, tv)
        pr, _ = cv2.projectPoints(obj, rv, tv, self.K, self.D)
        err = float(np.linalg.norm(pr.reshape(-1, 2) - img, axis=1).mean())
        R = cv2.Rodrigues(rv)[0]
        # camera pose in the board frame
        return dict(R=R.T, c=(-R.T @ tv).ravel(), n=len(r["ids"]), err=err, rvec=rv.ravel().tolist(), tvec=tv.ravel().tolist()), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["left", "right"], required=True)
    ap.add_argument("--amp", type=float, default=8.0, help="sweep amplitude, deg (max 15)")
    ap.add_argument("--intrinsics", default=str(ROOT / "intrinsics.json"))
    ap.add_argument("--session", default=None, help="hand-eye capture session name (enables the c key)")
    a = ap.parse_args()
    amp = min(abs(a.amp), 15.0)
    side = a.arm
    cam_name = f"{side}_wrist"
    intr = json.loads(Path(a.intrinsics).read_text())[cam_name]
    pose_of = Pose(np.array(intr["K"]), np.array(intr["D"]))
    cp.CHARUCO_UPSCALE = 1  # wrist view: markers are large, keep it fast

    calib = json.loads(cp.CALIB.read_text())
    bus = cp.make_bus(side, calib)
    bus.connect()
    motors = [f"{side}_arm_{j}" for j in JOINTS]
    grip = f"{side}_arm_gripper"
    cap_dir = ROOT / "handeye" / a.session if a.session else None
    captured = []  # enc arrays of this arm's captures in the session (coverage display)
    if cap_dir:
        cap_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted(cap_dir.glob(f"{side}_*/capture.json")):
            captured.append(np.array(json.loads(f.read_text())["enc_raw"], dtype=float))
        print(f"hand-eye session {cap_dir} ({len(captured)} {side} captures so far)")
    lim = {m: (calib[m]["range_min"] + 60, calib[m]["range_max"] - 60) for m in motors}
    cam = Camera(cp.CAMERAS[cam_name])
    cam.start()
    log_dir = ROOT / "play_logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{side}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    log = open(log_path, "a")

    def wlog(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    pos = bus.sync_read("Present_Position", motors, normalize=False)
    goal = {m: int(v) for m, v in pos.items()}
    bus.sync_write("Goal_Position", goal, normalize=False)
    bus.enable_torque(motors)
    home = dict(goal)
    print(f"torque ON for {', '.join(motors)} (locked at {[goal[m] for m in motors]}); log: {log_path}")
    wlog(dict(type="start", arm=side, locked=goal, amp_deg=amp, intrinsics=a.intrinsics))

    enc_hist = collections.deque()  # (t, np.array of 5 raw)
    samples = []                    # steady samples: enc, R, c
    play = dict(rot=0.0, trans=0.0, pairs=0, rot_pair=None)
    ref = None
    sweep = None                    # dict(j, stops, k, phase, t0, start_goal, target, meas)
    results = []
    last_steady_t = 0.0
    torque_on = True
    capture = None                  # dict(t0, got=[...]) while recording a capture
    cap_msg = ""
    grip_raw = float("nan")

    def start_sweep(j):
        m = motors[j]
        g0 = home[m]
        step = int(round(amp / DEG))
        stops = [g0, g0 + step, g0, g0 - step, g0]
        if not all(lim[m][0] <= s <= lim[m][1] for s in stops):
            print(f"  {m}: sweep would leave the calibrated range {lim[m]}, skipped (move the arm nearer the middle)")
            return None
        print(f"  sweeping {m}: {[round((s - g0) * DEG, 1) for s in stops]} deg")
        return dict(j=j, m=m, stops=stops, k=0, phase="move", t0=time.time(), start=goal[m], meas={})

    try:
        cv2.namedWindow("play_check", cv2.WINDOW_NORMAL)
        while True:
            now = time.time()
            enc_d = bus.sync_read("Present_Position", motors + [grip], normalize=False)
            grip_raw = float(enc_d[grip])
            enc = np.array([enc_d[m] for m in motors], dtype=float)
            enc_hist.append((now, enc))
            while enc_hist and enc_hist[0][0] < now - 2.0:
                enc_hist.popleft()

            # sweep state machine: ramp the goal, dwell, measure
            if sweep is not None:
                m, tgt = sweep["m"], sweep["stops"][sweep["k"]]
                if sweep["phase"] == "move":
                    dist = tgt - sweep["start"]
                    dur = max(abs(dist) * DEG / SPEED_DEG_S, 0.05)
                    f = min(1.0, (now - sweep["t0"]) / dur)
                    goal[m] = int(round(sweep["start"] + f * dist))
                    bus.sync_write("Goal_Position", {m: goal[m]}, normalize=False)
                    if f >= 1.0:
                        sweep.update(phase="dwell", t0=now)
                elif sweep["phase"] == "dwell" and now - sweep["t0"] > DWELL_S:
                    sweep.update(phase="measure", t0=now)
                    sweep["meas"][sweep["k"]] = []
                elif sweep["phase"] == "measure" and now - sweep["t0"] > MEASURE_S:
                    if not sweep["meas"][sweep["k"]]:
                        print("  no steady view of the board at this stop - sweep aborted")
                        goal[m] = home[m]
                        bus.sync_write("Goal_Position", {m: goal[m]}, normalize=False)
                        sweep = None
                    elif sweep["k"] + 1 < len(sweep["stops"]):
                        sweep.update(k=sweep["k"] + 1, phase="move", t0=now, start=goal[m])
                    else:
                        res = analyse_sweep(sweep, motors)
                        results.append(res)
                        wlog(dict(type="sweep", **res))
                        print_result(res)
                        sweep = None

            # steady frame -> pose
            win = [e for t, e in enc_hist if t >= now - STEADY_S]
            steady = (enc_hist[0][0] <= now - STEADY_S and len(win) >= 3
                      and np.all(np.max(win, axis=0) - np.min(win, axis=0) <= 1))
            t_f, frame = cam.frame_at(now - FRAME_AGE_S) if steady else cam.latest()
            if frame is None:
                continue
            est, det = pose_of(frame)
            if steady and est is not None and t_f > now - STEADY_S and now - last_steady_t > 0.15:
                last_steady_t = now
                s = dict(enc=enc, R=est["R"], c=est["c"])
                if ref is None:
                    ref = s
                # push test: same readings -> same pose
                for o in samples:
                    if np.max(np.abs(o["enc"] - enc)) <= 1:
                        dr, dt = rot_deg(o["R"], s["R"]), float(np.linalg.norm(o["c"] - s["c"]) * 1000)
                        play["pairs"] += 1
                        if dr > play["rot"]:
                            play.update(rot=dr, rot_pair=(o["enc"].astype(int).tolist(), round(o["t"], 2), round(now, 2)))
                        play["trans"] = max(play["trans"], dt)
                s["t"] = now
                samples.append(s)
                if len(samples) > 3000:
                    samples.pop(0)
                if sweep is not None and sweep["phase"] == "measure":
                    sweep["meas"][sweep["k"]].append(s)
                if capture is not None and capture["phase"] == "pre":
                    capture["pre"].append(s)
                if capture is not None and capture["phase"] == "collect":
                    capture["got"].append(dict(s=s, frame=frame.copy(), det=det, est=est, grip=grip_raw, t_frame=t_f))
                wlog(dict(type="steady", t=now, enc=enc.astype(int).tolist(), rvec=est["rvec"], tvec=est["tvec"],
                          n=est["n"], err_px=round(est["err"], 3), sweep=None if sweep is None else [sweep["m"], sweep["k"]]))

            # capture state machine: pre (pose before the settle) -> settle (servo) -> collect -> save
            if capture is not None:
                ph = capture["phase"]
                if ph == "pre" and ((len(capture["pre"]) >= 3 and now - capture["t0"] > 0.6) or now - capture["t0"] > 2.0):
                    capture.update(phase="settle", t0=now, k=0, start=goal[capture["steps"][0][0]], move=True)
                elif ph == "settle":
                    m_, tgt = capture["steps"][capture["k"]]
                    if capture["move"]:
                        dist = tgt - capture["start"]
                        f_ = min(1.0, (now - capture["t0"]) / max(abs(dist) * DEG / SPEED_DEG_S, 0.05))
                        goal[m_] = int(round(capture["start"] + f_ * dist))
                        bus.sync_write("Goal_Position", {m_: goal[m_]}, normalize=False)
                        if f_ >= 1.0:
                            capture.update(move=False, t0=now)
                    elif now - capture["t0"] > SETTLE_DWELL_S:
                        if capture["k"] + 1 < len(capture["steps"]):
                            capture["k"] += 1
                            m_ = capture["steps"][capture["k"]][0]
                            capture.update(move=True, t0=now, start=goal[m_])
                        else:
                            capture.update(phase="collect", t0=now, got=[])
                elif ph == "collect":
                    got = capture["got"]
                    if len(got) >= 4 and now - capture["t0"] > 0.6:
                        settle = settle_change(capture["pre"], got)
                        if capture["save"]:
                            cap_msg = save_capture(cap_dir, side, got, captured, goal, motors, a.intrinsics, wlog, settle)
                        else:
                            cap_msg = (f"settle moved the camera {settle['pre_rot_deg']:.2f} deg / {settle['pre_trans_mm']:.1f} mm"
                                       if settle else "settle done (no steady view before it)")
                            print("  " + cap_msg)
                            wlog(dict(type="settle", t=now, enc=got[-1]["s"]["enc"].tolist(), **(settle or {})))
                        capture = None
                    elif now - capture["t0"] > 3.5:
                        cap_msg = "capture FAILED: not steady / board not seen well (hands off? >= 12 corners?)"
                        print("  " + cap_msg)
                        capture = None

            # display
            vis = frame.copy()
            if det is not None:
                for (x, y) in det["corners_px"]:
                    cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)
            lines = [("TORQUE ON" if torque_on else "TORQUE OFF (arm free)") + f"  gripper raw {grip_raw:.0f}"]
            if cap_dir:
                lines.append(f"captures {len(captured)}  " + coverage_text(captured))
                if cap_msg:
                    lines.append(cap_msg[:90])
            lines += [f"{side} arm  corners {0 if det is None else len(det['ids'])}  {'STEADY' if steady else 'moving'}"
                     + (f"  pnp {est['err']:.2f}px" if est else "")]
            if ref is not None and est is not None:
                dj = (enc - ref["enc"]) * DEG
                lines.append("enc d(deg) " + " ".join(f"{j[:5]} {v:+5.2f}" for j, v in zip(JOINTS, dj)))
                lines.append(f"camera vs start: rot {rot_deg(ref['R'], est['R']):5.2f} deg  move {np.linalg.norm(est['c'] - ref['c']) * 1000:5.1f} mm")
            col = (0, 255, 0) if play["rot"] < 0.3 else (0, 165, 255) if play["rot"] < 1.0 else (0, 0, 255)
            lines.append(f"PLAY (same readings): rot {play['rot']:.2f} deg  trans {play['trans']:.1f} mm  ({play['pairs']} pairs)")
            if sweep is not None:
                lines.append(f"SWEEP {sweep['m']} stop {sweep['k'] + 1}/5 {sweep['phase']}")
            for r in results[-2:]:
                lines.append(f"{r['joint'][:13]}: scale {r['scale_diff_deg']:+.2f}  return {r['return_cam_deg']:.2f} deg  {'OK' if r['ok'] else 'FAIL'}")
            if capture is not None:
                lines.append(f"CAPTURE: {capture['phase']}" + (f" {capture['k'] + 1}/{len(capture['steps'])}" if capture["phase"] == "settle" else "")
                             + "  - hands off")
            lines.append("keys: 1-5 sweep | t torque | c settle+capture | s settle | r reset | q quit")
            for i, s_ in enumerate(lines):
                c_ = col if s_.startswith("PLAY") else (0, 255, 255)
                cv2.putText(vis, s_, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(vis, s_, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c_, 1)
            cv2.imshow("play_check", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("t") and sweep is None and capture is None:
                if torque_on:
                    bus.disable_torque(motors)
                    torque_on = False
                    print("  torque OFF - the arm is free")
                else:
                    pos = bus.sync_read("Present_Position", motors, normalize=False)
                    goal = {m: int(v) for m, v in pos.items()}
                    bus.sync_write("Goal_Position", goal, normalize=False)
                    bus.enable_torque(motors)
                    home = dict(goal)
                    torque_on = True
                    ref = None
                    print(f"  torque ON, locked at {[goal[m] for m in motors]}")
                wlog(dict(type="torque", on=torque_on, t=now, goal=goal))
            if key in (ord("c"), ord("s")):
                if key == ord("c") and not cap_dir:
                    cap_msg = "start with --session NAME to capture"
                elif not torque_on:
                    cap_msg = "lock the arm first (t), take the hand off, then c"
                elif sweep is not None or capture is not None:
                    pass
                else:
                    if goal != home:
                        goal = dict(home)
                        bus.sync_write("Goal_Position", goal, normalize=False)
                    steps = []
                    for m_ in motors:
                        off = -SETTLE_TICKS if home[m_] - SETTLE_TICKS >= lim[m_][0] else SETTLE_TICKS
                        steps += [(m_, home[m_] + off), (m_, home[m_])]
                    capture = dict(phase="pre", t0=now, pre=[], got=[], steps=steps, save=key == ord("c"))
                    cap_msg = "settling + capturing... hands off" if key == ord("c") else "settling... hands off"
            if key == ord("r"):
                samples.clear(); ref = None
                play.update(rot=0.0, trans=0.0, pairs=0, rot_pair=None)
                print("  push statistics reset")
            if sweep is None and capture is None and torque_on and ord("1") <= key <= ord("5"):
                if goal != home:
                    goal = dict(home)
                    bus.sync_write("Goal_Position", goal, normalize=False)
                sweep = start_sweep(key - ord("1"))
    except KeyboardInterrupt:
        pass
    finally:
        wlog(dict(type="end", play=dict(play, rot_pair=play["rot_pair"]), sweeps=results))
        print(f"\npush test: max camera difference at identical readings: rot {play['rot']:.2f} deg, "
              f"trans {play['trans']:.1f} mm over {play['pairs']} pairs")
        for r in results:
            print_result(r)
        cam.running = False
        cv2.destroyAllWindows()
        ans = ""
        if torque_on:
            try:
                ans = input("\nsupport the arm, then Enter = release torque, 'k' + Enter = keep torque on and exit: ")
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans.strip().lower() != "k":
                bus.disable_torque(motors)
        try:
            bus.disconnect(disable_torque=False)
        except TypeError:
            bus._close()
        log.close()
        print("torque", "kept ON" if torque_on and ans.strip().lower() == "k" else "off", "| log:", log_path)


COVER_DEG = dict(shoulder_pan=35, shoulder_lift=50, elbow_flex=60, wrist_flex=50, wrist_roll=70)
CAP_MAX_ROT_DEG, CAP_MAX_TRANS_MM, CAP_MIN_CORNERS, CAP_MAX_ERR_PX = 0.3, 2.0, 12, 1.0  # PnP noise ~0.5-1 mm in depth


def coverage_text(captured):
    if not captured:
        return "ranges: -"
    E = np.array(captured)
    rng = (E.max(0) - E.min(0)) * DEG
    short = dict(shoulder_pan="pan", shoulder_lift="lift", elbow_flex="elbow", wrist_flex="wflex", wrist_roll="roll")
    return " ".join(f"{short[j]} {r:.0f}/{COVER_DEG[j]}" for j, r in zip(JOINTS, rng))


def settle_change(pre, got):
    """Camera pose change from before to after the settle (None if no steady view before it)."""
    if len(pre) < 2:
        return None
    a = mean_pose(pre)
    b = mean_pose([g["s"] for g in got])
    return dict(pre_rot_deg=round(rot_deg(a["R"], b["R"]), 4), pre_trans_mm=round(float(np.linalg.norm(a["c"] - b["c"]) * 1000), 3),
                pre_enc=a["enc"].tolist())


def save_capture(cap_dir, side, got, captured, goal, motors, intr_path, wlog, settle=None):
    E = np.array([g["s"]["enc"] for g in got])
    R0 = got[0]["est"]["R"]
    rot = max(rot_deg(R0, g["est"]["R"]) for g in got)
    trans = max(float(np.linalg.norm(g["est"]["c"] - got[0]["est"]["c"]) * 1000) for g in got)
    n = min(g["est"]["n"] for g in got)
    err = max(g["est"]["err"] for g in got)
    problems = []
    if np.any(E.max(0) - E.min(0) > 1):
        problems.append("encoders changed")
    if rot > CAP_MAX_ROT_DEG or trans > CAP_MAX_TRANS_MM:
        problems.append(f"camera moved {rot:.2f} deg / {trans:.1f} mm")
    if n < CAP_MIN_CORNERS:
        problems.append(f"only {n} corners")
    if err > CAP_MAX_ERR_PX:
        problems.append(f"PnP error {err:.2f} px")
    if problems:
        msg = "capture REJECTED: " + ", ".join(problems) + " - redo"
        print("  " + msg)
        return msg
    k = 1 + max([int(p.name.split("_")[-1]) for p in cap_dir.glob(f"{side}_*")] or [0])
    d = cap_dir / f"{side}_{k:02d}"
    d.mkdir()
    last = got[-1]
    cv2.imwrite(str(d / "wrist.png"), last["frame"])
    enc = np.median(E, axis=0)
    rec = dict(
        arm=side, index=k, captured_at=datetime.now().isoformat(timespec="seconds"),
        joints=[f"{side}_arm_{j}" for j in JOINTS], enc_raw=enc.tolist(), enc_samples=E.astype(int).tolist(),
        gripper_raw=float(np.median([g["grip"] for g in got])), torque_on=True, goal=[goal[m] for m in motors],
        board=cp.CHARUCO, intrinsics_file=str(intr_path), image="wrist.png", image_is_frame=len(got) - 1,
        frames=[dict(t=g["t_frame"], ids=g["det"]["ids"], corners_px=g["det"]["corners_px"], rvec=g["est"]["rvec"],
                     tvec=g["est"]["tvec"], pnp_err_px=round(g["est"]["err"], 4)) for g in got],
        steadiness=dict(rot_deg=round(rot, 4), trans_mm=round(trans, 3), min_corners=n, max_pnp_err_px=round(err, 4)),
        settled=True, settle=settle)
    (d / "capture.json").write_text(json.dumps(rec, indent=1))
    captured.append(enc)
    wlog(dict(type="capture", dir=str(d), enc=enc.tolist(), rot_spread=rot, trans_spread=trans, n=n))
    msg = f"saved {d.name}: {n} corners, spread {rot:.2f} deg / {trans:.2f} mm" + (
        f"; settle moved {settle['pre_rot_deg']:.2f} deg / {settle['pre_trans_mm']:.1f} mm" if settle else "")
    print("  " + msg + " | " + coverage_text(captured))
    return msg


def mean_pose(ss):
    R0 = ss[0]["R"]
    rv = np.mean([cv2.Rodrigues(R0.T @ s["R"])[0].ravel() for s in ss], axis=0)
    return dict(R=R0 @ cv2.Rodrigues(rv)[0], c=np.mean([s["c"] for s in ss], axis=0), enc=np.mean([s["enc"] for s in ss], axis=0))


def analyse_sweep(sw, motors):
    j = sw["j"]
    p = {k: mean_pose(v) for k, v in sw["meas"].items()}
    enc_pm = (p[1]["enc"] - p[3]["enc"]) * DEG          # +A vs -A
    cam_pm = rot_deg(p[1]["R"], p[3]["R"])
    others = np.delete(np.abs(enc_pm), j)
    enc_ret = (p[2]["enc"] - p[4]["enc"]) * DEG         # 0 from + vs 0 from -
    cam_ret = rot_deg(p[2]["R"], p[4]["R"])
    trans_ret = float(np.linalg.norm(p[2]["c"] - p[4]["c"]) * 1000)
    scale_diff = cam_pm - abs(enc_pm[j])
    play = cam_ret - np.linalg.norm(enc_ret)  # camera difference not explained by the encoders
    ok = abs(scale_diff) < 0.5 and play < 0.3
    return dict(joint=sw["m"], enc_pm_deg=round(float(enc_pm[j]), 3), cam_pm_deg=round(cam_pm, 3),
                scale_diff_deg=round(float(scale_diff), 3), other_joints_moved_deg=round(float(others.max()), 3),
                enc_return_deg=[round(float(v), 3) for v in enc_ret], return_cam_deg=round(cam_ret, 3),
                return_trans_mm=round(trans_ret, 2), play_deg=round(float(play), 3), ok=bool(ok),
                n_samples={k: len(v) for k, v in sw["meas"].items()})


def print_result(r):
    print(f"  [{r['joint']}] encoder +A..-A {r['enc_pm_deg']:+.2f} deg, camera {r['cam_pm_deg']:.2f} deg "
          f"(diff {r['scale_diff_deg']:+.2f}; other joints moved <= {r['other_joints_moved_deg']:.2f}) | "
          f"return to 0 from +/-: camera {r['return_cam_deg']:.2f} deg / {r['return_trans_mm']:.1f} mm, "
          f"encoders {max(abs(v) for v in r['enc_return_deg']):.2f} deg -> {'OK' if r['ok'] else 'FAIL'}")


if __name__ == "__main__":
    main()
