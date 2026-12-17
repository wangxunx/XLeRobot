"""End-to-end check of a calibration generation through the real sim pipeline (XLE_HW=xle040, XLE_CALIB=""|planb).

For every plan-B capture: real raw reading -> LeRobot use_degrees value -> the selected joint map -> sim qpos ->
URDF + wrist-camera mount from the selected calibration file -> sim camera intrinsics/extrinsics (read from the
ManiSkill sensor) -> project the ChArUco corners (board pose refit per session, identical treatment for every
calibration) -> pixel error against the corners detected in the real image. Also writes real | sim | 50/50 blends
of a few wrist views (the sim scene's board is moved out of view).

  XLE_HW=xle040 [XLE_CALIB=planb] python verify_planb.py --sessions S1 S2 --intrinsics intrinsics.json \
      --limits poses_charuco/arm_01/joints.json --out OUT_DIR
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIM = {"left": ["Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2", "Jaw_2"],
       "right": ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]}
UID = {"left": "fetch_left_arm_camera", "right": "fetch_right_arm_camera"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--limits", required=True, help="a capture joints.json with the LeRobot calibration ranges")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blend", default="planb2/left_05,planb2/left_12,planb2/right_05,planb2/right_10")
    a = ap.parse_args()
    import compare_real as cr
    import handeye_fit as H
    import solve_planb as S
    from xlerobot_kitchen import robot as R
    from xlerobot_kitchen.kitchen_env import QPOS_NAMES
    from xlerobot_kitchen.to_lerobot import JointMap, pick_render_devices

    calib = os.environ.get("XLE_CALIB", "") or "optionA"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    intr = json.loads(Path(a.intrinsics).read_text())
    lim = json.loads(Path(a.limits).read_text())["joints"]
    jm = JointMap()
    spec = {k["sim"]: k for k in jm.keys}
    scene = json.loads(Path(a.sessions[0]).parent.parent.joinpath("scene_planb1.json").read_text())
    scene = dict(scene, black_parity=0, board_square_m=0.035, board_near_edge_from_base_front_m=6.0)  # board out of view
    env = cr.build_env(scene, {"fetch_head": (64, 48), UID["left"]: (640, 480), UID["right"]: (640, 480)}, {}, pick_render_devices(1)[0])
    env.reset(seed=0)
    u = env.unwrapped
    robot = u.agent.robot
    P = H.board_points()
    print(f"calibration {calib}: joint map {Path(jm.path).name}, file {R.CALIBRATION_FILE}, "
          f"wrist near {[u.scene.sensors[UID[s]].camera._render_cameras[0].near for s in ('left', 'right')]}")

    def sim_q(side, raw, grip_raw):
        q = robot.get_qpos()[0].cpu().numpy().copy()
        for j, n, r in zip(ARM, SIM[side][:5], raw):
            lo, hi = lim[f"{side}_arm_{j}"]["calib_range"]
            v = (r - (lo + hi) / 2) * 360 / 4095                      # LeRobot use_degrees=True
            q[QPOS_NAMES.index(n)] = np.radians(v / spec[n]["sign"] + spec[n]["offset_deg"])
        lo, hi = lim[f"{side}_arm_gripper"]["calib_range"]
        q[QPOS_NAMES.index(SIM[side][5])] = jm.gripper_rad(spec[SIM[side][5]], (grip_raw - lo) / (hi - lo) * 100)
        return q

    report = {}
    blends = {}
    for k_s, sess in enumerate(a.sessions):
        for side in ("left", "right"):
            K, D = np.array(intr[f"{side}_wrist"]["K"]), np.array(intr[f"{side}_wrist"]["D"])
            obs = []
            for c in S.load(sess, side, P, K, D):
                cap = json.loads((Path(sess) / c["name"] / "capture.json").read_text())
                robot.set_qpos(sim_q(side, c["raw"], cap["gripper_raw"])[None])
                u.scene.update_render()
                sensor = u.scene.sensors[UID[side]]
                prm = sensor.get_params()
                E = np.eye(4); E[:3] = prm["extrinsic_cv"][0].cpu().numpy()      # world -> camera (OpenCV)
                obs.append((c, E))
                key = f"{Path(sess).name}/{c['name']}"
                if key in a.blend.split(","):
                    sensor.capture()
                    sim = sensor.get_obs(rgb=True)["rgb"][0].cpu().numpy()[..., ::-1]
                    real = cv2.undistort(cv2.imread(str(Path(sess) / c["name"] / "wrist.png")), K, D)
                    blends[key] = (real, np.ascontiguousarray(sim))

            def resid(b):
                Tb = H.se3(b); r = []
                for c, E in obs:
                    T = E @ Tb
                    Pc = (T[:3, :3] @ P[c["ids"]].T).T + T[:3, 3]
                    pr, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, D)
                    r.append((pr.reshape(-1, 2) - c["img"]).ravel())
                return np.concatenate(r)
            # board initial value: PnP of the first capture through its sim camera pose
            c0, E0 = obs[0]
            ok, rv, tv = cv2.solvePnP(P[c0["ids"]], c0["img"], K, D)
            Tcb = np.eye(4); Tcb[:3, :3] = cv2.Rodrigues(rv)[0]; Tcb[:3, 3] = tv.ravel()
            Tb0 = np.linalg.inv(E0) @ Tcb
            r = least_squares(resid, np.r_[Rot.from_matrix(Tb0[:3, :3]).as_rotvec(), Tb0[:3, 3]], loss="soft_l1", f_scale=2.0)
            e = np.linalg.norm(resid(r.x).reshape(-1, 2), axis=1)
            report[f"{Path(sess).name}/{side}"] = float(np.sqrt(np.mean(e ** 2)))
            print(f"  {Path(sess).name} {side:5s}: {len(obs)} captures, pixel RMS {report[f'{Path(sess).name}/{side}']:.1f} px "
                  f"(board refit; same treatment for every calibration)")
    json.dump(dict(calibration=calib, rms_px=report), open(out / f"verify_{calib}.json", "w"), indent=1)
    rows = []
    for key, (real, sim) in blends.items():
        bl = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
        row = np.hstack([real, sim, bl])
        cv2.putText(row, f"{key}  REAL | SIM ({calib}) | 50/50", (8, 24), 0, 0.7, (0, 255, 255), 2)
        rows.append(row)
    if rows:
        cv2.imwrite(str(out / f"blend_{calib}.jpg"), cv2.resize(np.vstack(rows), (1440, 360 * len(rows))), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", out)


if __name__ == "__main__":
    main()
