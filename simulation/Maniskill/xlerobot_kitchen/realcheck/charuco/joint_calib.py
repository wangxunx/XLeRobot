"""Joint calibration of the real XLeRobot against the sim model (XLE_HW=xle040, SO-101 arms).

Bundle adjustment over all ChArUco views of the arm_* / head_* captures (board fixed on the desk):
pixel residuals of the detected corners vs. their projection through
  board pose (world) -> sim forward kinematics (pinocchio) of the camera's parent link -> camera mount
  (nominal + small correction) -> calibrated intrinsics (detect_and_intrinsics.py).
Unknowns: per arm 5 joint zeros (raw ticks; sim q = dir * (raw - zero) * 2pi/4096) and a small base
shift, per wrist camera a mount correction, the head pan/tilt zeros, a head-camera mount correction,
the board pose. Weak priors: base shift 1 cm, camera corrections 1.5 cm / 3 deg, head-camera 3 cm / 5 deg.

  XLE_HW=xle040 python joint_calib.py CALIB_OUT_DIR POSES_DIR
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scipy.optimize import least_squares  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

TICK = 2 * np.pi / 4096
SQUARES, SQ = (7, 5), 0.035
ARMJ = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIM = {"right": ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"],
       "left": ["Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2"]}


def board_points():
    nx, ny = SQUARES[0] - 1, SQUARES[1] - 1  # 6 x 4 inner corners, id = row * 6 + col (OpenCV order)
    return np.array([[(i % nx + 1) * SQ, (i // nx + 1) * SQ, 0.0] for i in range(nx * ny)])


def se3(v):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[3:6]
    return T


def main(out, poses_dir):
    import cv2
    import gymnasium as gym  # noqa: F401
    import xlerobot_kitchen  # noqa: F401
    from xlerobot_kitchen import robot as R
    from xlerobot_kitchen.kitchen_env import QPOS_NAMES
    sys.path.insert(0, str(HERE.parent))
    import compare_real as cr

    out = Path(out)
    dets = json.load(open(out / "detections.json"))
    intr = json.load(open(out / "intrinsics.json"))
    scene = json.load(open(Path(poses_dir).parent / "scene_charuco.json"))
    caps = {p: json.load(open(Path(poses_dir) / p / "joints.json")) for p in dets if p.startswith(("arm_", "head_"))}
    sc = dict(scene, black_parity=0, board_square_m=0.025)
    env = cr.build_env(sc, {k: (32, 24) for k in ("fetch_head", "fetch_left_arm_camera", "fetch_right_arm_camera")},
                       {k: 1.0 for k in ("fetch_head", "fetch_left_arm_camera", "fetch_right_arm_camera")}, "cpu")
    env.reset(seed=0)
    art = env.unwrapped.agent.robot._objs[0]
    pm = art.create_pinocchio_model()
    links = [l.entity.name for l in art.get_links()]
    li = {n: links.index(n) for n in ("head_camera_link", "Fixed_Jaw", "Fixed_Jaw_2")}
    qi = {n: QPOS_NAMES.index(n) for n in QPOS_NAMES}
    T_FJ_CAM = R.T_FIXEDJAW_GRIPPERLINK @ R.T_GRIPPERLINK_MOUNT @ R.T_MOUNT_CAMERA
    T_FJ_CAM[:3, 3] += R.WRIST_LENS_FRONT * T_FJ_CAM[:3, 2]
    SAP2CV = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])  # columns: cv axes in sapien camera frame
    Kd = {c: (np.array(v["K"]), np.array(v["D"])) for c, v in intr.items()}
    P = board_points()

    def link_T(q, name):
        pm.compute_forward_kinematics(q)
        p = pm.get_link_pose(li[name])
        T = np.eye(4)
        T[:3, :3] = Rot.from_quat([p.q[1], p.q[2], p.q[3], p.q[0]]).as_matrix()
        T[:3, 3] = p.p
        return T

    views = [(p, c) for p, d in dets.items() if p in caps for c, v in d.items() if v]
    global SIG_BASE, SIG_CAM_DEG, SIG_CAM_M, SIG_HCAM_DEG, SIG_HCAM_M, SIG_BOARD, BOARD_TAPE
    SIG_BASE = float(os.environ.get("SIG_BASE", 0.03)); SIG_CAM_DEG = float(os.environ.get("SIG_CAM_DEG", 15))
    SIG_CAM_M = float(os.environ.get("SIG_CAM_M", 0.03)); SIG_HCAM_DEG = float(os.environ.get("SIG_HCAM_DEG", 10))
    SIG_HCAM_M = float(os.environ.get("SIG_HCAM_M", 0.10)); SIG_BOARD = float(os.environ.get("SIG_BOARD", 0.03))
    global MOUNT0
    MOUNT0 = {"r": np.zeros(6), "l": np.zeros(6)}
    if os.environ.get("MOUNT_INIT"):  # wristcam_mount_fit.py result: prior mean + initial value
        m = json.load(open(os.environ["MOUNT_INIT"]))
        MOUNT0 = {"r": np.r_[m["right_wrist"]["rotvec"], m["right_wrist"]["trans_m"]], "l": np.r_[m["left_wrist"]["rotvec"], m["left_wrist"]["trans_m"]]}
    BOARD_TAPE = np.array([0.196 + scene["board_near_edge_from_base_front_m"] + SQ * 2.5, scene["board_lateral_offset_m"], scene["board_surface_height_m"]])
    print(f"{len(views)} views ({sum(1 for v in views if v[1] == 'head')} head)")
    dirs = json.loads(os.environ.get("DIRS", json.dumps(dict(right=[-1, 1, 1, 1, 1], left=[-1, 1, 1, 1, 1], head=[-1, 1]))))
    # parameter layout
    names = ([f"right_{j}" for j in ARMJ] + [f"left_{j}" for j in ARMJ] + ["head_pan", "head_tilt"]
             + [f"rbase_{a}" for a in "xyz"] + [f"lbase_{a}" for a in "xyz"]
             + [f"rcam_{a}" for a in ("rx", "ry", "rz", "x", "y", "z")] + [f"lcam_{a}" for a in ("rx", "ry", "rz", "x", "y", "z")]
             + [f"hcam_{a}" for a in ("rx", "ry", "rz", "x", "y", "z")] + [f"board_{a}" for a in ("rx", "ry", "rz", "x", "y", "z")])
    ix = {n: i for i, n in enumerate(names)}

    def qpos_of(x, cap):
        raw = {k: v["raw"] for k, v in cap["joints"].items()}
        q = np.zeros(len(QPOS_NAMES))
        for side in ("right", "left"):
            for k, (j, s) in enumerate(zip(ARMJ, SIM[side])):
                q[qi[s]] = dirs[side][k] * (raw[f"{side}_arm_{j}"] - x[ix[f"{side}_{j}"]]) * TICK
        q[qi["head_pan_joint"]] = dirs["head"][0] * (raw["head_motor_1"] - x[ix["head_pan"]]) * TICK
        q[qi["head_tilt_joint"]] = dirs["head"][1] * (raw["head_motor_2"] - x[ix["head_tilt"]]) * TICK
        return q

    def cam_T(x, q, cam):
        if cam == "head":
            return link_T(q, "head_camera_link") @ SAP2CV @ se3(x[ix["hcam_rx"]:ix["hcam_rx"] + 6])
        side, fj, pre = ("right", "Fixed_Jaw", "r") if cam == "right_wrist" else ("left", "Fixed_Jaw_2", "l")
        T = link_T(q, fj)
        T[:3, 3] += x[ix[f"{pre}base_x"]:ix[f"{pre}base_x"] + 3]
        return T @ T_FJ_CAM @ se3(x[ix[f"{pre}cam_rx"]:ix[f"{pre}cam_rx"] + 6])

    def resid(x):
        Tb = se3(x[ix["board_rx"]:ix["board_rx"] + 6])
        r = []
        for p, cam in views:
            d = dets[p][cam]
            q = qpos_of(x, caps[p])
            Tc = cam_T(x, q, cam)
            Pw = (Tb[:3, :3] @ P[d["ids"]].T).T + Tb[:3, 3]
            Tcw = np.linalg.inv(Tc)
            Pc = (Tcw[:3, :3] @ Pw.T).T + Tcw[:3, 3]
            if (Pc[:, 2] < 0.02).any():
                r.append(np.full(2 * len(d["ids"]), 50.0)); continue
            K, D = Kd[cam]
            pr, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, D)
            r.append((pr.reshape(-1, 2) - np.array(d["corners"])).ravel())
        prior = []
        for pre in ("r", "l"):
            prior += list(x[ix[f"{pre}base_x"]:ix[f"{pre}base_x"] + 3] / SIG_BASE)
            mi = MOUNT0[pre]
            prior += list((x[ix[f"{pre}cam_rx"]:ix[f"{pre}cam_rx"] + 3] - mi[:3]) / np.radians(SIG_CAM_DEG)) + list((x[ix[f"{pre}cam_x"]:ix[f"{pre}cam_x"] + 3] - mi[3:]) / SIG_CAM_M)
        prior += list(x[ix["hcam_rx"]:ix["hcam_rx"] + 3] / np.radians(SIG_HCAM_DEG)) + list(x[ix["hcam_x"]:ix["hcam_x"] + 3] / SIG_HCAM_M)
        bc = Tb[:3, :3] @ np.array([SQ * 3.5, SQ * 2.5, 0]) + Tb[:3, 3]
        prior += list((bc - BOARD_TAPE) / SIG_BOARD)
        return np.concatenate(r + [np.array(prior)])

    # initial values
    x0 = np.zeros(len(names))
    init_arm = json.loads(os.environ.get("INIT_ZEROS", json.dumps(dict(right=[2048, 2048, 2048, 2048, 3072], left=[2048, 2048, 2048, 2048, 3072]))))
    for side in ("right", "left"):
        for k, j in enumerate(ARMJ):
            x0[ix[f"{side}_{j}"]] = init_arm[side][k]
    tilt0 = np.radians(scene["head_camera"]["pose_estimate"]["pitch_down_deg"])
    x0[ix["head_pan"]] = 2033.0
    x0[ix["head_tilt"]] = 2222.0 - dirs["head"][1] * tilt0 / TICK
    # board initial: from a head view via PnP with the nominal head camera
    p0 = next(p for p, c in views if c == "head" and p.startswith("arm_") and len(dets[p]["head"]["ids"]) >= 20)
    K, D = Kd["head"]
    ok, rv, tv = cv2.solvePnP(P[dets[p0]["head"]["ids"]], np.array(dets[p0]["head"]["corners"]), K, D)
    Tcb = np.eye(4); Tcb[:3, :3] = cv2.Rodrigues(rv)[0]; Tcb[:3, 3] = tv.ravel()
    Tb0 = cam_T(x0, qpos_of(x0, caps[p0]), "head") @ Tcb
    Tb0[:3, 3] = BOARD_TAPE - Tb0[:3, :3] @ np.array([SQ * 3.5, SQ * 2.5, 0])  # tape position, head-view orientation
    x0[ix["board_rx"]:ix["board_rx"] + 3] = Rot.from_matrix(Tb0[:3, :3]).as_rotvec()
    x0[ix["board_x"]:ix["board_x"] + 3] = Tb0[:3, 3]
    for pre in ("r", "l"):
        x0[ix[f"{pre}cam_rx"]:ix[f"{pre}cam_rx"] + 6] = MOUNT0[pre]
    print("board initial (world): corner0 at", np.round(Tb0[:3, 3], 3))
    # better arm-zero initialisation: per wrist view, PnP -> camera pose in the world (board from the
    # head anchor) -> least-squares IK of the 5 arm joints -> zero = raw - dir * q / TICK; median per joint
    def init_arm_zeros():
        Tb = se3(x0[ix["board_rx"]:ix["board_rx"] + 6])
        for side, cam, fj in (("right", "right_wrist", "Fixed_Jaw"), ("left", "left_wrist", "Fixed_Jaw_2")):
            K, D = Kd[cam]
            zs = {j: [] for j in ARMJ}
            for p, c in views:
                if c != cam:
                    continue
                d = dets[p][cam]
                ok, rv, tv = cv2.solvePnP(P[d["ids"]], np.array(d["corners"]), K, D)
                Tcb = np.eye(4); Tcb[:3, :3] = cv2.Rodrigues(rv)[0]; Tcb[:3, 3] = tv.ravel()
                Tw_cam = Tb @ np.linalg.inv(Tcb)
                Tw_fj = Tw_cam @ np.linalg.inv(T_FJ_CAM)
                q_base = qpos_of(x0, caps[p])
                sims = [qi[s_] for s_ in SIM[side]]

                def r_ik(a):
                    q = q_base.copy(); q[sims] = a
                    T = link_T(q, fj)
                    return np.r_[T[:3, 3] - Tw_fj[:3, 3], 0.3 * Rot.from_matrix(T[:3, :3].T @ Tw_fj[:3, :3]).as_rotvec()]
                best_ik = None
                for k in range(12):
                    a0 = rng.uniform(-1.6, 1.6, 5)
                    sol = least_squares(r_ik, a0)
                    if best_ik is None or sol.cost < best_ik.cost:
                        best_ik = sol
                err = np.linalg.norm(best_ik.fun[:3]) * 1000
                raw = caps[p]["joints"]
                for k, j in enumerate(ARMJ):
                    zs[j].append(raw[f"{side}_arm_{j}"]["raw"] - dirs[side][k] * best_ik.x[k] / TICK)
                print(f"   IK init {p:8s} {side:5s}: pos err {err:5.1f} mm  zeros {[round(v[-1]) for v in zs.values()]}")
            for k, j in enumerate(ARMJ):
                v = np.array(zs[j]); v = (v - 2048 + 2048 * 2) % 4096 - 2048 + 2048  # keep near the servo centre
                x0[ix[f"{side}_{j}"]] = float(np.median(v))
            print(f"   {side} zero init:", {j: round(x0[ix[f'{side}_{j}']]) for j in ARMJ})

    rng = np.random.default_rng(0)
    if os.environ.get("IK_INIT"):
        init_arm_zeros()
    if os.environ.get("DEBUG_INIT"):
        r0 = resid(x0); k0 = 0
        for p, cam in views:
            n = 2 * len(dets[p][cam]["ids"]); e = np.sqrt((r0[k0:k0 + n].reshape(-1, 2) ** 2).sum(1)); k0 += n
            print(f"   init {p:8s} {cam:12s} mean err {e.mean():7.1f}px")
        return
    scale = np.ones(len(names))
    scale[:12] = 100.0
    import re as _re
    frozen = np.array([any(_re.fullmatch(pat, n) for pat in os.environ.get("FREEZE", "").split(",") if pat) for n in names])
    free = ~frozen
    _resid_full = resid
    xfix = x0.copy()

    def resid(xf):
        xx = xfix.copy(); xx[free] = xf
        return _resid_full(xx)
    best = None
    for k in range(int(os.environ.get("NSTART", "8"))):
        xs = x0.copy()
        if k:
            xs[:10] += rng.normal(0, 150, 10)
        xfix[:] = xs
        r = least_squares(resid, xs[free], x_scale=scale[free], loss="soft_l1", f_scale=2.0, max_nfev=600)
        xr = xs.copy(); xr[free] = r.x; r.x = xr
        n_obs = sum(2 * len(dets[p][c]["ids"]) for p, c in views)
        rms = float(np.sqrt(np.mean(r.fun[:n_obs] ** 2)))
        print(f"  start {k}: pixel rms {rms:.2f}")
        if best is None or rms < best[1]:
            best = (r, rms)
    r, rms = best
    x = r.x
    xfix[:] = x
    res = _resid_full(x)
    print(f"\nbest pixel RMS {rms:.2f} px over {len(views)} views")
    k0 = 0
    for p, cam in views:
        n = 2 * len(dets[p][cam]["ids"])
        e = np.sqrt((res[k0:k0 + n].reshape(-1, 2) ** 2).sum(1))
        k0 += n
        if e.mean() > 3:
            print(f"    poorly fit view {p}/{cam}: mean {e.mean():.1f}px")
    result = {n: float(v) for n, v in zip(names, x)}
    result.update(dirs={k: v for k, v in dirs.items()}, pixel_rms=rms, n_views=len(views))
    json.dump(result, open(out / "joint_calib.json", "w"), indent=1)
    print("joint zeros (raw ticks):")
    for side in ("right", "left"):
        print(f"  {side:5s}", {j: round(result[f'{side}_{j}']) for j in ARMJ})
    print(f"  head   pan {result['head_pan']:.0f} tilt {result['head_tilt']:.0f}")
    for pre, nm in (("r", "right"), ("l", "left")):
        print(f"  {nm} base shift (mm)", np.round(x[ix[f'{pre}base_x']:ix[f'{pre}base_x'] + 3] * 1000, 1),
              f"| {nm} wrist cam corr: rot (deg)", np.round(np.degrees(x[ix[f'{pre}cam_rx']:ix[f'{pre}cam_rx'] + 3]), 1),
              "trans (mm)", np.round(x[ix[f'{pre}cam_x']:ix[f'{pre}cam_x'] + 3] * 1000, 1))
    print("  head cam corr: rot (deg)", np.round(np.degrees(x[ix["hcam_rx"]:ix["hcam_rx"] + 3]), 1), "trans (mm)", np.round(x[ix["hcam_x"]:ix["hcam_x"] + 3] * 1000, 1))
    Tb = se3(x[ix["board_rx"]:ix["board_rx"] + 6]); c = Tb[:3, :3] @ np.array([SQ * 3.5, SQ * 2.5, 0]) + Tb[:3, 3]
    print("  board centre (world):", np.round(c, 3), "| tape: x", round(0.196 + scene["board_near_edge_from_base_front_m"] + 0.0875, 3), "y 0 z", scene["board_surface_height_m"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
