"""Per-arm hand-eye fit from the wrist-camera ChArUco views only (no head camera, no base shift).

Model per arm (board static on the desk, robot static):
    T_world_board · P_board  --(inverse)-->  T_world_cam_i = FK_i(raw_i; zeros) · T_FJ_CAM · C(mount)
pixel residuals of every detected corner. Unknowns (choose with --free):
  zeros of shoulder_pan / shoulder_lift / elbow_flex / wrist_flex / wrist_roll (raw ticks, direction +1),
  the 6-DoF mount correction C (OpenCV camera frame, initialised from wristcam_mount.json),
  the 6-DoF board pose (or fixed from the tape measurement with --board-tape).
Exact degeneracies (never free both): wrist_roll zero <-> mount rotation about the roll axis;
shoulder_pan zero <-> board yaw about the pan axis when the board pose is free.

  XLE_HW=xle040 python handeye_fit.py CALIB_OUT POSES_DIR [--arm left|right] [--free lift,elbow,wflex]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))
from scipy.optimize import least_squares  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

TICK = 2 * np.pi / 4096
SQ = 0.035
ARMJ = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SHORT = dict(zip(["pan", "lift", "elbow", "wflex", "roll"], ARMJ))
SIM = {"right": ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"],
       "left": ["Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2"]}
ZERO_A = [2048, 2048, 2048, 2048, 3072]
SPREAD = 120.0


def board_points():
    nx, ny = 6, 4
    return np.array([[(i % nx + 1) * SQ, (i // nx + 1) * SQ, 0.0] for i in range(nx * ny)])


def se3(v):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[3:6]
    return T


class Kin:
    def __init__(self, scene):
        import gymnasium as gym  # noqa: F401
        import xlerobot_kitchen  # noqa: F401
        from xlerobot_kitchen import robot as R
        from xlerobot_kitchen.kitchen_env import QPOS_NAMES
        import compare_real as cr
        sc = dict(scene, black_parity=0, board_square_m=0.025)
        cams = ("fetch_head", "fetch_left_arm_camera", "fetch_right_arm_camera")
        env = cr.build_env(sc, {k: (32, 24) for k in cams}, {k: 1.0 for k in cams}, "cpu")
        env.reset(seed=0)
        art = env.unwrapped.agent.robot._objs[0]
        self.pm = art.create_pinocchio_model()
        links = [l.entity.name for l in art.get_links()]
        self.li = {n: links.index(n) for n in ("Fixed_Jaw", "Fixed_Jaw_2")}
        self.qn = QPOS_NAMES
        self.q0 = np.zeros(len(QPOS_NAMES))
        T = R.T_FIXEDJAW_GRIPPERLINK @ R.T_GRIPPERLINK_MOUNT @ R.T_MOUNT_CAMERA
        T[:3, 3] += R.WRIST_LENS_FRONT * T[:3, 2]
        self.T_FJ_CAM = T

    def fj(self, side, q5):
        q = self.q0.copy()
        for s, v in zip(SIM[side], q5):
            q[self.qn.index(s)] = v
        self.pm.compute_forward_kinematics(q)
        p = self.pm.get_link_pose(self.li["Fixed_Jaw" if side == "right" else "Fixed_Jaw_2"])
        T = np.eye(4)
        T[:3, :3] = Rot.from_quat([p.q[1], p.q[2], p.q[3], p.q[0]]).as_matrix()
        T[:3, 3] = p.p
        return T


def tape_board(scene, R_board):
    """Board pose with the tape-measured centre and the given orientation."""
    c = np.array([0.196 + scene["board_near_edge_from_base_front_m"] + SQ * 2.5, scene["board_lateral_offset_m"],
                  scene["board_surface_height_m"]])
    T = np.eye(4)
    T[:3, :3] = R_board
    T[:3, 3] = c - R_board @ np.array([SQ * 3.5, SQ * 2.5, 0])
    return T


def snap_axes(Rm):
    """Nearest rotation whose columns are +-world axes (board lying flat, long side left-right)."""
    S = np.zeros((3, 3))
    used = set()
    for j in np.argsort(-np.abs(Rm).max(0)):
        i = max((i for i in range(3) if i not in used), key=lambda i: abs(Rm[i, j]))
        S[i, j] = np.sign(Rm[i, j]); used.add(i)
    return S


def fit(kin, side, views, Kd, free, mount0, board0, fix_board, z0, w_prior=0.0, dirs=(1, 1, 1, 1, 1), starts=10):
    cam = f"{side}_wrist"
    K, D = Kd[cam]
    P = board_points()
    zi = [ARMJ.index(SHORT[f]) for f in free]

    def unpack(x):
        z = np.array(z0, float); z[zi] = x[:len(zi)]
        m = x[len(zi):len(zi) + 6]
        b = board0 if fix_board else x[len(zi) + 6:len(zi) + 12]
        return z, m, b

    def per_view(x):
        import cv2
        z, m, b = unpack(x)
        Tb = se3(b)
        out = []
        for raw, d in views:
            q5 = np.array(dirs) * (np.array(raw) - z) * TICK
            Tc = kin.fj(side, q5) @ kin.T_FJ_CAM @ se3(m)
            Tcb = np.linalg.inv(Tc) @ Tb
            Pc = (Tcb[:3, :3] @ P[d["ids"]].T).T + Tcb[:3, 3]
            if (Pc[:, 2] < 0.02).any():
                out.append(np.full((len(d["ids"]), 2), 80.0)); continue
            pr, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, D)
            out.append(pr.reshape(-1, 2) - np.array(d["corners"]))
        return out

    def resid(x):
        r = np.concatenate([e.ravel() for e in per_view(x)])
        if w_prior:
            r = np.r_[r, w_prior * (x[len(zi):len(zi) + 6] - mount0)]
        return r

    x0 = np.r_[np.array(z0, float)[zi], mount0, [] if fix_board else board0]
    best = None
    rng = np.random.default_rng(0)
    for k in range(starts):
        xs = x0.copy()
        if k:
            xs[:len(zi)] += rng.uniform(-SPREAD, SPREAD, len(zi))
            xs[len(zi):len(zi) + 3] += rng.normal(0, 0.15, 3)
        s = least_squares(resid, xs, x_scale=np.r_[[100.0] * len(zi), [0.1] * 3, [0.02] * 3, ([] if fix_board else [0.1] * 3 + [0.05] * 3)],
                          loss="soft_l1", f_scale=3.0, max_nfev=2000)
        if best is None or s.cost < best.cost:
            best = s
    e = per_view(best.x)
    allerr = np.concatenate([np.linalg.norm(v, axis=1) for v in e])
    # 1-sigma from the Gauss-Newton covariance (pixel noise from the residual RMS)
    J = best.jac[:len(allerr) * 2]
    sig = np.sqrt(np.mean(allerr ** 2) / 2)
    try:
        cov = np.linalg.pinv(J.T @ J) * sig ** 2
        std = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        std = np.full(len(best.x), np.nan)
    z, m, b = unpack(best.x)
    return dict(z=z, m=m, b=b, rms=float(np.sqrt(np.mean(allerr ** 2))), per_view=[float(np.mean(np.linalg.norm(v, axis=1))) for v in e],
                zstd=std[:len(zi)], free=free, sv=np.linalg.svd(J / sig, compute_uv=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib_out"); ap.add_argument("poses")
    ap.add_argument("--arm", default="left,right")
    ap.add_argument("--free", default="lift,elbow,wflex", help="zeros to fit (pan, lift, elbow, wflex, roll)")
    ap.add_argument("--board-tape", action="store_true", help="fix the board at the tape-measured pose")
    ap.add_argument("--board-from", default=None, help="json with a fitted board pose (rotvec+t) to fix")
    ap.add_argument("--min-corners", type=int, default=6)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--dirs", default="1,1,1,1,1")
    ap.add_argument("--dir-search", action="store_true", help="try all 32 joint-direction combinations")
    ap.add_argument("--starts", type=int, default=10)
    ap.add_argument("--spread", type=float, default=120.0, help="uniform +- ticks for random starts")
    a = ap.parse_args()
    global SPREAD
    SPREAD = a.spread
    out, poses = Path(a.calib_out), Path(a.poses)
    dets = json.load(open(out / "detections.json"))
    intr = json.load(open(out / "intrinsics.json"))
    mount = json.load(open(out / "wristcam_mount.json"))
    scene = json.load(open(poses.parent / "scene_charuco.json"))
    Kd = {c: (np.array(v["K"]), np.array(v["D"])) for c, v in intr.items()}
    kin = Kin(scene)
    import cv2
    P = board_points()
    excl = set(a.exclude.split(",")) - {""}
    res = {}
    for side in a.arm.split(","):
        cam = f"{side}_wrist"
        names, views = [], []
        seen = set()
        for p in sorted(dets):
            d = dets[p].get(cam)
            if p in excl or not p.startswith(("arm_", "head_")) or not d or len(d["ids"]) < a.min_corners:
                continue
            raw = [json.load(open(poses / p / "joints.json"))["joints"][f"{side}_arm_{j}"]["raw"] for j in ARMJ]
            if tuple(raw) in seen:  # head_* captures repeat the same arm pose
                continue
            seen.add(tuple(raw)); names.append(p); views.append((raw, d))
        mount0 = np.r_[mount[cam]["rotvec"], mount[cam]["trans_m"]]
        # board initial: PnP of the first good view through the option-A kinematics
        i0 = int(np.argmax([len(d["ids"]) for _, d in views]))
        raw, d = views[i0]
        ok, rv, tv = cv2.solvePnP(P[d["ids"]], np.array(d["corners"]), *Kd[cam])
        Tcb = np.eye(4); Tcb[:3, :3] = cv2.Rodrigues(rv)[0]; Tcb[:3, 3] = tv.ravel()
        Tb = kin.fj(side, (np.array(raw) - ZERO_A) * TICK) @ kin.T_FJ_CAM @ se3(mount0) @ Tcb
        fix = False
        if a.board_tape:
            Tb = tape_board(scene, snap_axes(Tb[:3, :3])); fix = True
        if a.board_from:
            bj = json.load(open(a.board_from)); Tb = se3(np.r_[bj["rotvec"], bj["t"]]); fix = True
        b0 = np.r_[Rot.from_matrix(Tb[:3, :3]).as_rotvec(), Tb[:3, 3]]
        free = a.free.split(",") if a.free else []
        if a.dir_search:
            import itertools
            rows = []
            for dd in itertools.product((1, -1), repeat=5):
                Tb_d = kin.fj(side, np.array(dd) * (np.array(raw) - ZERO_A) * TICK) @ kin.T_FJ_CAM @ se3(mount0) @ Tcb
                bd = np.r_[Rot.from_matrix(Tb_d[:3, :3]).as_rotvec(), Tb_d[:3, 3]]
                rr = fit(kin, side, views, Kd, free, mount0, bd, False, ZERO_A, dirs=dd, starts=a.starts)
                rows.append((rr["rms"], dd)); print(f"   {side} dirs {dd}: RMS {rr['rms']:.2f}", flush=True)
            print(f"== {side} best dirs:", sorted(rows)[:4])
            continue
        r = fit(kin, side, views, Kd, free, mount0, b0, fix, ZERO_A, dirs=[int(v) for v in a.dirs.split(",")], starts=a.starts)
        Tbf = se3(r["b"]); c = Tbf[:3, :3] @ np.array([SQ * 3.5, SQ * 2.5, 0]) + Tbf[:3, 3]
        print(f"\n== {side}: {len(views)} views, pixel RMS {r['rms']:.2f} px")
        print("   per view mean err:", {n: round(e, 1) for n, e in zip(names, r["per_view"])})
        print("   zeros:", {j: round(v, 1) for j, v in zip(ARMJ, r["z"])}, " 1-sigma (ticks):",
              {f: round(s, 1) for f, s in zip(r["free"], r["zstd"])})
        print("   mount corr: rot deg", np.round(np.degrees(r["m"][:3]), 1), "trans mm", np.round(r["m"][3:] * 1000, 1),
              "| silhouette fit: rot deg", np.round(np.degrees(mount0[:3]), 1), "trans mm", np.round(mount0[3:] * 1000, 1))
        print("   board centre (world) m:", np.round(c, 4), " board normal:", np.round(Tbf[:3, 2], 3),
              " tape centre:", np.round([0.196 + scene["board_near_edge_from_base_front_m"] + SQ * 2.5, scene["board_lateral_offset_m"], scene["board_surface_height_m"]], 4))
        print("   normalised singular values (smallest 4):", np.round(np.sort(r["sv"])[:4], 2))
        res[side] = dict(zeros=r["z"].tolist(), mount=r["m"].tolist(), board=dict(rotvec=r["b"][:3].tolist(), t=r["b"][3:].tolist()), rms=r["rms"])
    json.dump(res, open("/tmp/handeye_fit_last.json", "w"), indent=1)


if __name__ == "__main__":
    main()
