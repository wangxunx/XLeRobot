"""Plan-B hand-eye calibration of both XLeRobot arms (joint zeros + wrist-camera mounts) from
play_check.py --session captures (torque on, hands off, ChArUco board fixed on the desk).

Model (robot = sim base frame, SO-101 kinematics of XLE_HW=xle040, all joint directions +1):
    corner pixel = project( inv(FK_arm(raw - zeros) . T_FJ_CAM . C_arm) . T_board . P_corner )
Unknowns: board pose (shared by both arms), per arm zeros of shoulder_pan / shoulder_lift / elbow_flex /
wrist_flex, per arm 6-DoF mount correction C. wrist_roll zero is fixed (3072) because it is exactly
degenerate with C's rotation about the roll axis; it is recovered afterwards from the finger-silhouette
mount (wristcam_mount.json). The shoulder_pan zeros are fixed by the two arms seeing the same board
from pan axes 27 cm apart; the tape-measured board yaw is only a cross-check.

Steps: per-arm closed-form AX=YB on a zero grid (initial values, no initial-guess sensitivity) ->
joint pixel bundle adjustment -> checks: pixel RMS, leave-one-out prediction, per-arm board
consistency, board vs tape, roll zero from the silhouette.

  XLE_HW=xle040 python solve_planb.py SESSION_DIR --intrinsics intrinsics.json --scene scene_planb1.json \
      [--mount wristcam_mount.json] [--out planb_result.json]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import handeye_fit as H  # noqa: E402  (Kin, se3, board_points, TICK, ARMJ)

SIDES = ("left", "right")
ZERO_A = np.array([2048.0, 2048, 2048, 2048, 3072])
FREE = [0, 1, 2, 3]  # zeros solved jointly (pan, lift, elbow, wflex); roll fixed
SQ = H.SQ
ACCEPT = dict(pixel_rms_px=1.5, loo_trans_mm=2.0, arm_board_height_mm=3.0, arm_board_tilt_deg=0.5)


def proj_so3(R):
    u, _, vt = np.linalg.svd(R)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def rot_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(Ra.T @ Rb).as_rotvec())))


def load(session, side, P, K, D):
    caps = []
    for f in sorted(Path(session).glob(f"{side}_*/capture.json")):
        c = json.loads(f.read_text())
        acc = {}
        for fr in c["frames"]:
            for i, xy in zip(fr["ids"], fr["corners_px"]):
                acc.setdefault(i, []).append(xy)
        ids = sorted(acc)
        img = np.array([np.mean(acc[i], axis=0) for i in ids])
        obj = P[ids]
        ok, rv, tv = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, D, rv, tv)
        Tcb = np.eye(4); Tcb[:3, :3] = cv2.Rodrigues(rv)[0]; Tcb[:3, 3] = tv.ravel()
        caps.append(dict(name=f.parent.name, raw=np.array(c["enc_raw"], float), ids=ids, img=img,
                         B=np.linalg.inv(Tcb), grip=c.get("gripper_raw")))
    return caps


def axyb(kin, side, caps, z, X0):
    """AX = YB for fixed zeros: alternating rotation averaging + linear translation, with one round of
    outlier rejection (a single-view PnP can flip on a small / oblique board view). Cost: per-view
    error (mm + deg) clipped at 10, RMS -> robust to a few bad views without rewarding dropping them."""
    A = [kin.fj(side, (c["raw"] - z) * H.TICK) for c in caps]
    B = [c["B"] for c in caps]
    w = np.ones(len(caps), bool)

    def solve(w):
        RX = X0[:3, :3]
        for _ in range(30):
            RY = proj_so3(sum(a[:3, :3] @ RX @ b[:3, :3].T for a, b, k in zip(A, B, w) if k))
            RX = proj_so3(sum(a[:3, :3].T @ RY @ b[:3, :3] for a, b, k in zip(A, B, w) if k))
        M = np.vstack([np.hstack([a[:3, :3], -np.eye(3)]) for a, k in zip(A, w) if k])
        y = np.concatenate([RY @ b[:3, 3] - a[:3, 3] for a, b, k in zip(A, B, w) if k])
        t, *_ = np.linalg.lstsq(M, y, rcond=None)
        e = np.array([np.linalg.norm(a[:3, :3] @ t[:3] + a[:3, 3] - RY @ b[:3, 3] - t[3:]) * 1000
                      + rot_deg(a[:3, :3] @ RX, RY @ b[:3, :3]) for a, b in zip(A, B)])
        return RX, RY, t, e

    RX, RY, t, e = solve(w)
    w = e <= max(3 * np.median(e), 5.0)
    if w.sum() >= 5 and not w.all():
        RX, RY, t, e = solve(w)
    X = np.eye(4); X[:3, :3] = RX; X[:3, 3] = t[:3]
    Y = np.eye(4); Y[:3, :3] = RY; Y[:3, 3] = t[3:]
    return float(np.sqrt(np.mean(np.minimum(e, 10.0) ** 2))), X, Y


def init_arm(kin, side, caps, X0, top=8):
    """Top-``top`` mutually distinct grid minima, each polished by coordinate descent."""
    grid = []
    for dl in range(-600, 601, 50):
        for de in range(-600, 601, 50):
            for dw in range(-600, 601, 50):
                z = ZERO_A + [0, dl, de, dw, 0]
                grid.append((axyb(kin, side, caps, z, X0)[0], z))
    grid.sort(key=lambda g: g[0])
    picked = []
    for c, z in grid:
        if all(np.max(np.abs(z - q)) > 120 for _, q in picked):
            picked.append((c, z))
        if len(picked) == top:
            break
    return [polish(kin, side, caps, X0, c, z) for c, z in picked]


def polish(kin, side, caps, X0, c, z):
    for step in (30, 12, 5, 2, 1):
        improved = True
        while improved:
            improved = False
            for k in (1, 2, 3):
                for s in (-step, step):
                    zz = z.copy(); zz[k] += s
                    cc = axyb(kin, side, caps, zz, X0)[0]
                    if cc < c:
                        c, z, improved = cc, zz, True
    _, X, Y = axyb(kin, side, caps, z, X0)
    return z, X, Y, c


class Problem:
    def __init__(self, kin, data, Kd, P, sides):
        self.kin, self.data, self.Kd, self.P, self.sides = kin, data, Kd, P, sides
        self.T_FJ_CAM = kin.T_FJ_CAM
        # one arm alone: pan zero is degenerate with the board yaw -> fixed; both arms: free
        self.free = FREE if len(sides) > 1 else FREE[1:]
        self.z0 = {}

    def unpack(self, x):
        Tb = H.se3(x[:6]); out = {}
        k = 6
        for s in self.sides:
            z = self.z0.get(s, ZERO_A).copy(); z[self.free] = x[k:k + len(self.free)]; k += len(self.free)
            out[s] = (z, x[k:k + 6]); k += 6
        return Tb, out

    def pack(self, Tb, arms):
        x = [np.r_[Rot.from_matrix(Tb[:3, :3]).as_rotvec(), Tb[:3, 3]]]
        for s in self.sides:
            z, m = arms[s]
            self.z0[s] = np.asarray(z, float).copy()
            x += [np.asarray(z)[self.free], m]
        return np.concatenate(x)

    def cam_T(self, side, raw, z, m):
        return self.kin.fj(side, (raw - z) * H.TICK) @ self.T_FJ_CAM @ H.se3(m)

    def errors(self, x, skip=None):
        Tb, arms = self.unpack(x)
        res = {}
        for s in self.sides:
            z, m = arms[s]
            K, D = self.Kd[s]
            for i, c in enumerate(self.data[s]):
                if skip == (s, i):
                    continue
                Tcb = np.linalg.inv(self.cam_T(s, c["raw"], z, m)) @ Tb
                Pc = (Tcb[:3, :3] @ self.P[c["ids"]].T).T + Tcb[:3, 3]
                if (Pc[:, 2] < 0.02).any():
                    res[(s, i)] = np.full((len(c["ids"]), 2), 80.0); continue
                pr, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, D)
                res[(s, i)] = pr.reshape(-1, 2) - c["img"]
        return res

    def solve(self, x0, skip=None):
        scale = np.r_[[0.05] * 3, [0.02] * 3]
        for _ in self.sides:
            scale = np.r_[scale, [30.0] * len(self.free), [0.05] * 3, [0.01] * 3]
        f = lambda x: np.concatenate([e.ravel() for e in self.errors(x, skip).values()])
        return least_squares(f, x0, x_scale=scale, loss="soft_l1", f_scale=1.5, max_nfev=3000)


def roll_from_silhouette(X_solved, X_sil, axis):
    """delta (rad) with X_sil ~= R_axis(delta) X_solved; residual rotation (deg)."""
    best = None
    for d in np.radians(np.arange(-60, 60.01, 0.05)):
        Ra = Rot.from_rotvec(axis * d).as_matrix()
        r = rot_deg(Ra @ X_solved[:3, :3], X_sil[:3, :3])
        if best is None or r < best[1]:
            best = (d, r)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--mount", default=None, help="wristcam_mount.json (finger silhouette) for the roll zero")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-loo", action="store_true")
    a = ap.parse_args()
    intr = json.loads(Path(a.intrinsics).read_text())
    scene = json.loads(Path(a.scene).read_text())
    kin = H.Kin(dict(scene, board_square_m=0.025))
    P = H.board_points()
    Kd = {s: (np.array(intr[f"{s}_wrist"]["K"]), np.array(intr[f"{s}_wrist"]["D"])) for s in SIDES}
    data = {s: load(a.session, s, P, *Kd[s]) for s in SIDES}
    sides = [s for s in SIDES if len(data[s]) >= 6]
    for s in SIDES:
        E = np.array([c["raw"] for c in data[s]]) if data[s] else np.zeros((1, 5))
        print(f"{s}: {len(data[s])} captures; joint ranges (deg):",
              {j: round(float(r), 1) for j, r in zip(H.ARMJ, (E.max(0) - E.min(0)) * 360 / 4096)})
    mount_sil = json.loads(Path(a.mount).read_text()) if a.mount else None

    # 1) per-arm initial values (closed form on a zero grid)
    # 2) per-arm bundle adjustment (own board, pan zero fixed: degenerate with the board yaw) from each
    #    candidate; keep the best
    solo = {}
    for s in sides:
        X0 = kin.T_FJ_CAM if not mount_sil else kin.T_FJ_CAM @ H.se3(np.r_[mount_sil[f"{s}_wrist"]["rotvec"], mount_sil[f"{s}_wrist"]["trans_m"]])
        pr = Problem(kin, data, Kd, P, [s])
        best = None
        for z, X, Y, c in init_arm(kin, s, data[s], X0):
            m = np.linalg.inv(kin.T_FJ_CAM) @ X
            r = pr.solve(pr.pack(Y, {s: (z, np.r_[Rot.from_matrix(m[:3, :3]).as_rotvec(), m[:3, 3]])}))
            e = np.concatenate([np.linalg.norm(v, axis=1) for v in pr.errors(r.x).values()])
            rms_s = float(np.sqrt(np.mean(e ** 2)))
            print(f"  {s} candidate zeros {np.round(z).astype(int).tolist()[1:4]} (AX=YB {c:.2f}) -> BA {rms_s:.2f} px")
            if best is None or rms_s < best[0]:
                best = (rms_s, r)
        Tb, arms = pr.unpack(best[1].x)
        solo[s] = dict(Tb=Tb, z=arms[s][0], m=arms[s][1], rms=best[0])
        print(f"  solo {s}: pixel RMS {best[0]:.2f} px, zeros {np.round(arms[s][0], 1).tolist()}")

    # 3) joint bundle adjustment (shared board). Initial pan zeros: the solo fits hold pan at 2048, so each
    #    solo board is the true board turned about that arm's pan axis by the arm's pan-zero error; find the
    #    two turns that make the solo boards coincide (zero shift = -turn / TICK).
    pr = Problem(kin, data, Kd, P, sides)
    z_init = {s: solo[s]["z"].copy() for s in sides}
    Tb0 = solo[sides[0]]["Tb"]
    if len(sides) == 2:
        turn = {}
        for s in sides:
            T0 = kin.fj(s, np.zeros(5)); T1 = kin.fj(s, np.array([0.1, 0, 0, 0, 0]))
            M = T1 @ np.linalg.inv(T0)
            ax = Rot.from_matrix(M[:3, :3]).as_rotvec(); ax /= np.linalg.norm(ax)
            pt = np.linalg.lstsq(np.eye(3) - M[:3, :3], M[:3, 3], rcond=None)[0]
            turn[s] = (ax, pt)

        def turned(s, a):
            ax, pt = turn[s]
            R_ = Rot.from_rotvec(ax * a).as_matrix()
            T = np.eye(4); T[:3, :3] = R_; T[:3, 3] = pt - R_ @ pt
            return T @ solo[s]["Tb"]

        def mismatch(v):
            TL, TR = turned("left", v[0]), turned("right", v[1])
            return ((TL[:3, :3] @ P.T).T + TL[:3, 3] - (TR[:3, :3] @ P.T).T - TR[:3, 3]).ravel()
        grid = [(float(np.sum(mismatch([a, b]) ** 2)), a, b) for a in np.radians(np.arange(-15, 15.01, 0.25))
                for b in np.radians(np.arange(-15, 15.01, 0.25))]
        _, a0, b0 = min(grid)
        sol = least_squares(mismatch, [a0, b0])
        for s, a_ in zip(("left", "right"), sol.x):
            z_init[s][0] = ZERO_A[0] - a_ / H.TICK
        Tb0 = turned("left", sol.x[0])
        print(f"\n  pan-zero initialisation from the two solo boards: left {z_init['left'][0]:.1f}, right "
              f"{z_init['right'][0]:.1f} ticks (board corner mismatch after alignment "
              f"{np.sqrt(np.mean(sol.fun.reshape(-1, 3) ** 2, axis=0).sum()) * 1000:.1f} mm rms)")
    x0 = pr.pack(Tb0, {s: (z_init[s], solo[s]["m"]) for s in sides})
    r = pr.solve(x0)
    Tb, arms = pr.unpack(r.x)
    errs = pr.errors(r.x)
    allp = np.concatenate([np.linalg.norm(v, axis=1) for v in errs.values()])
    rms = float(np.sqrt(np.mean(allp ** 2)))
    J = r.jac
    sig = rms / np.sqrt(2)
    cov = np.linalg.pinv(J.T @ J) * sig ** 2
    std = np.sqrt(np.diag(cov))

    report = dict(n_captures={s: len(data[s]) for s in SIDES}, pixel_rms_px=rms)
    print(f"\n== joint solution: pixel RMS {rms:.2f} px over {len(allp)} corners")
    k = 6
    for s in sides:
        z, m = arms[s]
        zs = std[k:k + len(FREE)]; k += len(FREE) + 6
        per = {data[s][i]["name"]: round(float(np.mean(np.linalg.norm(v, axis=1))), 2) for (ss, i), v in errs.items() if ss == s}
        print(f"  {s}: zeros {dict(zip(H.ARMJ, np.round(z, 1).tolist()))}")
        print(f"        1-sigma (ticks) {dict(zip([H.ARMJ[f] for f in FREE], np.round(zs, 1).tolist()))}; vs option A (deg) {np.round((z - ZERO_A) * 360 / 4096, 2).tolist()}")
        print(f"        mount corr: rot {np.round(np.degrees(m[:3]), 2).tolist()} deg, trans {np.round(m[3:] * 1000, 1).tolist()} mm")
        print(f"        per-capture mean px: {per}")
        report[s] = dict(zeros_raw=z.tolist(), zeros_sigma_ticks=zs.tolist(), mount_rotvec=m[:3].tolist(), mount_trans_m=m[3:].tolist(),
                         per_capture_px=per)

    # checks
    c_board = Tb[:3, :3] @ np.array([SQ * 3.5, SQ * 2.5, 0]) + Tb[:3, 3]
    if len(sides) == 2:
        # pan rotations are about vertical axes: board height and tilt must agree between the solo fits
        cb = {s: solo[s]["Tb"][:3, :3] @ np.array([SQ * 3.5, SQ * 2.5, 0]) + solo[s]["Tb"][:3, 3] for s in sides}
        dz = float(abs(cb["left"][2] - cb["right"][2]) * 1000)
        nrm = {s: solo[s]["Tb"][:3, 2] for s in sides}
        dtilt = float(np.degrees(np.arccos(np.clip(abs(nrm["left"] @ nrm["right"]), -1, 1))))
        print(f"\n  per-arm solo boards: height difference {dz:.1f} mm, normal difference {dtilt:.2f} deg "
              f"(pan-independent); joint RMS {rms:.2f} px vs solo {', '.join(f'{solo[s]['rms']:.2f}' for s in sides)} px")
        report.update(arm_board_height_mm=dz, arm_board_tilt_deg=dtilt, solo_rms_px={s: solo[s]["rms"] for s in sides})
    from xlerobot_kitchen.scene_builder import CART_FRONT_X
    tape = np.array([CART_FRONT_X + scene["board_near_edge_from_base_front_m"] + SQ * 2.5, scene["board_lateral_offset_m"],
                     scene["board_surface_height_m"]])
    # yaw of the long edge, pointing to the robot's left (+y): + = left end nearer the robot (d_left < d_right)
    long_axis = Tb[:3, 0] if abs(Tb[1, 0]) > abs(Tb[1, 1]) else Tb[:3, 1]
    long_axis = long_axis if long_axis[1] > 0 else -long_axis
    yaw = float(np.degrees(np.arctan2(-long_axis[0], long_axis[1])))
    print(f"  board centre (robot frame) {np.round(c_board, 4).tolist()} vs tape {np.round(tape, 4).tolist()} -> "
          f"diff {np.round((c_board - tape) * 1000, 1).tolist()} mm")
    print(f"  board long edge yaw {yaw:+.2f} deg (tape: {scene.get('board_yaw_from_tape_deg', float('nan')):+.2f} deg; "
          f"+ = left end nearer), tilt from horizontal {np.degrees(np.arccos(abs(Tb[2, 2]))):.2f} deg")
    report.update(board_centre_m=c_board.tolist(), board_vs_tape_mm=((c_board - tape) * 1000).tolist(), board_yaw_deg=yaw,
                  board_rotvec=Rot.from_matrix(Tb[:3, :3]).as_rotvec().tolist(), board_t=Tb[:3, 3].tolist())

    # leave-one-out: refit without capture i, predict its camera position
    if not a.no_loo:
        loo = {}
        for s in sides:
            errs_mm = []
            K = Kd[s][0]
            for i, c in enumerate(data[s]):
                rr = pr.solve(r.x, skip=(s, i))
                e = np.linalg.norm(pr.errors(rr.x)[(s, i)], axis=1).mean()   # held-out capture, predicted
                depth = np.linalg.norm(c["B"][:3, 3])
                errs_mm.append(float(e * depth / K[0, 0] * 1000))            # pixel error -> mm at the board
            loo[s] = errs_mm
            print(f"  leave-one-out {s}: held-out error (mm at the board) median {np.median(errs_mm):.2f} max {np.max(errs_mm):.2f}")
        report["loo_trans_mm"] = loo

    # roll zero from the finger-silhouette mount
    if mount_sil:
        from xlerobot_kitchen import robot as R
        axis = R.T_FIXEDJAW_GRIPPERLINK[:3, :3] @ np.array([0, 0, 1.0])
        for s in sides:
            X = kin.T_FJ_CAM @ H.se3(arms[s][1])
            Xs = kin.T_FJ_CAM @ H.se3(np.r_[mount_sil[f"{s}_wrist"]["rotvec"], mount_sil[f"{s}_wrist"]["trans_m"]])
            d, res_deg = roll_from_silhouette(X, Xs, axis)
            zr = ZERO_A[4] + d / H.TICK
            print(f"  {s} wrist_roll zero from silhouette: {zr:.0f} ticks ({np.degrees(d):+.1f} deg vs 3072); "
                  f"remaining mount rotation mismatch {res_deg:.1f} deg")
            report[s].update(wrist_roll_zero_from_silhouette=float(zr), silhouette_residual_deg=res_deg)

    ok = rms < ACCEPT["pixel_rms_px"]
    if "loo_trans_mm" in report:
        ok &= all(np.median(v) < ACCEPT["loo_trans_mm"] for v in report["loo_trans_mm"].values())
    if "arm_board_height_mm" in report:
        ok &= report["arm_board_height_mm"] < ACCEPT["arm_board_height_mm"] and report["arm_board_tilt_deg"] < ACCEPT["arm_board_tilt_deg"]
    report["accept"] = dict(ACCEPT, passed=bool(ok))
    print(f"\n  ACCEPTANCE {'PASSED' if ok else 'FAILED'} (pixel RMS < {ACCEPT['pixel_rms_px']} px, LOO median < "
          f"{ACCEPT['loo_trans_mm']} mm, solo boards: height < {ACCEPT['arm_board_height_mm']} mm, normal < {ACCEPT['arm_board_tilt_deg']} deg)")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
