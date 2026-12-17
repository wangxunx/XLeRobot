"""Plan-B hand-eye calibration over several capture sessions (one board pose per session, shared joint
zeros and wrist-camera mounts), plus cross-session validation.

Starts from a single-session solve_planb.py result (--init); per session the board pose is first solved
alone with those parameters, then everything is refined jointly (pixel bundle adjustment, soft-L1).
wrist_roll stays at 3072 in the fit (degenerate with the mount); its zero comes from the finger-silhouette
mount as in solve_planb.py.

Cross-session check (--validate TRAIN:TEST): fit on TRAIN, then on TEST refit only the board pose and
report the pixel error, for the new parameters and for option A (zeros 2048/3072 + silhouette mount).

  XLE_HW=xle040 python solve_planb_multi.py S1 S2 --init planb2_result.json --intrinsics intrinsics.json \
      --scene scene_planb1.json --mount wristcam_mount.json --out planb_multi_result.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import handeye_fit as H  # noqa: E402
import solve_planb as S  # noqa: E402

SIDES = ("left", "right")


class Multi:
    """x = [board_0 (6), ..., board_{n-1} (6), per arm: zeros pan/lift/elbow/wflex (4), mount (6)]."""

    def __init__(self, kin, data, Kd, P, n_sess, free=(0, 1, 2, 3), fixed=None, prior=None):
        self.kin, self.data, self.Kd, self.P, self.n = kin, data, Kd, P, n_sess
        self.free = list(free)
        self.fixed = fixed  # dict side -> (zeros, mount) when only boards are solved
        # prior: dict(mount={side: 6-vector}, sig_rad, sig_m, w_px) -> residual w_px * (mount - prior) / sigma
        self.prior = prior

    def unpack(self, x):
        boards = [H.se3(x[6 * k:6 * k + 6]) for k in range(self.n)]
        if self.fixed is not None:
            return boards, self.fixed
        arms, k = {}, 6 * self.n
        for s in SIDES:
            z = S.ZERO_A.copy(); z[self.free] = x[k:k + len(self.free)]; k += len(self.free)
            arms[s] = (z, x[k:k + 6]); k += 6
        return boards, arms

    def pack(self, boards, arms=None):
        x = [np.r_[Rot.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]] for T in boards]
        if self.fixed is None:
            for s in SIDES:
                z, m = arms[s]
                x += [np.asarray(z)[self.free], m]
        return np.concatenate(x)

    def errors(self, x, skip=None):
        boards, arms = self.unpack(x)
        out = {}
        for s in SIDES:
            z, m = arms[s]
            K, D = self.Kd[s]
            for i, c in enumerate(self.data[s]):
                if skip == (s, i):
                    continue
                Tc = self.kin.fj(s, (c["raw"] - z) * H.TICK) @ self.kin.T_FJ_CAM @ H.se3(m)
                Tcb = np.linalg.inv(Tc) @ boards[c["sess"]]
                Pc = (Tcb[:3, :3] @ self.P[c["ids"]].T).T + Tcb[:3, 3]
                if (Pc[:, 2] < 0.02).any():
                    out[(s, i)] = np.full((len(c["ids"]), 2), 80.0); continue
                pr, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), K, D)
                out[(s, i)] = pr.reshape(-1, 2) - c["img"]
        return out

    def solve(self, x0, skip=None, nfev=4000):
        sc = [0.05] * 3 + [0.02] * 3
        sc = sc * self.n
        if self.fixed is None:
            for _ in SIDES:
                sc += [30.0] * len(self.free) + [0.05] * 3 + [0.01] * 3
        def f(x):
            r = [e.ravel() for e in self.errors(x, skip).values()]
            if self.prior is not None and self.fixed is None:
                _, arms = self.unpack(x)
                pr = self.prior
                for s in SIDES:
                    d = arms[s][1] - pr["mount"][s]
                    r.append(pr["w_px"] * np.r_[d[:3] / pr["sig_rad"], d[3:] / pr["sig_m"]])
            return np.concatenate(r)
        return least_squares(f, x0, x_scale=np.array(sc), loss="soft_l1", f_scale=1.5, max_nfev=nfev)


def rms_of(errs):
    e = np.concatenate([np.linalg.norm(v, axis=1) for v in errs.values()])
    return float(np.sqrt(np.mean(e ** 2)))


def board_only(kin, data, Kd, P, n, arms, board_init):
    mb = Multi(kin, data, Kd, P, n, fixed=arms)
    r = mb.solve(mb.pack(board_init), nfev=1500)
    return mb, r


def load_sessions(sessions, P, Kd):
    data = {s: [] for s in SIDES}
    for k, sess in enumerate(sessions):
        for s in SIDES:
            for c in S.load(sess, s, P, *Kd[s]):
                c["sess"] = k
                c["name"] = f"{Path(sess).name}/{c['name']}"
                data[s].append(c)
    return data


def initial_boards(kin, data, Kd, P, n, arms, Tb_guess):
    """Board pose per session with the given arm parameters (solved one session at a time)."""
    boards = []
    for k in range(n):
        sub = {s: [c for c in data[s] if c["sess"] == k] for s in SIDES}
        for s in SIDES:
            for c in sub[s]:
                c["sess"] = 0
        _, r = board_only(kin, sub, Kd, P, 1, arms, [Tb_guess])
        boards.append(H.se3(r.x[:6]))
        for s in SIDES:
            for c in sub[s]:
                c["sess"] = k
    return boards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--init", required=True, help="solve_planb.py result json (initial zeros/mounts/board)")
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--mount", required=True, help="wristcam_mount.json (silhouette) - roll zero + option A mount")
    ap.add_argument("--out", default=None)
    ap.add_argument("--validate", default=None, help="TRAIN_IDX:TEST_IDX (session indices) cross-session check")
    ap.add_argument("--mount-prior", default=None, help="SIG_DEG,SIG_MM: free wrist_roll zero, silhouette mount as prior")
    ap.add_argument("--official-prior", default=None,
                    help="SIG_DEG,SIG_MM: wrist_roll fixed at 3072, official Hex-Nut mount (zero correction) as prior")
    a = ap.parse_args()
    intr = json.loads(Path(a.intrinsics).read_text())
    scene = json.loads(Path(a.scene).read_text())
    init = json.loads(Path(a.init).read_text())
    sil = json.loads(Path(a.mount).read_text())
    kin = H.Kin(dict(scene, board_square_m=0.025))
    P = H.board_points()
    Kd = {s: (np.array(intr[f"{s}_wrist"]["K"]), np.array(intr[f"{s}_wrist"]["D"])) for s in SIDES}
    n = len(a.sessions)
    data = load_sessions(a.sessions, P, Kd)
    arms0 = {s: (np.array(init[s]["zeros_raw"]), np.r_[init[s]["mount_rotvec"], init[s]["mount_trans_m"]]) for s in SIDES}
    b_init = init["boards"][0] if "boards" in init else dict(rotvec=init["board_rotvec"], t=init["board_t"])
    Tb_guess = H.se3(np.r_[b_init["rotvec"], b_init["t"]])
    optA = {s: (S.ZERO_A.copy(), np.r_[sil[f"{s}_wrist"]["rotvec"], sil[f"{s}_wrist"]["trans_m"]]) for s in SIDES}

    prior, free = None, (0, 1, 2, 3)
    if a.official_prior:
        sd, sm = (float(v) for v in a.official_prior.split(","))
        prior = dict(mount={s: np.zeros(6) for s in SIDES}, sig_rad=np.radians(sd), sig_m=sm / 1000, w_px=3.0)
    if a.mount_prior:
        sd, sm = (float(v) for v in a.mount_prior.split(","))
        prior = dict(mount={s: optA[s][1] for s in SIDES}, sig_rad=np.radians(sd), sig_m=sm / 1000, w_px=3.0)
        free = (0, 1, 2, 3, 4)
        # start from the silhouette mount and the roll zero it implies
        for s in SIDES:
            z = arms0[s][0].copy(); z[4] = init[s].get("wrist_roll_zero_from_silhouette", init[s]["zeros_raw"][4] if len(init[s]["zeros_raw"]) > 4 else 3072)
            arms0[s] = (z, optA[s][1].copy())

    def fit(sub_idx):
        sub = {s: [dict(c, sess=sub_idx.index(c["sess"])) for c in data[s] if c["sess"] in sub_idx] for s in SIDES}
        boards = initial_boards(kin, sub, Kd, P, len(sub_idx), arms0, Tb_guess)
        m = Multi(kin, sub, Kd, P, len(sub_idx), free=free, prior=prior)
        r = m.solve(m.pack(boards, arms0))
        return m, r, sub

    report = {}
    m, r, sub = fit(list(range(n)))
    boards, arms = m.unpack(r.x)
    errs = m.errors(r.x)
    rms = rms_of(errs)
    J = r.jac
    cov = np.linalg.pinv(J.T @ J) * (rms ** 2 / 2)
    std = np.sqrt(np.diag(cov))
    print(f"== {n} sessions, {sum(len(v) for v in data.values())} captures: pixel RMS {rms:.2f} px")
    k = 6 * n
    from xlerobot_kitchen import robot as R
    axis = R.T_FIXEDJAW_GRIPPERLINK[:3, :3] @ np.array([0, 0, 1.0])
    for s in SIDES:
        z, mt = arms[s]
        zs = std[k:k + len(free)]; k += len(free) + 6
        Xs = kin.T_FJ_CAM @ H.se3(np.r_[sil[f"{s}_wrist"]["rotvec"], sil[f"{s}_wrist"]["trans_m"]])
        if prior is None or a.official_prior:
            d, res_deg = S.roll_from_silhouette(kin.T_FJ_CAM @ H.se3(mt), Xs, axis)
            zr = 3072 + d / H.TICK if prior is None else 3072.0
        else:  # roll solved directly; report how far the mount moved from the silhouette prior
            zr = float(z[4])
            res_deg = S.rot_deg((kin.T_FJ_CAM @ H.se3(mt))[:3, :3], Xs[:3, :3])
            print(f"  {s}: mount vs silhouette: {res_deg:.1f} deg, {np.linalg.norm(mt[3:] - optA[s][1][3:]) * 1000:.1f} mm")
        per_sess = {}
        for kk in range(n):
            e = [np.linalg.norm(v, axis=1) for (ss, i), v in errs.items() if ss == s and sub[s][i]["sess"] == kk]
            per_sess[Path(a.sessions[kk]).name] = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
        print(f"  {s}: zeros {np.round(z[:4], 1).tolist()} (+-{np.round(zs, 1).tolist()} ticks), vs option A deg "
              f"{np.round((z[:4] - S.ZERO_A[:4]) * 360 / 4096, 2).tolist()}; wrist_roll {zr:.0f} ({(zr - 3072) * 360 / 4096:+.1f} deg, "
              f"silhouette mismatch {res_deg:.1f} deg)")
        print(f"        mount rot {np.round(np.degrees(mt[:3]), 2).tolist()} deg trans {np.round(mt[3:] * 1000, 1).tolist()} mm; RMS per session {per_sess}")
        report[s] = dict(zeros_raw=[*z[:4].tolist(), float(zr)], zeros_sigma_ticks=zs.tolist(), mount_rotvec=mt[:3].tolist(),
                         mount_trans_m=mt[3:].tolist(), wrist_roll_from_silhouette=float(zr), silhouette_residual_deg=res_deg,
                         rms_per_session_px=per_sess)
    report.update(sessions=[str(p) for p in a.sessions], pixel_rms_px=rms,
                  boards=[dict(rotvec=Rot.from_matrix(T[:3, :3]).as_rotvec().tolist(), t=T[:3, 3].tolist()) for T in boards])
    for kk, T in enumerate(boards):
        c = T[:3, :3] @ np.array([S.SQ * 3.5, S.SQ * 2.5, 0]) + T[:3, 3]
        print(f"  board {Path(a.sessions[kk]).name}: centre {np.round(c, 4).tolist()}, normal tilt {np.degrees(np.arccos(abs(T[2, 2]))):.2f} deg")

    # option A on the same data (boards refit) for reference
    mbA, rA = board_only(kin, data, Kd, P, n, optA, boards)
    print(f"  option A (zeros 2048/3072, silhouette mount), boards refit: pixel RMS {rms_of(mbA.errors(rA.x)):.2f} px")
    report["optionA_rms_px"] = rms_of(mbA.errors(rA.x))

    if a.validate:
        tr, te = (int(v) for v in a.validate.split(":"))
        mt_, rt_, _ = fit([tr])
        _, arms_tr = mt_.unpack(rt_.x)
        test = {s: [dict(c, sess=0) for c in data[s] if c["sess"] == te] for s in SIDES}
        for label, arms_ in (("new (trained on %s)" % Path(a.sessions[tr]).name, arms_tr), ("option A", optA)):
            b0 = initial_boards(kin, test, Kd, P, 1, arms_, Tb_guess)
            mb, rb = board_only(kin, test, Kd, P, 1, arms_, b0)
            e = mb.errors(rb.x)
            per = {s: float(np.sqrt(np.mean(np.concatenate([np.linalg.norm(v, axis=1) for (ss, _), v in e.items() if ss == s]) ** 2))) for s in SIDES}
            print(f"  cross-session test on {Path(a.sessions[te]).name} ({label}, board refit only): RMS {rms_of(e):.2f} px  {per}")
            report.setdefault("cross_session", {})[label] = dict(rms_px=rms_of(e), per_arm=per)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
