"""ChArUco detection (same tuned detector as capture_pose.py) + per-camera intrinsics.

  cadvenv/bin/python detect_and_intrinsics.py POSES_DIR OUT_DIR
Writes OUT_DIR/detections.json {pose: {cam: {ids, corners}}} and OUT_DIR/intrinsics.json.
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SQUARES, SQ, MK = (7, 5), 0.035, 0.026
W, H = 640, 480
CAMS = ("head", "left_wrist", "right_wrist")


def detector():
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(SQUARES, SQ, MK, d)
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
    return board, cv2.aruco.CharucoDetector(board, cp, dp)


def detect(det, img, k=2):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    cc, ci, _, _ = det.detectBoard(g)
    if ci is None or len(ci) < 6:
        return None
    return dict(ids=ci.ravel().astype(int).tolist(), corners=((cc.reshape(-1, 2) + 0.5) / k - 0.5).tolist())


def main(poses, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    board, det = detector()
    obj_all = board.getChessboardCorners()
    dets = {}
    for pdir in sorted(glob.glob(f"{poses}/*/")):
        name = Path(pdir).name
        dets[name] = {}
        for cam in CAMS:
            f = Path(pdir) / f"{cam}.png"
            if f.exists():
                dets[name][cam] = detect(det, cv2.imread(str(f)))
    json.dump(dets, open(out / "detections.json", "w"))
    intr = {}
    short = {"head": "head", "left_wrist": "left", "right_wrist": "right"}
    for cam in CAMS:
        views = [(n, d[cam]) for n, d in dets.items() if d.get(cam) and (n.startswith(f"intr_{short[cam]}_") or n.startswith("arm_") or n.startswith("head_"))]
        objs = [obj_all[np.array(v["ids"])].astype(np.float32) for _, v in views]
        imgs = [np.array(v["corners"], np.float32) for _, v in views]
        K0 = np.array([[335.0, 0, W / 2], [0, 335.0, H / 2], [0, 0, 1]])
        flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_K3
        rms, K, D, rv, tv = cv2.calibrateCamera(objs, imgs, (W, H), K0, np.zeros(5), flags=flags)
        per = []
        for o, i, r, t in zip(objs, imgs, rv, tv):
            pr, _ = cv2.projectPoints(o, r, t, K, D)
            per.append(float(np.sqrt(((pr.reshape(-1, 2) - i) ** 2).sum(1).mean())))
        intr[cam] = dict(K=K.tolist(), D=D.ravel().tolist(), rms_px=float(rms), n_views=len(views), worst_view_px=max(per),
                         hfov_deg=float(np.degrees(2 * np.arctan(W / 2 / K[0, 0]))), vfov_deg=float(np.degrees(2 * np.arctan(H / 2 / K[1, 1]))))
        print(f"{cam:12s} {len(views):2d} views  rms {rms:.3f}px (worst view {max(per):.2f})  f={K[0,0]:.1f}  c=({K[0,2]:.1f},{K[1,2]:.1f})  "
              f"hfov {intr[cam]['hfov_deg']:.1f} vfov {intr[cam]['vfov_deg']:.1f}  k1,k2,p1,p2={np.round(D.ravel()[:4], 4).tolist()}")
    json.dump(intr, open(out / "intrinsics.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
