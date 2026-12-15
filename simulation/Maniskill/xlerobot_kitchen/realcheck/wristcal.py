# Research script used for the 2026-12-15 real-vs-sim calibration (paths are hard-coded; see README in this dir).
import json, numpy as np, cv2
P = "/home/xunwang2/project/XLeRobot/xle_sim_compare/poses"
poses = ["pose1_reach_open", "pose2_reach_closed", "pose3_rest_head_pan45"]
SIZES = ((9, 6), (8, 6), (9, 5), (8, 5), (7, 6), (7, 5), (9, 4), (8, 4), (6, 5), (7, 4), (6, 4))
det = {}
for p in poses:
    for c in ("head", "left_wrist", "right_wrist"):
        g = cv2.cvtColor(cv2.imread(f"{P}/{p}/{c}.png"), cv2.COLOR_BGR2GRAY)
        for (a, b) in SIZES:
            ok, corners = cv2.findChessboardCornersSB(g, (a, b), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
            if ok:
                det[(p, c)] = ((a, b), corners.reshape(-1, 2)); break
out = {}
for cam in ("left_wrist", "right_wrist"):
    objs, imgs = [], []
    for p in poses:
        if (p, cam) not in det: continue
        (a, b), cr = det[(p, cam)]
        o = np.zeros((a * b, 3), np.float32); o[:, :2] = np.mgrid[0:a, 0:b].T.reshape(-1, 2) * 0.025
        objs.append(o); imgs.append(cr.astype(np.float32))
    for flags_name, extra in (("k1", cv2.CALIB_FIX_K2), ("k1k2", 0)):
        flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 | extra
        K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
        rms, K, D, rv, tv = cv2.calibrateCamera(objs, imgs, (640, 480), K0, np.zeros(5), flags=flags)
        print(f"{cam} ({len(objs)} views, {flags_name}): rms {rms:.2f}px f={K[0,0]:.1f} vfov {np.degrees(2*np.arctan(240/K[1,1])):.1f} hfov {np.degrees(2*np.arctan(320/K[0,0])):.1f} D={np.round(D.ravel()[:2],3)}")
    out[cam] = dict(K=K.tolist(), D=D.ravel().tolist(), rms=rms)
json.dump(out, open("/tmp/cmp/wrist_intrinsics.json", "w"), indent=1)
json.dump({f"{k[0]}/{k[1]}": dict(size=v[0], corners=v[1].tolist()) for k, v in det.items()}, open("/tmp/cmp/detections.json", "w"))
