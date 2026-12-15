# Research script used for the 2026-12-15 real-vs-sim calibration (paths are hard-coded; see README in this dir).
"""Resolve partial-board detections against the known board layout and return camera poses in the
robot (base_link) frame. Board layout (scene.json): pattern near edge at x = cart front + 0.167, centred,
surface z = 0.775; 10 squares along robot y, 7 along x. Square colour parity fixed with the head view."""
import json, itertools, numpy as np, cv2
P = "/home/xunwang2/project/XLeRobot/xle_sim_compare"
scene = json.load(open(f"{P}/scene.json")); det = json.load(open("/tmp/cmp/detections.json"))
SQ = 0.025; X0 = 0.196 + scene["board_near_edge_from_base_front_m"]; Z = scene["board_surface_height_m"]; Y0 = scene["board_lateral_offset_m"]
# inner corner (u, v): u = 0..8 along robot -y ... we define u along +y from the right edge, v along +x from near edge
def corner_xyz(u, v):  # u: 0..8 (9 corners across), v: 0..5 (6 corners along x)
    return np.array([X0 + (v + 1) * SQ, Y0 - 5 * SQ + (u + 1) * SQ, Z])
def square_colour(i, j, parity):  # square i: 0..9 across (+y), j: 0..6 along +x ; 0 = black
    return 0 if (i + j) % 2 == parity else 1
def K_for(cam):
    f = 337.2 if cam == "head" else 333.0
    return np.array([[f, 0, 320], [0, f, 240], [0, 0, 1.0]]), (np.zeros(5) if cam == "head" else np.array([-0.042, 0, 0, 0, 0.0]))
def score(img, rvec, tvec, K, D, parity):
    """correlation of image intensity with the predicted board colours at square centres + paper margin"""
    pts, cols = [], []
    for i in range(10):
        for j in range(7):
            c = np.array([X0 + (j + 0.5) * SQ, Y0 - 5 * SQ + (i + 0.5) * SQ, Z]); pts.append(c); cols.append(square_colour(i, j, parity))
    for t in np.linspace(-0.5, 10.5, 23):  # margin just outside the pattern (white paper)
        for s in (-0.4, 7.4):
            pts.append(np.array([X0 + s * SQ, Y0 - 5 * SQ + t * SQ, Z])); cols.append(1)
    pr, _ = cv2.projectPoints(np.array(pts), rvec, tvec, K, D); pr = pr.reshape(-1, 2)
    ok = (pr[:, 0] > 2) & (pr[:, 0] < 637) & (pr[:, 1] > 2) & (pr[:, 1] < 477)
    if ok.sum() < 12: return -1, 0
    g = cv2.GaussianBlur(img, (5, 5), 0).astype(float)
    v = np.array([g[int(y), int(x)] for x, y in pr[ok]]); c = np.array(cols, float)[ok]
    if v.std() < 1e-6 or c.std() < 1e-6: return -1, ok.sum()
    return float(np.corrcoef(v, c)[0, 1]), int(ok.sum())
results = {}
for key, d in det.items():
    pose, cam = key.split("/")
    a, b = d["size"]; img_pts = np.array(d["corners"], np.float32)
    img = cv2.cvtColor(cv2.imread(f"{P}/poses/{pose}/{cam}.png"), cv2.COLOR_BGR2GRAY)
    K, D = K_for(cam)
    best = None; cands = []
    for swap in (False, True):            # detected rows run along board u (across) or v (along x)
        A, B = (a, b) if not swap else (b, a)  # A corners along u (max 9), B along v (max 6)
        if A > 9 or B > 6: continue
        for su, sv in itertools.product((1, -1), (1, -1)):
            for ou in range(9 - A + 1):
                for ov in range(6 - B + 1):
                    obj = []
                    for k in range(a * b):
                        r, cidx = divmod(k, a)     # detection order: a per row, b rows
                        du, dv = (cidx, r) if not swap else (r, cidx)
                        u = ou + (du if su > 0 else A - 1 - du); v = ov + (dv if sv > 0 else B - 1 - dv)
                        obj.append(corner_xyz(u, v))
                    obj = np.array(obj, np.float32)
                    ok, rv, tv = cv2.solvePnP(obj, img_pts, K, D)
                    if not ok: continue
                    R, _ = cv2.Rodrigues(rv); cam_pos = -R.T @ tv.ravel()
                    if cam_pos[2] < Z + 0.02 or cam_pos[0] > X0: continue  # above the board, not beyond its near edge
                    pr, _ = cv2.projectPoints(obj, rv, tv, K, D); err = np.sqrt(((pr.reshape(-1, 2) - img_pts) ** 2).sum(1).mean())
                    if err > 3: continue
                    for parity in (0,):  # fixed by the full head view (pose2, score 0.99)
                        sc, n = score(img, rv, tv, K, D, parity)
                        cand = (sc, err, parity, swap, su, sv, ou, ov, R, tv.ravel(), cam_pos, n)
                        cands.append(cand)
                        if best is None or sc > best[0]: best = cand
    if best is None: print(key, "no valid candidate"); continue
    sc, err, parity, swap, su, sv, ou, ov, R, tv, cam_pos, n = best
    cands.sort(key=lambda c: -c[0])
    results[key] = dict(score=float(sc), reproj=float(err), parity=parity, R_cam_robot=R.tolist(), t_cam_robot=tv.tolist(), cam_pos_robot=cam_pos.tolist(),
                        candidates=[dict(score=float(c[0]), R_cam_robot=c[8].tolist(), t_cam_robot=c[9].tolist(), cam_pos_robot=c[10].tolist()) for c in cands[:8]])
    print("   candidates:", [(round(c[0], 2), np.round(c[10], 3).tolist()) for c in cands[:6]])
    print(f"{key:36s} size {a}x{b} score {sc:.2f} (n={n}) reproj {err:.2f}px parity {parity} -> camera at {np.round(cam_pos, 3)} m (robot frame)")
json.dump(results, open("/tmp/cmp/campose_robot.json", "w"), indent=1)
