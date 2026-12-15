# Research script used for the 2026-12-15 real-vs-sim calibration (paths are hard-coded; see README in this dir).
import json, sys, os, numpy as np
sys.path.insert(0, "/home/xunwang2/project/XLeRobot/simulation/Maniskill")
sys.path.insert(0, "/home/xunwang2/project/XLeRobot/simulation/Maniskill/xlerobot_kitchen/realcheck")
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
import compare_real as cr
import xlerobot_kitchen.robot as robot
from xlerobot_kitchen.kitchen_env import QPOS_NAMES
from xlerobot_kitchen.ik import ArmIK
root = "/home/xunwang2/project/XLeRobot/xle_sim_compare"
scene = json.load(open(f"{root}/scene.json")); scene["black_parity"] = 0
env = cr.build_env(scene, {k: (64, 48) for k in ("fetch_head", "fetch_left_arm_camera", "fetch_right_arm_camera")},
                   {k: 1.0 for k in ("fetch_head", "fetch_left_arm_camera", "fetch_right_arm_camera")}, "cpu")
env.reset(seed=0); u = env.unwrapped
q0 = np.zeros(len(QPOS_NAMES), np.float32); q0[QPOS_NAMES.index("head_tilt_joint")] = np.radians(scene["head_camera"]["pose_estimate"]["pitch_down_deg"])
u.agent.robot.set_qpos(q0[None]); u.scene.update_render()
cam = json.load(open("/tmp/cmp/campose_robot.json"))
def T_of(c):
    R = np.array(c["R_cam_robot"]); t = np.array(c["t_cam_robot"]); T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = -R.T @ t; return T
# anchor: the real head camera (pose2, full board) is placed where the sim head camera is
s = u.scene.sensors["fetch_head"]; from transforms3d.quaternions import quat2mat
gp = s.camera.global_pose; Rsap = quat2mat(gp.q[0].numpy()); Tsim = np.eye(4)
Tsim[:3, :3] = np.stack([-Rsap[:, 1], -Rsap[:, 2], Rsap[:, 0]], 1); Tsim[:3, 3] = gp.p[0].numpy()  # SAPIEN -> OpenCV axes
Treal = T_of(cam["pose2_reach_closed/head"])
ANCHOR = Tsim @ np.linalg.inv(Treal)   # maps tape-measured robot frame -> head-anchored robot frame
print("head anchor shift (m):", np.round(ANCHOR[:3, 3], 3), " rot (deg):", np.round(np.degrees(Rot.from_matrix(ANCHOR[:3, :3]).as_rotvec()), 2))
T_FJ_CAM = robot.T_FIXEDJAW_GRIPPERLINK @ robot.T_GRIPPERLINK_MOUNT @ robot.T_MOUNT_CAMERA
T_FJ_CAM[:3, 3] += robot.WRIST_LENS_FRONT * T_FJ_CAM[:3, 2]
caps = {p: json.load(open(f"{root}/poses/{p}/joints.json")) for p in ("pose1_reach_open", "pose2_reach_closed", "pose3_rest_head_pan45")}
TICK = 2 * np.pi / 4096
DIRS = dict(shoulder_pan=1, shoulder_lift=-1, elbow_flex=1, wrist_flex=1, wrist_roll=-1)
if os.environ.get("ALL_DIRS"): DIRS = dict(zip(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], json.loads(os.environ["ALL_DIRS"])))
import os
LEFT_DIRS = dict(DIRS, **json.loads(os.environ.get("LEFT_DIRS", "{}")))
RIGHT_DIRS = dict(DIRS, **json.loads(os.environ.get("RIGHT_DIRS", "{}")))
J = list(DIRS)
iks = {"right": ArmIK(env, "right"), "left": ArmIK(env, "left")}
CH = json.loads(os.environ.get("CAND", "{}"))  # {"pose3_rest_head_pan45/left_wrist": 1, ...}
SKIP = set(json.loads(os.environ.get("SKIP", "[]")))
obs = [(k.split("/")[0], k.split("/")[1].split("_")[0], ANCHOR @ T_of(c["candidates"][CH.get(k, 0)])) for k, c in cam.items() if "wrist" in k and k not in SKIP]
print("observations:", [(p, s) for p, s, _ in obs])
init = json.load(open("/tmp/cmp/armfit.json"))
def fk_cam(side, raw, offs, base_d):
    ik = iks[side]; q = np.zeros(len(QPOS_NAMES))
    D = LEFT_DIRS if side == "left" else RIGHT_DIRS
    for i, j in enumerate(J): q[ik.qidx[i]] = D[j] * (raw[f"{side}_arm_{j}"]["raw"] - offs[i]) * TICK
    ik.pm.compute_forward_kinematics(q); fj = ik.pm.get_link_pose(ik.link_idx)
    T = np.eye(4); T[:3, :3] = Rot.from_quat(np.r_[fj.q[1:], fj.q[0]]).as_matrix(); T[:3, 3] = fj.p
    T = T @ CAMCORR @ T_FJ_CAM; T[:3, 3] += base_d; return T
INDEP = bool(os.environ.get("INDEP_BASE"))
FIXY = os.environ.get("FIX_Y")      # pan-axis |y| measured (m): base y fixed, x shared & free
CAMC = bool(os.environ.get("CAM_CORR"))  # small wrist-camera pose correction in the Fixed_Jaw frame (shared)
SIM_Y = 0.133 if not os.environ.get("XLE_SO101_PAN_AXES") else abs(json.loads(os.environ["XLE_SO101_PAN_AXES"])[""][1])
CAMCORR = np.eye(4)
def unpack(x):
    global CAMCORR
    offs = {"right": x[0:5], "left": x[5:10]}
    if FIXY:
        dy = float(FIXY) - SIM_Y
        if CAMC:
            c = x[11:17]; CAMCORR = np.eye(4); CAMCORR[:3, :3] = Rot.from_rotvec(c[3:]).as_matrix(); CAMCORR[:3, 3] = c[:3]
        return offs, {"right": np.array([x[10], -dy, 0.0]), "left": np.array([x[10], dy, 0.0])}
    if INDEP:
        return offs, {"right": np.array(x[10:13]), "left": np.array(x[13:16])}
    dx, dy, dz = x[10:13]
    return offs, {"right": np.array([dx, -dy, dz]), "left": np.array([dx, dy, dz])}
def resid(x, w=0.3):
    offs, bd = unpack(x); r = []
    for pose, side, Tobs in obs:
        Tc = fk_cam(side, caps[pose]["joints"], offs[side], bd[side])
        r += list(Tc[:3, 3] - Tobs[:3, 3]); r += list(w * Rot.from_matrix(Tc[:3, :3].T @ Tobs[:3, :3]).as_rotvec())
    if FIXY:
        r += [0.02 * x[10]]
        if CAMC: r += list(np.r_[0.3 * x[11:14], 0.03 * x[14:17]])  # camera correction: weak prior (m, rad)
    else:
        for k in range(10, len(x), 3):
            r += list(np.array([0.02, 0.02, 2.0]) * x[k:k + 3])  # base offsets small; height measured
    return np.array(r)
best = None
if os.environ.get("SEED_MID"):
    jj = caps["pose1_reach_open"]["joints"]
    seeds = [np.r_[[sum(jj[f"right_arm_{j}"]["calib_range"]) / 2 for j in J], [sum(jj[f"left_arm_{j}"]["calib_range"]) / 2 for j in J], 0, 0, 0]]
else:
    seeds = [np.r_[[init["pose1_reach_open/right_wrist"]["offsets"][j] for j in J], [init["pose2_reach_closed/left_wrist"]["offsets"][j] for j in J], 0, 0, 0]]
rng = np.random.default_rng(1)
for k in range(int(os.environ.get("NSEED", "40"))):
    s0 = np.r_[seeds[0][:10], [0.0] * (7 if CAMC else 1)] if FIXY else (np.r_[seeds[0], [0, 0, 0]] if INDEP else seeds[0])
    nb = len(s0) - 10
    x0 = s0.copy() if k == 0 else s0 + np.r_[rng.normal(0, 250, 10), rng.normal(0, 0.02, nb)]
    r = least_squares(resid, x0, x_scale=np.r_[[200] * 10, [0.02] * nb])
    if best is None or r.cost < best.cost: best = r
offs, bd = unpack(best.x)
print("fitted zero offsets (raw ticks):")
for side in ("right", "left"): print(f"  {side}:", {j: int(round(v)) for j, v in zip(J, offs[side])})
print("arm base shift vs sim (m):", "right", np.round(bd["right"], 3), "left", np.round(bd["left"], 3))
if CAMC: print("camera correction in Fixed_Jaw: t (mm)", np.round(best.x[11:14] * 1000, 1), "rot (deg)", np.round(np.degrees(best.x[14:17]), 1))
for pose, side, Tobs in obs:
    Tc = fk_cam(side, caps[pose]["joints"], offs[side], bd[side])
    print(f"  {pose:24s} {side:5s}: pos err {np.linalg.norm(Tc[:3,3]-Tobs[:3,3])*1000:5.1f} mm, rot err {np.degrees(np.linalg.norm(Rot.from_matrix(Tc[:3,:3].T@Tobs[:3,:3]).as_rotvec())):4.1f} deg")
print("TOTALCOST", best.cost)
json.dump(dict(offsets={s: dict(zip(J, map(float, offs[s]))) for s in offs}, dirs=DIRS, base_shift={k: v.tolist() for k, v in bd.items()}, anchor=ANCHOR.tolist()), open("/tmp/cmp/jointfit.json", "w"), indent=1)
