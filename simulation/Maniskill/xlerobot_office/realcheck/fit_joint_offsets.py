"""Fit joint-map offsets so the sim wrist-camera boards project onto the clicked board centres in the real head image."""
import sys, json, numpy as np, gymnasium as gym, yaml
from scipy.optimize import least_squares
import xlerobot_office
from xlerobot_kitchen.kitchen_env import QPOS_NAMES
from xlerobot_kitchen import robot as R
d, pts_file, jm_path = sys.argv[1:4]
pts = json.load(open(pts_file))
jm = yaml.safe_load(open(jm_path))
keys = {k["key"].replace(".pos", ""): k for k in jm["keys"] if k["kind"] == "joint"}
qidx = {n: i for i, n in enumerate(QPOS_NAMES)}
sizes = {"fetch_head": (640, 480), "fetch_left_arm_camera": (320, 240), "fetch_right_arm_camera": (320, 240)}
env = gym.make("XLeOffice-Empty-v1", obs_mode="none", sim_backend="cpu", render_backend="none", num_envs=1, control_mode="pd_joint_pos_dual_arm",
               background=None, robot_pose_jitter=(0, 0), robot_y_range=0, sensor_configs=R.sensor_overrides(sizes))
env.reset(seed=0); u = env.unwrapped
art = u.agent.robot._objs[0]
pm = art.create_pinocchio_model()
link_idx = {l.entity.name: i for i, l in enumerate(art.get_links())}
q0 = art.get_qpos().copy()
# board = wrist camera frame origin (camera PCB) in the Fixed_Jaw frame (official mount, no lens offset)
T_board = R.T_FIXEDJAW_GRIPPERLINK @ R.T_GRIPPERLINK_MOUNT @ R.T_MOUNT_CAMERA
board_local = T_board[:3, 3]
cfg = next(c for c in u.agent._sensor_configs if c.uid == "fetch_head")
cam_local = cfg.pose.to_transformation_matrix()[0].cpu().numpy() if hasattr(cfg.pose, "to_transformation_matrix") else cfg.pose.to_transformation_matrix()
mount_name = cfg.mount.name if cfg.mount is not None and hasattr(cfg.mount, "name") else cfg.entity_uid
mount_name = next(n for n in link_idx if n == mount_name or n.endswith(mount_name))
mount_idx = link_idx[mount_name]
W, H = 640, 480
f = H / 2 / np.tan(cfg.fov / 2)
K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
print("head camera mount", mount_name, "fovy deg", round(float(np.degrees(cfg.fov)), 1))
names = [n for n in keys]  # arm joints + head motors
x0 = np.array([keys[n]["offset_deg"] for n in names])
frames = {}
for tag in pts:
    j = json.load(open(f"{d}/{tag}.json"))
    frames[tag] = j["joints"] if "joints" in j else j
root = art.get_root_pose().to_transformation_matrix()

def project(offsets, real):
    q = q0.copy()
    for n, off in zip(names, offsets):
        k = keys[n]
        q[qidx[k["sim"]]] = np.radians(real[n] / k["sign"] + off)
    pm.compute_forward_kinematics(q)
    Tm = root @ pm.get_link_pose(mount_idx).to_transformation_matrix()
    Tc = Tm @ cam_local  # SAPIEN camera: x forward, y left, z up
    out = {}
    for side, link in (("left", "Fixed_Jaw_2"), ("right", "Fixed_Jaw")):
        Tj = root @ pm.get_link_pose(link_idx[link]).to_transformation_matrix()
        pw = Tj[:3, :3] @ board_local + Tj[:3, 3]
        pc = np.linalg.inv(Tc) @ np.r_[pw, 1]
        x, y, z = -pc[1], -pc[2], pc[0]  # -> OpenCV
        out[side] = K[:2, :2] @ np.array([x / z, y / z]) + K[:2, 2]
    return out

def residuals(offsets, prior_w=0.05):
    r = []
    for tag, obs in pts.items():
        pr = project(offsets, frames[tag])
        for side, uv in obs.items():
            r += list(pr[side] - np.array(uv))
    r += list(prior_w * (offsets - x0))  # weak pull to the current map (px per deg)
    return np.array(r)

def report(off, label):
    res = residuals(off, 0.0)
    print(f"{label}: reprojection RMS {np.sqrt(np.mean(res**2)):.1f} px, max {np.abs(res).max():.1f} px")
    for tag, obs in pts.items():
        pr = project(off, frames[tag])
        print("   " + tag.ljust(13) + "  ".join(f"{s}: real {obs[s]} sim {np.round(pr[s]).astype(int).tolist()}" for s in obs))

report(x0, "current map")
sol = least_squares(residuals, x0, diff_step=1e-3, x_scale=10.0)
report(sol.x, "fitted")
print("offset changes (deg):", {n: round(float(a - b), 1) for n, a, b in zip(names, sol.x, x0)})
json.dump({n: round(float(v), 3) for n, v in zip(names, sol.x)}, open(sys.argv[4], "w"), indent=1)
