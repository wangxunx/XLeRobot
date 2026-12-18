"""Render the sim robot at the real joint readings (through the joint map) and overlay on the real head image."""
import sys, json, numpy as np, gymnasium as gym
from PIL import Image, ImageDraw
import xlerobot_office
from xlerobot_kitchen.to_lerobot import JointMap
from xlerobot_kitchen.kitchen_env import QPOS_NAMES
from xlerobot_kitchen import robot as R
d, jm_path = sys.argv[1], sys.argv[2]
jm = JointMap(jm_path)
qidx = {n: i for i, n in enumerate(QPOS_NAMES)}
def sim_q(real, q):
    q = q.copy()
    for spec in jm.keys:
        k = spec["key"].replace(".pos", "")
        if k not in real: continue
        v = real[k]
        if spec["kind"] == "joint":
            q[qidx[spec["sim"]]] = np.radians(v / spec["sign"] + spec["offset_deg"])
        elif spec["kind"] == "gripper":
            q[qidx[spec["sim"]]] = jm.gripper_rad(spec, v)
    return q
sizes = {"fetch_head": (640, 480), "fetch_left_arm_camera": (640, 480), "fetch_right_arm_camera": (640, 480)}
env = gym.make("XLeOffice-Empty-v1", obs_mode="rgb+segmentation", sim_backend="cpu", num_envs=1, control_mode="pd_joint_pos_dual_arm",
               background=None, robot_pose_jitter=(0, 0), robot_y_range=0, sensor_configs=R.sensor_overrides(sizes))
env.reset(seed=0); u = env.unwrapped
q0 = u.agent.robot.get_qpos()[0].cpu().numpy()
rows = []
import os
tags = os.environ.get("TAGS", "left_arm,right_arm").split(",")
for tag in tags:
    real = json.load(open(f"{d}/{tag}.json")); real = real.get("joints", real)
    q = sim_q(real, q0)
    u.agent.robot.set_qpos(q[None]); obs = u.get_obs()
    sim = obs["sensor_data"]["fetch_head"]["rgb"][0].cpu().numpy()
    seg = obs["sensor_data"]["fetch_head"]["segmentation"][0, ..., 0].cpu().numpy()
    robot_ids = [i for i, o in u.segmentation_id_map.items() if o.__class__.__name__ == "Link"]
    mask = np.isin(seg, robot_ids).astype(np.uint8)
    import cv2
    edge = cv2.dilate(cv2.Canny(mask * 255, 50, 150), np.ones((3, 3), np.uint8)) > 0
    img = np.asarray(Image.open(f"{d}/{tag}_head.jpg").convert("RGB").resize((640, 480)))
    blend = img.copy(); blend[edge] = [255, 40, 40]
    tiles = []
    for x, lab in ((img, f"{tag} posed: real head"), (sim, "sim at the same readings"), (blend, "sim robot outline on the real image")):
        im = Image.fromarray(x); dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 300, 22], fill=(0, 0, 0)); dr.text((6, 5), lab, fill=(255, 255, 255)); tiles.append(np.asarray(im))
    rows.append(np.concatenate(tiles, 1))
    print(tag, {n: round(float(np.degrees(q[qidx[n]])), 1) for n in ("Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2", "Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "head_pan_joint", "head_tilt_joint")})
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[3]); print("saved")
