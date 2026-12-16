"""Check the xle040 calibration: rendered wrist fingers vs the real static finger mask (IoU) and the
joint-map round trip sim q -> real value -> sim q.  XLE_HW=xle040 python verify_calibration.py CALIB_OUT POSES_DIR"""
import sys, numpy as np, gymnasium as gym, cv2
from pathlib import Path; _H = Path(__file__).resolve().parent; sys.path.insert(0, str(_H.parents[2])); sys.path.insert(0, str(_H))
import xlerobot_kitchen; from xlerobot_kitchen import robot as R
from xlerobot_kitchen.kitchen_env import QPOS_NAMES
from xlerobot_kitchen.to_lerobot import pick_render_devices, JointMap
from wristcam_mount_fit import real_silhouette
import json
CAL_OUT, POSES = sys.argv[1], sys.argv[2]
intr = json.load(open(f"{CAL_OUT}/intrinsics.json"))
env = gym.make("XLeKitchen-Empty-v1", sim_backend="cpu", obs_mode="rgb+segmentation", render_backend=pick_render_devices(1)[0], work_height=0.74,
               sensor_configs=R.sensor_overrides({c: (640, 480) for c in ("fetch_left_arm_camera", "fetch_right_arm_camera", "fetch_head")}))
env.reset(seed=0); u = env.unwrapped; robot = u.agent.robot
jm = JointMap(); print("joint map:", jm.path.split("/")[-1])
for cam, side, uid, sfx in (("left_wrist", "left", "fetch_left_arm_camera", "_2"), ("right_wrist", "right", "fetch_right_arm_camera", "")):
    real, grip = real_silhouette(POSES, cam, side, np.array(intr[cam]["K"]), np.array(intr[cam]["D"]))
    spec = next(k for k in jm.keys if k["key"] == f"{side}_arm_gripper.pos")
    lo, hi = 2045 if side == "left" else 1713, 3492 if side == "left" else 3163
    q = robot.get_qpos()[0].cpu().numpy().copy(); q[QPOS_NAMES.index("Jaw" + sfx)] = jm.gripper_rad(spec, (grip - lo) / (hi - lo) * 100); robot.set_qpos(q[None])
    obs = u.get_obs(); seg = obs["sensor_data"][uid]["segmentation"][0, ..., 0].cpu().numpy()
    ids = [l.per_scene_id[0].item() for l in robot.get_links() if l.name in (f"Fixed_Jaw{sfx}", f"Moving_Jaw{sfx}", f"Fixed_Jaw_tip{sfx}", f"Moving_Jaw_tip{sfx}")]
    sim = np.isin(seg, ids)
    print(f"{cam}: IoU sim vs real finger mask {(sim & (real > 0)).sum() / max(1, (sim | (real > 0)).sum()):.2f}  | K used:", np.round(u.scene.sensors[uid].camera.get_intrinsic_matrix()[0].cpu().numpy(), 1).tolist())
# joint map round trip: sim q -> real value -> sim q
qidx = {n: i for i, n in enumerate(QPOS_NAMES)}
q = np.random.default_rng(0).uniform(-1, 1, len(QPOS_NAMES)); q[qidx["Jaw"]] = 0.8; q[qidx["Jaw_2"]] = 1.2
v = jm.state(q, np.zeros_like(q), qidx)
from xlerobot_kitchen.eval_policy import ActionMapper
am = ActionMapper(jm); a = am(v, q, qidx)
print("round trip arm joints max err (rad):", np.abs(a[:10] - np.r_[[q[qidx[n]] for n in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2")]]).max())
print("round trip jaws (rad):", a[10] * 20, a[11] * 20, "(expected 0.8, 1.2)")
