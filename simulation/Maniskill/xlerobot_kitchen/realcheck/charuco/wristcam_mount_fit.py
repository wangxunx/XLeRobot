"""Fit the real wrist-camera mount (pose relative to Fixed_Jaw) from the finger silhouette.

The fingers are rigid to the wrist camera, so their outline in the wrist image depends only on the camera
mount (and the jaw angle). Real silhouette: pixels that stay constant over ~30 captures with the same gripper
reading (static_mask), undistorted with the calibrated intrinsics. Sim silhouette: segmentation of the gripper
links rendered with the calibrated pinhole intrinsics. The 6-DoF correction (OpenCV camera frame) on top of the
official SO-101 Hex-Nut mount minimises a symmetric chamfer distance between the two outlines.

  XLE_HW=xle040 python wristcam_mount_fit.py CALIB_OUT POSES_DIR
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
TICK = 2 * np.pi / 4096
JAW_SHIFT = 3.33 - 2.9531853


def real_silhouette(poses, cam, side, K, D, tol=40, std_thr=12.0):
    import cv2
    imgs, grips = [], []
    for p in sorted(glob.glob(f"{poses}/*/joints.json")):
        j = json.load(open(p))
        imgs.append(cv2.undistort(cv2.imread(p.replace("joints.json", f"{cam}.png")), K, D))
        grips.append(j["joints"][f"{side}_arm_gripper"]["raw"])
    grips = np.array(grips)
    med = float(np.median(grips))
    g = np.array(imgs)[np.abs(grips - med) < tol].astype(np.float32).mean(-1)
    m = (g.std(0) < std_thr).astype(np.uint8)
    m[-6:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 300 and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] > 400]
    return np.isin(lab, keep).astype(np.uint8), med


def main(out, poses):
    import cv2
    import gymnasium as gym
    import sapien
    import xlerobot_kitchen  # noqa: F401
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation as Rot
    from xlerobot_kitchen import robot as R
    from xlerobot_kitchen.kitchen_env import QPOS_NAMES
    from xlerobot_kitchen.to_lerobot import pick_render_devices

    intr = json.load(open(Path(out) / "intrinsics.json"))
    closed_raw = dict(right=1769, left=2076)  # fully closed readings (xle_sim_compare pose2)
    env = gym.make("XLeKitchen-Empty-v1", sim_backend="cpu", obs_mode="rgb+segmentation", render_backend=pick_render_devices(1)[0],
                   work_height=0.74, sensor_configs={c: dict(width=640, height=480) for c in ("fetch_left_arm_camera", "fetch_right_arm_camera", "fetch_head")})
    env.reset(seed=0)
    u = env.unwrapped
    robot = u.agent.robot
    T0 = R.T_FIXEDJAW_GRIPPERLINK @ R.T_GRIPPERLINK_MOUNT @ R.T_MOUNT_CAMERA  # OpenCV camera axes in Fixed_Jaw
    T0[:3, 3] += R.WRIST_LENS_FRONT * T0[:3, 2]
    report = {}
    for cam, side, uid in (("left_wrist", "left", "fetch_left_arm_camera"), ("right_wrist", "right", "fetch_right_arm_camera")):
        K, D = np.array(intr[cam]["K"]), np.array(intr[cam]["D"])
        real, grip = real_silhouette(poses, cam, side, K, D)
        rc = u.scene.sensors[uid].camera._render_cameras[0]
        rc.set_focal_lengths(K[0, 0], K[1, 1])
        rc.set_principal_point(K[0, 2], K[1, 2])
        q = robot.get_qpos()[0].cpu().numpy().copy()
        jaw = "Jaw" if side == "right" else "Jaw_2"
        q[QPOS_NAMES.index(jaw)] = -0.374533 + (grip - closed_raw[side]) * TICK + JAW_SHIFT
        robot.set_qpos(q[None])
        sfx = "" if side == "right" else "_2"
        ids = [l.per_scene_id[0].item() for l in robot.get_links() if l.name in (f"Fixed_Jaw{sfx}", f"Moving_Jaw{sfx}", f"Fixed_Jaw_tip{sfx}", f"Moving_Jaw_tip{sfx}")]
        dt_real = cv2.distanceTransform(1 - cv2.Canny(real * 255, 50, 150) // 255, cv2.DIST_L2, 3)
        edge_real = cv2.Canny(real * 255, 50, 150) > 0

        def render(x):
            C = np.eye(4); C[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); C[:3, 3] = x[3:]
            T = T0 @ C
            Rs = np.stack([T[:3, 2], -T[:3, 0], -T[:3, 1]], 1)  # OpenCV -> SAPIEN camera axes
            from transforms3d.quaternions import mat2quat
            rc.set_local_pose(sapien.Pose(T[:3, 3], mat2quat(Rs)))
            u.scene.update_render()
            s = u.scene.sensors[uid]; s.capture()
            seg = s.get_obs(segmentation=True)["segmentation"][0, ..., 0].cpu().numpy()
            return np.isin(seg, ids).astype(np.uint8)

        def cost(x):
            sim = render(x)
            e = cv2.Canny(sim * 255, 50, 150) > 0
            if e.sum() < 50:
                return 200.0
            dt_sim = cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3)
            return float(0.5 * np.mean(np.minimum(dt_real[e], 60)) + 0.5 * np.mean(np.minimum(dt_sim[edge_real], 60)))

        x0 = np.zeros(6)
        c0 = cost(x0)
        best = None
        for s0 in (x0, np.r_[0, 0, 0, 0.02, 0, 0], np.r_[0, 0, 0, -0.02, 0, 0], np.r_[0, 0, 0, 0, 0.02, 0]):
            r = minimize(cost, s0, method="Powell", options=dict(maxiter=4000, xtol=1e-4, ftol=1e-3))
            if best is None or r.fun < best.fun:
                best = r
        x = best.x
        sim0, sim1 = render(x0), render(x)
        iou = lambda a, b: float((a & b).sum() / max(1, (a | b).sum()))
        print(f"{cam}: gripper raw {grip:.0f}; chamfer {c0:.1f} px -> {best.fun:.1f} px; IoU {iou(sim0, real):.2f} -> {iou(sim1, real):.2f}")
        print(f"   mount correction (camera frame): rot {np.round(np.degrees(x[:3]), 1)} deg, trans {np.round(x[3:] * 1000, 1)} mm")
        vis = np.zeros((480, 640 * 2, 3), np.uint8)
        for k, sim in enumerate((sim0, sim1)):
            v = np.zeros((480, 640, 3), np.uint8); v[..., 1] = real * 200; v[..., 2] = sim * 200
            vis[:, 640 * k:640 * (k + 1)] = v
        cv2.imwrite(str(Path(out) / f"mount_fit_{cam}.png"), vis)
        report[cam] = dict(rotvec=x[:3].tolist(), trans_m=x[3:].tolist(), chamfer_px=[c0, float(best.fun)], iou=[iou(sim0, real), iou(sim1, real)], gripper_raw=grip)
    json.dump(report, open(Path(out) / "wristcam_mount.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
