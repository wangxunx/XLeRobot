"""Front-mount XLeRobot agent (``xlerobot_front``).

The stock ManiSkill ``xlerobot`` mounts both SO-101 arms 0.135 m behind the cart centre;
the real robot used here has the *front* mount (``assets/xlerobot/xlerobot_front.urdf`` in
this repo): arms at x=+0.065, top board / head mast shifted +0.2 m.

Instead of shipping a second URDF + SRDF, the variant is generated from the stock asset
(``~/.maniskill/data/robots/xlerobot``) by moving three fixed-joint origins, so the mount
offsets stay parameters (``ARM_MOUNT``) if the real robot is measured more precisely.
The SRDF (self-collision exclusions) is copied next to the generated URDF, because
ManiSkill only picks up an SRDF with the same basename.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from mani_skill import ASSET_DIR
from mani_skill.agents.registration import register_agent
from mani_skill.agents.robots.xlerobot.xlerobot import Xlerobot
from mani_skill.utils.structs.pose import Pose

STOCK_DIR = Path(ASSET_DIR) / "robots/xlerobot"
GEN_DIR = Path(ASSET_DIR) / "robots/xlerobot_front"
HERE = Path(__file__).resolve().parent

# Hardware profile, chosen per process with XLE_HW (each profile gets its own generated URDF
# directory, so processes with different profiles never overwrite each other's files):
#   legacy - stock SO-101 rigid jaws; wrist camera = stock URDF camera link, rolled upright
#            (what the v1-v3 datasets were rendered with)
#   v040   - XLeRobot 0.4.0: printed gripper with soft fin-ray fingers on both jaws (visual
#            meshes from hardware/step/XLeRobot_040, scripts/build_gripper_v040.py; collision
#            shapes stay the SO-101 jaws) and the wrist camera where the official Hex-Nut 32x32
#            mount puts it (TheRobotStudio SO-ARM100 so101_new_calib_camera.urdf)
#   xle040 - the real XLeRobot 0.4.0: v040 gripper + camera AND official SO-101 arms (the stock
#            asset's arms are SO-100 geometry; see so101_arms.py), camera FOVs from the real cameras
HW = os.environ.get("XLE_HW", "legacy")
GRIPPER = {"legacy": "so101", "v040": "v040", "xle040": "v040"}[HW]
ARMS = {"legacy": "so100", "v040": "so100", "xle040": "so101"}[HW]
V040_LOOK = HW in ("v040", "xle040")  # fin-ray gripper + official wrist camera
GRIPPER_VISUALS = {
    "so101": {},
    "v040": {"meshes/Fixed_Jaw.stl": "meshes_v040/fixed_jaw_v040.stl",
             "meshes/Moving_Jaw.stl": "meshes_v040/moving_jaw_v040.stl"},
}

def _tf(xyz, rpy) -> np.ndarray:
    """URDF origin (fixed-axis roll/pitch/yaw) -> 4x4."""
    from transforms3d.euler import euler2mat

    t = np.eye(4)
    t[:3, :3] = euler2mat(*rpy, "sxyz")
    t[:3, 3] = xyz
    return t


# Official SO-101 wrist camera (TheRobotStudio/SO-ARM100, Simulation/SO101/so101_new_calib_camera.urdf):
# gripper_link -> wrist_camera_mount_link -> wrist_camera_link (OpenCV axes: x right, y down,
# z = optical axis). Our Fixed_Jaw is the same CAD as their gripper_link up to an axis swap
# (ICP of wrist_roll_follower + sts3215 onto Fixed_Jaw + motor: 0.6 mm median residual).
T_FIXEDJAW_GRIPPERLINK = np.array([[-1.0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
T_GRIPPERLINK_MOUNT = _tf((-0.0150, 0.0240, -0.0315), (-1.5708, -0.0008, -1.5708))
# m along the optical axis from the camera board: the lens barrel of wrist_camera_so101_v1.stl
# ends at 26 mm and blocks the view below ~15 mm; 18 mm puts the finger roots at the image
# bottom as on the real robot. To be refined by fitting the finger outlines in real images.
WRIST_LENS_FRONT = 0.018
T_MOUNT_CAMERA = _tf((-0.04941, -0.03813, 0.0175), (0.0, -1.5708, -2.0076))


# fixed-joint origins (xyz, base_link frame). Defaults = xlerobot_front.urdf in this repo.
# SO-101 arms (xle040): (x, y) of the vertical shoulder-pan axis and z of the arm-base bottom in the
# robot base_link frame. Measured on the robot: mounting surface 0.765 m above the floor, pan axes
# 27 cm apart (y = +-0.135; hardware/step/XLeRobot_040 octagon mounts: +-0.1365) and ~4 cm behind
# the base front face (x = CART_FRONT_X 0.196 - 0.040). Consistent with the real head view: the
# shoulders sit at the bottom image corners. ~2 cm uncertainty (front-face reference), to be refined
# by the ChArUco hand-eye calibration.
SO101_PAN_AXES = {"": (0.156, -0.135, 0.765), "_2": (0.156, 0.135, 0.765)}
if os.environ.get("XLE_SO101_PAN_AXES"):  # experiments / calibration: {"": [x, y, z], "_2": [x, y, z]}
    SO101_PAN_AXES = {k: tuple(v) for k, v in json.loads(os.environ["XLE_SO101_PAN_AXES"]).items()}
ARM_MOUNT = {
    "arm_base_joint": (0.065, -0.133, 0.760),  # right arm (arm1)
    "arm_base_joint_2": (0.065, 0.133, 0.760),  # left arm (arm2)
    "top_base_joint": (0.2, 0.0, 0.73),  # top board + head mast
}


# Fin-ray fingers (XLeRobot 0.4.0), opt-in (agent ``xlerobot_front_finray``; the office tasks use it by
# default, the kitchen keeps ``xlerobot_front``). The stock model keeps the rigid SO-101 jaw collisions
# under the fin-ray visuals: a held 1.5 cm marker touched the rigid moving jaw while the visible fin-ray
# finger stood ~9 mm off it, and at the stock closed limit (Jaw = 0) the fin-ray fingers are still 18 mm
# apart, while the real fingers close flat on each other. With finray=True the finger collisions are the
# convex hulls of the fin-ray finger meshes (assets/gripper_v040/*_finger_v040_hull.stl; the jaw bodies
# keep the stock part1 hulls) and the jaw may close until the hulls touch (-0.255 rad -> limit -0.26).
# It also gets the real gripper's colours (black jaws, white ribs, black finger skins).
FINRAY_JAW_LOWER = -0.26


def _finray_collisions(src: str) -> str:
    def mesh_block(fn):
        return (r'\s*<collision>\s*<origin[^>]*/>\s*<geometry>\s*<mesh\s*filename="' + re.escape(fn)
                + r'"\s*/>\s*</geometry>\s*</collision>')
    hull = ('\n    <collision><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="meshes_v040/{}"/></geometry>'
            '</collision>')
    src, n = re.subn(mesh_block("meshes/Fixed_Jaw_part2.ply"), hull.format("fixed_finger_v040_hull.stl"), src)
    assert n == 2, n
    src, n = re.subn(mesh_block("meshes/Moving_Jaw_part2.ply"), hull.format("moving_finger_v040_hull.stl"), src)
    assert n == 2, n
    src, n = re.subn(mesh_block("meshes/Moving_Jaw_part3.ply"), "", src)
    assert n == 2, n
    # parts of the real gripper that were visual-only / bigger than the stock hulls: the wrist camera module
    # (sticks out 6.5 cm sideways) and the printed jaw bodies. Without them the receiving gripper's camera
    # passed through the giving gripper's fingers at the handover (collision shapes still >= 9 mm apart).
    for jaw, extra in (("Fixed_Jaw", ("fixed_body_v040_hull.stl", "wrist_camera_v040_hull.stl")),
                       ("Moving_Jaw", ("moving_body_v040_hull.stl",))):
        for suffix in ("", "_2"):
            cols = "".join(hull.format(f) for f in extra)
            src, n = re.subn(rf'(<link name="{jaw}{suffix}">.*?)(\s*</link>)', lambda m: m.group(1) + cols + m.group(2), src, count=1, flags=re.S)
            assert n == 1, (jaw, suffix)
    # looks as on the real 0.4.0 gripper: black printed jaws, white fin-ray ribs, black textured finger skins
    # (scripts/build_gripper_v040_colors.py); the stock "white" material is a 0.3 grey
    def vis(name, mesh, rgba):
        return (f'<visual name="{name}"><origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="meshes_v040/{mesh}"/>'
                f'</geometry><material name="{name}_mat"><color rgba="{rgba}"/></material></visual>')
    for part, side in (("fixed_jaw_chassis", "fixed"), ("moving_jaw_chassis", "moving")):
        new = "\n    ".join([vis(f"{side}_body", f"{side}_body_v040.stl", "0.03 0.03 0.03 1"),
                              vis(f"{side}_finger_ribs", f"{side}_finger_white_v040.stl", "0.92 0.92 0.90 1"),
                              vis(f"{side}_finger_skin", f"{side}_finger_black_v040.stl", "0.04 0.04 0.04 1")])
        src, n = re.subn(rf'<visual name="{part}">.*?</visual>', lambda m: new, src, flags=re.S)
        assert n == 2, (part, n)
    for jaw in ("Jaw", "Jaw_2"):
        src, n = re.subn(rf'(<joint name="{jaw}" type="revolute">.*?<limit\s+lower=")([^"]*)(")',
                         lambda m: m.group(1) + f"{FINRAY_JAW_LOWER:g}" + m.group(3), src, count=1, flags=re.S)
        assert n == 1, jaw
    return src


def build_front_urdf(mount: dict = ARM_MOUNT, out_dir: Path | None = None, gripper: str = GRIPPER,
                     arms: str = ARMS, profile: str = HW, finray: bool = False) -> str:
    out_dir = out_dir or (GEN_DIR if profile == "legacy" else GEN_DIR.with_name(f"xlerobot_front_{profile}"))
    if finray:
        assert gripper == "v040", "fin-ray collisions need the v040 gripper (XLE_HW=v040 / xle040)"
        out_dir = out_dir.with_name(out_dir.name + "_finray")
    src = (STOCK_DIR / "xlerobot.urdf").read_text()
    for old, new in GRIPPER_VISUALS[gripper].items():
        assert src.count(f'filename="{old}"') == 2, old  # one per arm
        src = src.replace(f'filename="{old}"', f'filename="{new}"')
    if gripper == "v040":
        # wrist camera: drop the stock camera-link visuals (they sit in front of the official
        # camera position) and add the official Hex-Nut mount + camera body to each Fixed_Jaw
        for cam in ("Right_Arm_Camera", "Left_Arm_Camera"):
            src, n = re.subn(rf'(<link name="{cam}">).*?(</link>)', r"\1\2", src, flags=re.S)
            assert n == 1, cam
        for jaw in ("Fixed_Jaw", "Fixed_Jaw_2"):
            vis = ('<visual name="wrist_camera_v040"><origin xyz="0 0 0" rpy="0 0 0"/><geometry>'
                   '<mesh filename="meshes_v040/wrist_camera_v040.stl"/></geometry>'
                   '<material name="motor"></material></visual>')
            src, n = re.subn(rf'(<link name="{jaw}">.*?)(</link>)', lambda m: m.group(1) + vis + m.group(2), src, count=1, flags=re.S)
            assert n == 1, jaw
    for joint, xyz in mount.items():
        pat = re.compile(rf'(<joint name="{joint}"[^>]*>\s*<origin [^>]*?xyz=")([^"]*)(")', re.S)
        src, n = pat.subn(lambda m: m.group(1) + " ".join(f"{v:g}" for v in xyz) + m.group(3), src)
        assert n == 1, f"joint {joint} not found in stock xlerobot.urdf"
    if arms == "so101":
        from .so101_arms import replace_arms

        src = replace_arms(src, SO101_PAN_AXES, T_FIXEDJAW_GRIPPERLINK, materials={"3d_printed": "white", "sts3215": "motor"})
    if finray:
        src = _finray_collisions(src)
        src = _real_joint_limits(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    urdf = out_dir / "xlerobot_front.urdf"
    # many worker processes import this concurrently: write atomically and only on change,
    # otherwise a process can parse a half-written file
    _atomic_write(urdf, src)
    _atomic_write(out_dir / "xlerobot_front.srdf", (STOCK_DIR / "xlerobot.srdf").read_text())
    for link, target in (("meshes", STOCK_DIR / "meshes"), ("meshes_v040", HERE / "assets/gripper_v040"),
                         ("meshes_so101", HERE / "assets/so101_official")):
        if not (out_dir / link).exists():
            try:
                os.symlink(target, out_dir / link)
            except FileExistsError:
                pass
    return str(urdf)


REAL_LIMITS = HERE.parent / "xlerobot_office/real_joint_limits.yaml"


def _real_joint_limits(src: str) -> str:
    """Arm joint limits of the real robots (xlerobot_office/real_joint_limits.yaml, made from their LeRobot
    calibration ranges by xlerobot_office/realcheck/real_joint_limits.py): the stock SO-101 limits let the
    office expert roll a wrist to 206 deg where the real servo stops at 92."""
    if not REAL_LIMITS.exists():
        return src
    import yaml

    for joint, (lo, hi) in yaml.safe_load(REAL_LIMITS.read_text())["joints_deg"].items():
        pat = re.compile(rf'(<joint name="{joint}"[^>]*>.*?<limit[^>]*?)lower="[^"]*" upper="[^"]*"', re.S)
        src, n = pat.subn(lambda m: m.group(1) + f'lower="{np.radians(lo):.5f}" upper="{np.radians(hi):.5f}"', src, count=1)
        assert n == 1, joint
    return src


def _atomic_write(path: Path, text: str):
    if path.exists() and path.read_text() == text:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


@register_agent(asset_download_ids=["xlerobot"])
class XlerobotFront(Xlerobot):
    uid = "xlerobot_front"
    urdf_path = build_front_urdf() if (STOCK_DIR / "xlerobot.urdf").exists() else ""

    # ---- wrist cameras ------------------------------------------------------------------
    # The stock URDF mounts the wrist cameras with image-up along the jaw opening direction, so
    # with the jaws opening sideways (camera on top, wrist roll +90 deg: the pose used for every
    # grasp) the image is rotated 90 deg. The real XLeRobot wrist cameras show that pose upright
    # with both fingers at the bottom centre (checked on the robot 2026-12-15): roll the sim
    # cameras -90 deg about their optical axis (camera x) to match.
    WRIST_CAMERAS = ("fetch_right_arm_camera", "fetch_left_arm_camera")
    WRIST_CAMERA_ROLL_DEG = -90.0

    # v040: vertical FOV of the DH-200W-X1 module at 640x480 (spec D93/H84/V57 deg for 16:9; the
    # 4:3 modes crop the sides, so V stays 57 deg). Replace with the checkerboard calibration.
    # xle040: all three real cameras are the same module; checkerboard captures of the real robot
    # (xle_sim_compare, 2026-12-15): head f = 337 px, left wrist f = 333 px at 640x480 -> vertical
    # FOV 70.9 / 71.6 deg (horizontal ~87 deg); the spec sheet's 57 deg was wrong.
    WRIST_FOVY_DEG = {"v040": 57.0, "xle040": 71.6}.get(HW, 57.0)
    # v040 head camera: vertical FOV from one checkerboard image of the real head camera
    # (f ~ 350 px at 640x480). Stock ManiSkill value is 1.6 rad = 92 deg.
    HEAD_FOVY_DEG = {"v040": 69.0, "xle040": 70.9}.get(HW, 69.0)

    @property
    def _sensor_configs(self):
        cfgs = super()._sensor_configs
        h = np.radians(self.WRIST_CAMERA_ROLL_DEG) / 2
        for c in cfgs:
            if c.uid == "fetch_head" and V040_LOOK:
                c.fov = calibrated_fovy("fetch_head") if USE_CALIBRATION else np.radians(self.HEAD_FOVY_DEG)
            if c.uid not in self.WRIST_CAMERAS:
                continue
            if V040_LOOK:
                c.entity_uid = {"fetch_right_arm_camera": "Fixed_Jaw", "fetch_left_arm_camera": "Fixed_Jaw_2"}[c.uid]
                c.pose = Pose.create_from_pq(*official_wrist_camera_pose(c.uid if USE_CALIBRATION else None))
                c.fov = calibrated_fovy(c.uid) if USE_CALIBRATION else np.radians(self.WRIST_FOVY_DEG)
                if USE_CALIBRATION:  # keep the camera's own housing out of view (hand-eye lens position)
                    c.near = calibration().get("wrist_near_m", c.near)
            else:
                c.pose = Pose.create_from_pq([0.0, 0.0, 0.0], [np.cos(h), np.sin(h), 0.0, 0.0])
        return cfgs


# ---- real-robot camera calibration (XLE_HW=xle040), realcheck/charuco/make_calibration.py
# XLE_CALIB selects the calibration generation: unset = option A (2026-12-16; datasets v6 were converted with
# it), "planb" = base-anchored hand-eye calibration (2026-12-17, realcheck/CALIBRATION_CN.md section 7).
# The matching joint map is chosen the same way (to_lerobot.default_joint_map).
# "none" = no real-robot calibration at all (office scene): nominal camera models only - official SO-101
# wrist mount, ideal pinhole with the module's vertical FOV (HEAD_FOVY_DEG / WRIST_FOVY_DEG), centred
# principal point; to_lerobot then needs an explicit --joint-map.
CALIB = os.environ.get("XLE_CALIB", "")
CALIBRATION_FILE = {"": "assets/xle040_calibration.json", "planb": "assets/xle040_calibration_planb.json",
                    "none": None}[CALIB]
USE_CALIBRATION = HW == "xle040" and CALIBRATION_FILE is not None
SENSOR_TO_CAL = {"fetch_head": "head", "fetch_left_arm_camera": "left_wrist", "fetch_right_arm_camera": "right_wrist"}
_calibration = None


def calibration() -> dict:
    global _calibration
    if _calibration is None:
        _calibration = json.loads((HERE / CALIBRATION_FILE).read_text())
    return _calibration


def calibrated_K(uid: str, width: int, height: int) -> np.ndarray:
    """Calibrated pinhole intrinsics of a real camera (measured at 640x480), scaled to width x height."""
    cal = calibration()
    W, H = cal["image_size"]
    K = np.array(cal["intrinsics"][SENSOR_TO_CAL[uid]]["K"], dtype=np.float64)
    S = np.diag([width / W, height / H, 1.0])
    K = S @ K
    K[0, 2] += 0.5 * (width / W - 1)  # pixel-centre convention
    K[1, 2] += 0.5 * (height / H - 1)
    return K


def calibrated_fovy(uid: str) -> float:
    cal = calibration()
    W, H = cal["image_size"]
    return float(2 * np.arctan(H / 2 / calibrated_K(uid, W, H)[1, 1]))


def sensor_overrides(sizes: dict) -> dict:
    """gym.make(sensor_configs=...) for {uid: (width, height)}: with XLE_HW=xle040 the cameras get the full
    calibrated intrinsics (focal + principal point) at that resolution (unless XLE_CALIB=none); otherwise
    only the size."""
    out = {}
    for uid, (w, h) in sizes.items():
        out[uid] = dict(width=w, height=h)
        if USE_CALIBRATION and uid in SENSOR_TO_CAL:
            out[uid].update(intrinsic=calibrated_K(uid, w, h), fov=None)
    return out


def official_wrist_camera_pose(uid: str | None = None):
    """(position, quaternion wxyz) of the wrist camera in the Fixed_Jaw frame, SAPIEN camera axes
    (x forward, y left, z up). Official SO-101 Hex-Nut mount; with ``uid`` (XLE_HW=xle040) plus that real
    camera's mount correction (finger-silhouette fit, OpenCV camera frame)."""
    from scipy.spatial.transform import Rotation
    from transforms3d.quaternions import mat2quat

    t = T_FIXEDJAW_GRIPPERLINK @ T_GRIPPERLINK_MOUNT @ T_MOUNT_CAMERA
    t[:3, 3] += WRIST_LENS_FRONT * t[:3, 2]  # render from the lens front, not inside the camera body
    if uid is not None:
        corr = calibration()["wrist_mount_correction"][SENSOR_TO_CAL[uid]]
        C = np.eye(4)
        C[:3, :3] = Rotation.from_rotvec(corr["rotvec"]).as_matrix()
        C[:3, 3] = corr["trans_m"]
        t = t @ C
    r_cv = t[:3, :3]
    r_sapien = np.stack([r_cv[:, 2], -r_cv[:, 0], -r_cv[:, 1]], axis=1)
    return t[:3, 3].tolist(), mat2quat(r_sapien).tolist()


@register_agent(asset_download_ids=["xlerobot"])
class XlerobotFrontFinray(XlerobotFront):
    """``xlerobot_front`` with fin-ray finger collisions and the wider jaw range (see build_front_urdf)."""

    uid = "xlerobot_front_finray"
    urdf_path = build_front_urdf(finray=True) if (STOCK_DIR / "xlerobot.urdf").exists() and GRIPPER == "v040" else ""
    jaw_lower = FINRAY_JAW_LOWER
