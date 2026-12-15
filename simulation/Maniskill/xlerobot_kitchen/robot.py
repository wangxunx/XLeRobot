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

# fixed-joint origins (xyz, base_link frame). Defaults = xlerobot_front.urdf in this repo.
ARM_MOUNT = {
    "arm_base_joint": (0.065, -0.133, 0.760),  # right arm (arm1)
    "arm_base_joint_2": (0.065, 0.133, 0.760),  # left arm (arm2)
    "top_base_joint": (0.2, 0.0, 0.73),  # top board + head mast
}


def build_front_urdf(mount: dict = ARM_MOUNT, out_dir: Path = GEN_DIR) -> str:
    src = (STOCK_DIR / "xlerobot.urdf").read_text()
    for joint, xyz in mount.items():
        pat = re.compile(rf'(<joint name="{joint}"[^>]*>\s*<origin [^>]*?xyz=")([^"]*)(")', re.S)
        src, n = pat.subn(lambda m: m.group(1) + " ".join(f"{v:g}" for v in xyz) + m.group(3), src)
        assert n == 1, f"joint {joint} not found in stock xlerobot.urdf"
    out_dir.mkdir(parents=True, exist_ok=True)
    urdf = out_dir / "xlerobot_front.urdf"
    # many worker processes import this concurrently: write atomically and only on change,
    # otherwise a process can parse a half-written file
    _atomic_write(urdf, src)
    _atomic_write(out_dir / "xlerobot_front.srdf", (STOCK_DIR / "xlerobot.srdf").read_text())
    meshes = out_dir / "meshes"
    if not meshes.exists():
        try:
            os.symlink(STOCK_DIR / "meshes", meshes)
        except FileExistsError:
            pass
    return str(urdf)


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

    # The stock URDF mounts the wrist cameras with image-up along the jaw opening direction, so
    # with the jaws opening sideways (camera on top, wrist roll +90 deg: the pose used for every
    # grasp) the image is rotated 90 deg. The real XLeRobot wrist cameras show that pose upright
    # with both fingers at the bottom centre (checked on the robot 2026-12-15): roll the sim
    # cameras -90 deg about their optical axis (camera x) to match.
    WRIST_CAMERAS = ("fetch_right_arm_camera", "fetch_left_arm_camera")
    WRIST_CAMERA_ROLL_DEG = -90.0

    @property
    def _sensor_configs(self):
        cfgs = super()._sensor_configs
        h = np.radians(self.WRIST_CAMERA_ROLL_DEG) / 2
        for c in cfgs:
            if c.uid in self.WRIST_CAMERAS:
                c.pose = Pose.create_from_pq([0.0, 0.0, 0.0], [np.cos(h), np.sin(h), 0.0, 0.0])
        return cfgs
