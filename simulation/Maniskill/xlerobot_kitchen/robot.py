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
import shutil
from pathlib import Path

from mani_skill import ASSET_DIR
from mani_skill.agents.registration import register_agent
from mani_skill.agents.robots.xlerobot.xlerobot import Xlerobot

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
    if not urdf.exists() or urdf.read_text() != src:
        urdf.write_text(src)
    shutil.copyfile(STOCK_DIR / "xlerobot.srdf", out_dir / "xlerobot_front.srdf")
    meshes = out_dir / "meshes"
    if not meshes.exists():
        os.symlink(STOCK_DIR / "meshes", meshes)
    return str(urdf)


@register_agent(asset_download_ids=["xlerobot"])
class XlerobotFront(Xlerobot):
    uid = "xlerobot_front"
    urdf_path = build_front_urdf() if (STOCK_DIR / "xlerobot.urdf").exists() else ""
