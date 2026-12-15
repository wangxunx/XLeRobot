"""Swap the stock (SO-100) arms of the ManiSkill XLeRobot URDF for official SO-101 arms.

XLeRobot 0.4.0 is built from SO-101 arms (docs/en/source/hardware/getting_started/assemble*.md).
The ManiSkill ``xlerobot`` asset uses SO-100 arm geometry: same upper/lower arm lengths, but the
shoulder (pan -> lift) and wrist-roll offsets differ by ~4 cm / ~1.8 cm. This module replaces, per arm,
the links Base .. Wrist_Pitch_Roll and the joints arm_base_joint .. Wrist_Roll with the official
TheRobotStudio SO-ARM100 ``Simulation/SO101/so101_new_calib.urdf`` chain (meshes in
assets/so101_official, Apache-2.0), keeping the stock link / joint names so the rest of the code is
unchanged. Joint zeros follow so101_new_calib = LeRobot's calibration mid-range (upper arm vertical,
forearm horizontal forward).

The gripper subtree (Fixed_Jaw, Moving_Jaw, tips, wrist cameras) is kept: the stock Fixed_Jaw frame
equals the official gripper_link up to an axis swap (robot.T_FIXEDJAW_GRIPPERLINK, ICP 0.6 mm), so the
wrist-roll joint is re-expressed in the Fixed_Jaw frame (pure rotation, axis z_gl -> +y_fj).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

OFFICIAL_DIR = Path(__file__).resolve().parent / "assets/so101_official"
LINKS = {"base_link": "Base", "shoulder_link": "Rotation_Pitch", "upper_arm_link": "Upper_Arm",
         "lower_arm_link": "Lower_Arm", "wrist_link": "Wrist_Pitch_Roll"}
JOINTS = {"shoulder_pan": "Rotation", "shoulder_lift": "Pitch", "elbow_flex": "Elbow",
          "wrist_flex": "Wrist_Pitch", "wrist_roll": "Wrist_Roll"}
STOCK_LINKS = ["Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll"]
STOCK_JOINTS = ["arm_base_joint", "Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
BASE_BOTTOM_Z = -0.0024  # lowest point of base_so101_v2.stl in the official base_link frame
PAN_AXIS_XY = (0.0388353, 0.0)  # shoulder_pan axis (vertical) in the official base_link frame


def _tf(xyz, rpy):
    from transforms3d.euler import euler2mat

    t = np.eye(4)
    t[:3, :3] = euler2mat(*rpy, "sxyz")
    t[:3, 3] = xyz
    return t


def _rpy(t):
    from transforms3d.euler import mat2euler

    return mat2euler(t[:3, :3], "sxyz")


def _origin(t):
    return 'xyz="{:.6g} {:.6g} {:.6g}" rpy="{:.6g} {:.6g} {:.6g}"'.format(*t[:3, 3], *_rpy(t))


# The real XLeRobot arms wear black fabric sleeves from the shoulder to the wrist.
SLEEVE_LINKS = ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link")
SLEEVE_RGBA = "0.05 0.05 0.05 1"


def arm_xml(suffix: str, pan_axis_xyz, parent: str, t_fj_gl: np.ndarray, mesh_dir: str = "meshes_so101",
            materials: dict | None = None, sleeves: bool = True) -> str:
    """Links + joints of one SO-101 arm (suffix '' or '_2'), mounted with the base bottom at
    pan_axis_xyz[2] and the (vertical) pan axis at pan_axis_xyz[:2], arm forward = parent +x."""
    src = (OFFICIAL_DIR / "so101_new_calib.urdf").read_text()
    materials = materials or {}
    out = []
    for m in re.finditer(r'<link name="([^"]+)">(.*?)</link>', src, re.S):
        name, body = m.groups()
        if name not in LINKS:
            continue
        body = body.replace('filename="assets/', f'filename="{mesh_dir}/')
        if sleeves and name in SLEEVE_LINKS:
            body = re.sub(r'<material name="([^"]+)"\s*/>', f'<material name="sleeve"><color rgba="{SLEEVE_RGBA}"/></material>', body)
        else:
            body = re.sub(r'<material name="([^"]+)"\s*/>', lambda mm: f'<material name="{materials.get(mm.group(1), mm.group(1))}"/>', body)
        out.append(f'<link name="{LINKS[name]}{suffix}">{body}</link>')
    px, py, pz = pan_axis_xyz
    mount = _tf((px - PAN_AXIS_XY[0], py - PAN_AXIS_XY[1], pz - BASE_BOTTOM_Z), (0, 0, 0))
    out.append(f'<joint name="arm_base_joint{suffix}" type="fixed"><origin {_origin(mount)}/>'
               f'<parent link="{parent}"/><child link="Base{suffix}"/></joint>')
    t_gl_fj = np.linalg.inv(t_fj_gl)
    for m in re.finditer(r'<joint name="([^"]+)" type="revolute">(.*?)</joint>', src, re.S):
        name, body = m.groups()
        if name not in JOINTS:
            continue
        o = re.search(r'<origin xyz="([^"]+)" rpy="([^"]+)"', body)
        t = _tf([float(v) for v in o.group(1).split()], [float(v) for v in o.group(2).split()])
        par = LINKS[re.search(r'<parent link="([^"]+)"', body).group(1)] + suffix
        lim = re.search(r'<limit[^>]*/>', body).group(0)
        if name == "wrist_roll":  # child = stock Fixed_Jaw frame
            t = t @ t_gl_fj
            axis = t_fj_gl[:3, :3] @ np.array([0, 0, 1.0])
            child = f"Fixed_Jaw{suffix}"
        else:
            axis = np.array([0, 0, 1.0])
            child = LINKS[re.search(r'<child link="([^"]+)"', body).group(1)] + suffix
        out.append(f'<joint name="{JOINTS[name]}{suffix}" type="revolute"><origin {_origin(t)}/>'
                   f'<parent link="{par}"/><child link="{child}"/>'
                   f'<axis xyz="{axis[0]:.6g} {axis[1]:.6g} {axis[2]:.6g}"/>{lim}</joint>')
    return "\n".join(out)


def replace_arms(urdf: str, pan_axes: dict, t_fj_gl: np.ndarray, materials: dict | None = None) -> str:
    """pan_axes: {"": (x, y, base_bottom_z), "_2": (...)} in the robot base_link frame."""
    # The new arm goes where the stock Base link was: SAPIEN orders the active joints by their
    # position in the file, and kitchen_env.QPOS_NAMES relies on the stock order.
    for s, xyz in pan_axes.items():
        marker = f"<!--SO101_ARM{s}-->"
        urdf, n = re.subn(rf'<link name="Base{s}">.*?</link>', marker, urdf, flags=re.S)
        assert n == 1, "Base" + s
        for ln in STOCK_LINKS[1:]:
            urdf, n = re.subn(rf'<link name="{ln}{s}">.*?</link>', "", urdf, flags=re.S)
            assert n == 1, ln + s
        for jn in STOCK_JOINTS:
            urdf, n = re.subn(rf'<joint name="{jn}{s}"[^>]*>.*?</joint>', "", urdf, flags=re.S)
            assert n == 1, jn + s
        urdf = urdf.replace(marker, arm_xml(s, xyz, "base_link", t_fj_gl, materials=materials))
    return urdf
