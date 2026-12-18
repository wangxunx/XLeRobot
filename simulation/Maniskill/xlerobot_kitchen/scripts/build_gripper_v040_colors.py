"""Split the v040 gripper visuals by colour, as on the real XLeRobot 0.4.0 gripper:

  jaw bodies (printed fixed / moving jaw)                       black
  fin-ray finger ribs                                           white
  fin-ray finger skins (gripping face + curved back, textured)  black

Input: assets/gripper_v040/{fixed,moving}_jaw_v040.stl (body + finger, see build_gripper_v040.py).
Output: assets/gripper_v040/{fixed,moving}_{body,finger_white,finger_black}_v040.stl (same link frames), and
convex hulls used as extra collisions by the fin-ray agent: {fixed,moving}_body_v040_hull.stl and
wrist_camera_v040_hull.stl (the wrist camera and the printed jaw bodies were visual-only / larger than the
stock collisions, so the two grippers could pass through each other's camera at the handover).
The finger is the second-largest connected component. Its skins are the inner and outer envelope along
the closing axis (local x): per 1 mm slice along the finger (local y), faces within SKIN_TOL of the
slice's min-x or max-x surface and not facing sideways (the flat sides, normal along local z, show the
ribs). (The gripping skin is concave in the relaxed CAD pose, so a convex-hull test misses it.)

  ~/project/xle_kitchen_env/venv/bin/python build_gripper_v040_colors.py
"""

from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parents[1] / "assets/gripper_v040"
SKIN_TOL = 0.0015  # m from the slice envelope
SIDE_NZ = 0.6  # |normal z| above this = flat finger side (ribs visible), not skin
SKIN_NX = 0.3  # skin faces point out of the finger along the closing axis


def split(name: str):
    m = trimesh.load(OUT / f"{name}_jaw_v040.stl", force="mesh")
    comps = sorted(m.split(only_watertight=False), key=lambda c: -len(c.faces))
    finger = comps[1]
    body = trimesh.util.concatenate([comps[0]] + comps[2:])
    cent, V = finger.triangles_center, finger.vertices
    edges = np.arange(V[:, 1].min(), V[:, 1].max() + 0.001, 0.001)
    vb = np.clip(np.digitize(V[:, 1], edges) - 1, 0, len(edges) - 2)
    lo = np.full(len(edges) - 1, np.inf)
    hi = np.full(len(edges) - 1, -np.inf)
    np.minimum.at(lo, vb, V[:, 0])
    np.maximum.at(hi, vb, V[:, 0])
    cb = np.clip(np.digitize(cent[:, 1], edges) - 1, 0, len(edges) - 2)
    n = finger.face_normals
    inner = (cent[:, 0] - lo[cb] < SKIN_TOL) & (n[:, 0] < -SKIN_NX)  # facing out of the envelope only:
    outer = (hi[cb] - cent[:, 0] < SKIN_TOL) & (n[:, 0] > SKIN_NX)   # rib ends touching the skins stay white
    skin = (inner | outer) & (np.abs(n[:, 2]) < SIDE_NZ)
    black = finger.submesh([np.where(skin)[0]], append=True)
    white = finger.submesh([np.where(~skin)[0]], append=True)
    body.export(OUT / f"{name}_body_v040.stl")
    white.export(OUT / f"{name}_finger_white_v040.stl")
    black.export(OUT / f"{name}_finger_black_v040.stl")
    print(f"{name}: body {len(body.faces)} faces, finger ribs {len(white.faces)}, finger skins {len(black.faces)}")


def hulls():
    for name in ("fixed_body", "moving_body", "wrist_camera"):
        m = trimesh.load(OUT / f"{name}_v040.stl", force="mesh")
        h = m.convex_hull
        h.export(OUT / f"{name}_v040_hull.stl")
        print(f"{name} hull: {len(h.faces)} faces, {h.volume * 1e6:.1f} cm3")


if __name__ == "__main__":
    for n in ("fixed", "moving"):
        split(n)
    hulls()
