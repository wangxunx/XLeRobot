"""Audit every RoboCasa object model the kitchen tasks can spawn (picks, distractors, containers).

For each model, built through the same loader as the tasks (incl. the refquat patch in kitchen_env):
  * visual vs collision AABB in the actor frame (catches visual meshes rotated / offset against physics)
  * size of the collision AABB vs a plausible real-world range for the category (scale bugs)
  * upright check: the vertical extent should be the category's "height" axis (lying bananas are fine)
Prints a table of flagged models and writes a JSON report.

  python audit_objects.py --out /tmp/xle_object_audit.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# plausible collision-AABB ranges (m): (min, max) of the largest horizontal side and of the height
RANGES = {
    "apple": ((0.05, 0.11), (0.05, 0.11)), "orange": ((0.05, 0.11), (0.05, 0.11)), "peach": ((0.05, 0.10), (0.04, 0.10)),
    "pear": ((0.05, 0.11), (0.06, 0.14)), "lemon": ((0.05, 0.11), (0.04, 0.09)), "lime": ((0.04, 0.08), (0.03, 0.08)),
    "kiwi": ((0.04, 0.09), (0.03, 0.08)), "banana": ((0.12, 0.25), (0.02, 0.07)),
    "bread": ((0.06, 0.30), (0.03, 0.12)), "croissant": ((0.07, 0.20), (0.02, 0.08)),
    "mug": ((0.07, 0.15), (0.06, 0.13)), "cup": ((0.05, 0.12), (0.05, 0.16)), "coffee_cup": ((0.05, 0.12), (0.07, 0.18)),
    "plate": ((0.14, 0.32), (0.01, 0.06)), "bowl": ((0.10, 0.30), (0.03, 0.12)),
}


def visual_aabb(actor):
    import sapien

    ent = actor._objs[0]
    rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
    pts = []
    for sh in rb.render_shapes:
        T = sh.local_pose.to_transformation_matrix()
        scale = np.asarray(getattr(sh, "scale", [1, 1, 1]), dtype=float)
        for part in getattr(sh, "parts", []):
            v = np.asarray(part.vertices, dtype=float) * scale
            pts.append(v @ T[:3, :3].T + T[:3, 3])
    if not pts:
        return None, None
    pts = np.concatenate(pts)
    return pts.min(0), pts.max(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/xle_object_audit.json")
    ap.add_argument("--tol", type=float, default=0.01, help="visual/collision AABB mismatch tolerance (m)")
    args = ap.parse_args()
    import gymnasium as gym
    import xlerobot_kitchen  # noqa: F401
    from mani_skill.utils.scene_builder.robocasa.objects.objects import MJCFObject
    from xlerobot_kitchen.geometry import actor_local_aabb

    env = gym.make("XLeKitchen-PnPFruit-v1", sim_backend="cpu", obs_mode="none", render_backend="cpu")
    env.reset(seed=0)
    u = env.unwrapped
    root = os.path.expanduser("~/.maniskill/data/scene_datasets/robocasa_dataset/assets/objects/objaverse")
    rows = []
    k = 0
    for cat in RANGES:
        for xml in sorted(glob.glob(f"{root}/{cat}/*/model.xml")):
            try:
                kwargs, info = u.sample_object(xml, rng=np.random.RandomState(0))
                obj = MJCFObject(u.scene, name=f"audit{k}", **kwargs)
                obj.pos = np.array([50.0 + k, 0.0, 5.0])
                actor = obj.build(scene_idxs=[0]).actor
            except Exception as e:  # noqa: BLE001
                rows.append(dict(cat=cat, model=xml.split("/objaverse/")[1].rsplit("/", 1)[0], error=repr(e)[:200]))
                continue
            k += 1
            clo, chi = actor_local_aabb(actor)
            vlo, vhi = visual_aabb(actor)
            csz, vsz = chi - clo, (vhi - vlo) if vlo is not None else None
            mism = float(np.abs(np.r_[clo - vlo, chi - vhi]).max()) if vlo is not None else None
            (hmin, hmax), (zmin, zmax) = RANGES[cat]
            side, height = float(max(csz[0], csz[1])), float(csz[2])
            flags = []
            if mism is None or mism > args.tol:
                flags.append(f"visual/collision mismatch {mism if mism is None else round(mism * 1000)} mm")
            if not hmin <= side <= hmax:
                flags.append(f"side {side * 100:.1f} cm outside {hmin * 100:.0f}-{hmax * 100:.0f}")
            if not zmin <= height <= zmax:
                flags.append(f"height {height * 100:.1f} cm outside {zmin * 100:.0f}-{zmax * 100:.0f}")
            rows.append(dict(cat=cat, model=xml.split("/objaverse/")[1].rsplit("/", 1)[0], scale=kwargs.get("scale"),
                             collision_size=np.round(csz, 4).tolist(), visual_size=None if vsz is None else np.round(vsz, 4).tolist(),
                             mismatch_m=mism, flags=flags))
    json.dump(rows, open(args.out, "w"), indent=1)
    bad = [r for r in rows if r.get("flags") or r.get("error")]
    print(f"{len(rows)} models audited, {len(bad)} flagged")
    by = {}
    for r in rows:
        by.setdefault(r["cat"], [0, 0])[0] += 1
        if r.get("flags") or r.get("error"):
            by[r["cat"]][1] += 1
    print({c: f"{b}/{n} flagged" for c, (n, b) in by.items()})
    for r in bad:
        print(f"  {r['model']:34s} {r.get('error') or '; '.join(r['flags'])}  coll {r.get('collision_size')} vis {r.get('visual_size')}")


if __name__ == "__main__":
    main()
