"""Office task objects, built at their measured real sizes.

Real objects (measured 2026-12-17): glue stick  cylinder D 2.3 x 9.5 cm (stands upright)
                                     whiteboard marker  D 1.5 x 14.5 cm (lies flat)
                                     whiteboard eraser  11 x 5 x 3.5 cm
                                     pen cup  cylinder D 8 x 11 cm
                                     storage box  20 x 15 x 5 cm (IKEA box the user will buy, 2026-12-18)
                                     toy bread  (RoboCasa bread models, kitchen size limits)

Appearance comes from RoboTwin 2.0 object models (MIT, copied to XLE_OFFICE_ROBOTWIN) scaled to the
real size, or is procedural (pen cup: every RoboTwin pen cup has pens modelled into the same mesh;
glue stick: RoboTwin has one stick, the other "glue" models are bottles). Collision is always a few
primitives (boxes / cylinders): container hulls from meshes launched objects in the kitchen pipeline.

Every object's local frame: origin at the bottom centre, z up, long axis along x. ``TaskObject.lo/hi``
are taken from the collision shapes (geometry.actor_local_aabb), as in the kitchen tasks.
"""

from __future__ import annotations

import glob
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import sapien
import sapien.physx as physx
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat

from xlerobot_kitchen.geometry import actor_local_aabb
from xlerobot_kitchen.tasks.base_pnp import MASS as KITCHEN_MASS, TaskObject, mjcf_size, set_mass

ROBOTWIN = Path(os.environ.get("XLE_OFFICE_ROBOTWIN", "~/project/xle_office_assets/robotwin_objects")).expanduser()
PARK_Z = -5.0

# Real sizes (m), local (x = length, y = width, z = height)
SIZE = {
    "glue_stick": (0.023, 0.023, 0.095),
    "marker": (0.145, 0.015, 0.015),
    "eraser": (0.110, 0.050, 0.035),
    "pen_cup": (0.080, 0.080, 0.110),
    "storage_box": (0.200, 0.150, 0.050),
}
# Simulated masses (kg). Real: marker ~12 g, glue stick ~20 g, eraser ~40 g. Very light bodies squeezed
# by the 2.8 N*m jaw get squirted out by the contact solver (kitchen: 14 g bread rolls), so keep >= 40 g.
MASS = {"glue_stick": 0.04, "marker": 0.04, "eraser": 0.05, "bread": KITCHEN_MASS["bread"],
        "pen_cup": 0.40, "storage_box": 0.30}
# Pen cups are bottom-heavy (thick base, pens inside). With 150 g and the centre of mass at mid-height the
# dropped glue stick (1.3 m/s) tipped the cup > 15 deg in every successful episode.
PEN_CUP_COM_Z = 0.02
FRICTION = physx.PhysxMaterial(1.0, 1.0, 0.0)
CONTAINER_FRICTION = physx.PhysxMaterial(0.8, 0.8, 0.0)

# raw RoboTwin glb axes (Y up) -> local object axes, as a rotation matrix (local = M @ raw)
RX90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # raw y (up) -> local z
CYCLIC = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)  # raw y (long axis of standing models) -> local x
ROBOTWIN_MODELS = {
    # category: (RoboTwin folder, raw->local rotation, collision kind)
    # a lying cylinder has no rolling resistance in PhysX: it rolled ~half a turn after every reset and
    # the planned grasp missed it; a square section (real markers have a clip and hardly roll) stays put
    "marker": ("058_markpen", CYCLIC, "box"),
    "eraser": ("117_whiteboard-eraser", RX90, "box"),
    "glue_stick": ("095_glue", RX90, "cylinder_z"),
    "storage_box": ("062_plasticbox", RX90, "open_box"),
}
PEN_CUP_COLOURS = [(0.12, 0.12, 0.13), (0.92, 0.92, 0.90), (0.20, 0.33, 0.55), (0.55, 0.15, 0.15),
                   (0.25, 0.45, 0.30), (0.75, 0.75, 0.78), (0.45, 0.32, 0.22)]
GLUE_CAP_COLOURS = [(0.10, 0.35, 0.80), (0.85, 0.15, 0.15), (0.95, 0.75, 0.10), (0.20, 0.60, 0.30), (0.55, 0.25, 0.65)]


# variants whose mesh does not fit the category after scaling (062_plasticbox/1 renders as a closed red block)
BAD_VARIANTS = {"storage_box": {1}}


def robotwin_variants(category: str) -> list[int]:
    folder = ROBOTWIN / ROBOTWIN_MODELS[category][0] / "visual"
    vs = sorted(int(Path(f).stem[4:]) for f in glob.glob(str(folder / "base*.glb")))
    return [v for v in vs if v not in BAD_VARIANTS.get(category, set())]


@lru_cache(maxsize=None)
def _raw_bounds(path: str) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    b = trimesh.load(path).bounds
    return np.asarray(b[0], float), np.asarray(b[1], float)


def _mat(rgb, rough=0.6, metal=0.0):
    return sapien.render.RenderMaterial(base_color=[*rgb, 1.0], roughness=rough, metallic=metal)


def _cyl_z(center):  # SAPIEN cylinders lie along local x; this pose stands one up
    return sapien.Pose(center, euler2quat(0, -np.pi / 2, 0))


def add_robotwin_visual(builder, category: str, variant: int, size) -> None:
    """RoboTwin model scaled (anisotropically) so its bounding box is ``size`` in the local frame."""
    folder, M, _ = ROBOTWIN_MODELS[category]
    path = str(ROBOTWIN / folder / "visual" / f"base{variant}.glb")
    lo, hi = _raw_bounds(path)
    ext_local = np.abs(M) @ (hi - lo)  # raw extents in local axes
    s_local = np.asarray(size, float) / ext_local
    s_raw = np.abs(M).T @ s_local
    c_raw = 0.5 * (lo + hi)
    p = -M @ (s_raw * c_raw) + np.array([0.0, 0.0, size[2] / 2])
    builder.add_visual_from_file(path, pose=sapien.Pose(p, mat2quat(M)), scale=s_raw.tolist())


def add_proxy_collision(builder, kind: str, size, wall=0.005):
    sx, sy, sz = size
    if kind == "box":
        builder.add_box_collision(sapien.Pose([0, 0, sz / 2]), half_size=[sx / 2, sy / 2, sz / 2], material=FRICTION)
    elif kind == "cylinder_x":
        builder.add_cylinder_collision(sapien.Pose([0, 0, sz / 2]), radius=min(sy, sz) / 2, half_length=sx / 2, material=FRICTION)
    elif kind == "cylinder_z":
        builder.add_cylinder_collision(_cyl_z([0, 0, sz / 2]), radius=min(sx, sy) / 2, half_length=sz / 2, material=FRICTION)
    elif kind == "open_box":  # floor + four walls, outer size = size
        m = CONTAINER_FRICTION
        builder.add_box_collision(sapien.Pose([0, 0, wall / 2]), half_size=[sx / 2, sy / 2, wall / 2], material=m)
        for sgn in (-1, 1):
            builder.add_box_collision(sapien.Pose([sgn * (sx - wall) / 2, 0, sz / 2]), half_size=[wall / 2, sy / 2, sz / 2], material=m)
            builder.add_box_collision(sapien.Pose([0, sgn * (sy - wall) / 2, sz / 2]), half_size=[sx / 2, wall / 2, sz / 2], material=m)
    else:
        raise ValueError(kind)


NOJIG_BEIGE = (0.86, 0.80, 0.69)  # IKEA NOJIG organiser, plastic/beige (the real storage box)
NOJIG_SHARE = 0.75  # episodes with the NOJIG look; the rest keep the RoboTwin plastic boxes


def add_open_box_visual(builder, size, wall, material) -> None:
    """Thin-walled open box (bottom + 4 walls), outer size ``size``, standing on z = 0."""
    sx, sy, sz = size
    builder.add_box_visual(sapien.Pose([0, 0, wall / 2]), half_size=[sx / 2, sy / 2, wall / 2], material=material)
    for sgn in (-1, 1):
        builder.add_box_visual(sapien.Pose([sgn * (sx - wall) / 2, 0, sz / 2]), half_size=[wall / 2, sy / 2, sz / 2], material=material)
        builder.add_box_visual(sapien.Pose([0, sgn * (sy - wall) / 2, sz / 2]), half_size=[sx / 2 - wall, wall / 2, sz / 2], material=material)


def add_tube(builder, radius, height, wall, bottom, n=24, material=None, visual=True, collision=True):
    """Open cylinder (pen cup): ``n`` wall boards + a bottom disc, outer radius ``radius``."""
    m = CONTAINER_FRICTION
    width = 2 * radius * np.tan(np.pi / n) * 1.02
    for i in range(n):
        a = 2 * np.pi * i / n
        pose = sapien.Pose([(radius - wall / 2) * np.cos(a), (radius - wall / 2) * np.sin(a), height / 2], euler2quat(0, 0, a))
        if collision:
            builder.add_box_collision(pose, half_size=[wall / 2, width / 2, height / 2], material=m)
        if visual:
            builder.add_box_visual(pose, half_size=[wall / 2, width / 2, height / 2], material=material)
    if collision:
        builder.add_cylinder_collision(_cyl_z([0, 0, bottom / 2]), radius=radius - wall / 2, half_length=bottom / 2, material=m)
    if visual:
        builder.add_cylinder_visual(_cyl_z([0, 0, bottom / 2]), radius=radius - wall / 2, half_length=bottom / 2, material=material)


def _finish(builder, scene, name, category, model, idx, kinematic=False):
    builder.initial_pose = sapien.Pose([0.0, 0.0, PARK_Z - idx])
    actor = builder.build_kinematic(name=name) if kinematic else builder.build(name=name)
    if not kinematic:
        set_mass(actor, MASS.get(category, 0.1))
    lo, hi = actor_local_aabb(actor)
    return TaskObject(name, category, model, actor, lo, hi)


def build_object(scene, name: str, category: str, rng: np.random.RandomState, idx: int = 0) -> TaskObject:
    """Build one object of ``category`` (variant / colour drawn from ``rng``) at the parking spot."""
    b = scene.create_actor_builder()
    if category in ("marker", "eraser", "storage_box"):
        v = int(rng.choice(robotwin_variants(category)))
        if category == "storage_box":
            # Most episodes show the real box: IKEA NOJIG 15x20x5 cm, beige. Drawn from a generator derived
            # from (not advancing) ``rng``, so every other random choice of the episode -- and of episodes
            # collected before this was added -- stays the same; only the looks change.
            looks = np.random.RandomState(int(rng.get_state()[1][:4].sum() % (2**31)))
            if looks.rand() < NOJIG_SHARE:
                size = SIZE[category]
                tone = np.clip(np.asarray(NOJIG_BEIGE) + looks.uniform(-0.03, 0.03, 3), 0, 1)
                add_open_box_visual(b, size, wall=0.002, material=_mat(tone, looks.uniform(0.45, 0.7)))
                add_proxy_collision(b, ROBOTWIN_MODELS[category][2], size)
                return _finish(b, scene, name, category, "procedural/nojig_beige", idx)
        size = SIZE[category]
        add_robotwin_visual(b, category, v, size)
        add_proxy_collision(b, ROBOTWIN_MODELS[category][2], size)
        return _finish(b, scene, name, category, f"robotwin/{ROBOTWIN_MODELS[category][0]}/{v}", idx)
    if category == "glue_stick":
        size = SIZE["glue_stick"]
        k = rng.randint(len(GLUE_CAP_COLOURS) + 1)
        if k == len(GLUE_CAP_COLOURS):  # the RoboTwin glue stick
            add_robotwin_visual(b, "glue_stick", 6, size)
            model = "robotwin/095_glue/6"
        else:  # procedural: white body with a coloured cap and base ring
            r, h = size[0] / 2, size[2]
            cap = GLUE_CAP_COLOURS[k]
            b.add_cylinder_visual(_cyl_z([0, 0, 0.004]), radius=r, half_length=0.004, material=_mat(cap, 0.5))
            b.add_cylinder_visual(_cyl_z([0, 0, 0.008 + (h - 0.033) / 2]), radius=r * 0.98, half_length=(h - 0.033) / 2,
                                  material=_mat((0.93, 0.93, 0.92), 0.4))
            b.add_cylinder_visual(_cyl_z([0, 0, h - 0.0125]), radius=r * 1.03, half_length=0.0125, material=_mat(cap, 0.35))
            model = f"procedural/glue_stick/{k}"
        add_proxy_collision(b, "cylinder_z", size)
        return _finish(b, scene, name, category, model, idx)
    if category == "pen_cup":
        sx, _, sz = SIZE["pen_cup"]
        k = rng.randint(len(PEN_CUP_COLOURS))
        add_tube(b, sx / 2, sz, wall=0.003, bottom=0.005, material=_mat(PEN_CUP_COLOURS[k], 0.5))
        obj = _finish(b, scene, name, category, f"procedural/pen_cup/{k}", idx)
        body = obj.actor._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent)
        body.set_cmass_local_pose(sapien.Pose([0.0, 0.0, PEN_CUP_COM_Z]))
        return obj
    if category == "bread":
        return build_bread(scene, name, rng, idx)
    raise ValueError(category)


BREAD_MAX_WIDTH = 0.07  # narrow side between the jaws (kitchen: 0.075 for one gripper)
BREAD_MIN_LENGTH = 0.09  # two grippers side by side need some length
BREAD_MIN_HEIGHT = 0.04  # RoboCasa "bread" includes 1.5 cm slices; the real toy breads are loaves


def build_bread(scene, name: str, rng: np.random.RandomState, idx: int) -> TaskObject:
    """RoboCasa bread (objaverse), shrunk if needed so the narrow side fits the jaws."""
    from mani_skill.utils.scene_builder.robocasa.objects.objects import MJCFObject
    from mani_skill import ASSET_DIR

    root = Path(ASSET_DIR) / "scene_datasets/robocasa_dataset/assets/objects/objaverse/bread"
    models = sorted(p for p in root.iterdir() if (p / "model.xml").exists())
    for _ in range(30):
        mdir = models[rng.randint(len(models))]
        obj = MJCFObject(scene, name=name, mjcf_path=str(mdir / "model.xml"), scale=1.0)
        sx, sy, sz = mjcf_size(obj)
        f = min(1.0, BREAD_MAX_WIDTH / min(sx, sy), 0.10 / sz)
        if max(sx, sy) * f < BREAD_MIN_LENGTH or sz * f < BREAD_MIN_HEIGHT:
            continue
        if f < 1.0:
            obj = MJCFObject(scene, name=name, mjcf_path=str(mdir / "model.xml"), scale=(f, f, f))
        obj.pos = np.array([0.0, 0.0, PARK_Z - idx])
        actor = obj.build(scene_idxs=[0]).actor
        set_mass(actor, MASS["bread"])
        lo, hi = actor_local_aabb(actor)
        return TaskObject(name, "bread", f"objaverse/bread/{mdir.name}", actor, lo, hi)
    raise RuntimeError("no bread model is long enough for a two-gripper handover")
