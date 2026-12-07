"""Small geometry helpers used by the kitchen envs (CPU sim backend only)."""

from __future__ import annotations

import numpy as np
import sapien
import sapien.physx as physx


def cpu_system(env) -> physx.PhysxCpuSystem:
    px = env.unwrapped.scene.px
    assert isinstance(px, physx.PhysxCpuSystem), "xlerobot_kitchen requires sim_backend='cpu'"
    return px


def raycast(env, origin, direction, distance: float):
    """Closest hit as (distance, entity_name) or None."""
    d = np.asarray(direction, dtype=np.float32)
    d = d / np.linalg.norm(d)
    hit = cpu_system(env).raycast(np.asarray(origin, dtype=np.float32), d, float(distance))
    if hit is None:
        return None
    ent = hit.component.entity if hit.component is not None else None
    return float(hit.distance), (ent.name if ent is not None else "")


def yaw_of(q_wxyz) -> float:
    w, x, y, z = q_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _shape_points(shape) -> np.ndarray | None:
    if isinstance(shape, (physx.PhysxCollisionShapeConvexMesh, physx.PhysxCollisionShapeTriangleMesh)):
        return np.asarray(shape.vertices) * np.asarray(shape.scale)
    if isinstance(shape, physx.PhysxCollisionShapeBox):
        h = np.asarray(shape.half_size)
        return np.array([[a, b, c] for a in (-h[0], h[0]) for b in (-h[1], h[1]) for c in (-h[2], h[2])])
    if isinstance(shape, physx.PhysxCollisionShapeSphere):
        r = shape.radius
        return np.array([[a, b, c] for a in (-r, r) for b in (-r, r) for c in (-r, r)])
    if isinstance(shape, physx.PhysxCollisionShapeCapsule):
        r, h = shape.radius, shape.half_length
        return np.array([[a, b, c] for a in (-h - r, h + r) for b in (-r, r) for c in (-r, r)])
    if isinstance(shape, physx.PhysxCollisionShapeCylinder):
        r, h = shape.radius, shape.half_length
        return np.array([[a, b, c] for a in (-h, h) for b in (-r, r) for c in (-r, r)])
    return None


def actor_local_aabb(actor) -> tuple[np.ndarray, np.ndarray]:
    """AABB of an actor's collision shapes in the actor frame (first sub-scene)."""
    ent: sapien.Entity = actor._objs[0]
    body = ent.find_component_by_type(physx.PhysxRigidBaseComponent)
    pts = []
    for sh in body.get_collision_shapes():
        p = _shape_points(sh)
        if p is None:
            continue
        T = sh.local_pose.to_transformation_matrix()
        pts.append(p @ T[:3, :3].T + T[:3, 3])
    pts = np.concatenate(pts)
    return pts.min(0), pts.max(0)
