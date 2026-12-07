"""Numerical IK for one XLeRobot arm (5 DoF + jaw), via SAPIEN's Pinocchio model.

Gripper frame facts (``Fixed_Jaw`` link, measured from the URDF at zero qpos):
  * local -y is the approach direction (finger tip is ~0.097 m along -y)
  * local -x is the jaw opening direction (moving jaw swings towards -x)
A 5-DoF arm can reach any *top-down* grasp: pan selects the arm plane, pitch/elbow/
wrist-pitch place the tool in that plane with a vertical approach, wrist-roll sets yaw.
"""

from __future__ import annotations

import numpy as np
import sapien
from transforms3d.quaternions import mat2quat

from .kitchen_env import ARM1, ARM2, QPOS_NAMES

# Tool-centre point in the Fixed_Jaw frame: between the pads, 8 cm along the approach axis.
TCP_LOCAL = sapien.Pose([-0.012, -0.080, 0.0])

ARMS = {
    "right": dict(link="Fixed_Jaw", joints=ARM1, jaw="Jaw"),
    "left": dict(link="Fixed_Jaw_2", joints=ARM2, jaw="Jaw_2"),
}


def top_down_rotation(yaw: float) -> np.ndarray:
    """Fixed_Jaw orientation with approach (-y) pointing down and closing axis (x) at ``yaw``."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, 1.0])
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def tcp_target(pos, yaw: float) -> sapien.Pose:
    """World pose of the Fixed_Jaw link that puts the TCP at ``pos`` with a top-down grasp."""
    tcp = sapien.Pose(np.asarray(pos, dtype=np.float64), mat2quat(top_down_rotation(yaw)))
    return tcp * TCP_LOCAL.inv()


class ArmIK:
    def __init__(self, env, arm: str):
        self.env = env.unwrapped
        spec = ARMS[arm]
        self.arm = arm
        art = self.env.agent.robot._objs[0]
        self.art = art
        self.pm = art.create_pinocchio_model()
        links = art.get_links()
        self.link_idx = next(i for i, l in enumerate(links) if l.entity.name == spec["link"])
        self.qidx = np.array([QPOS_NAMES.index(n) for n in spec["joints"]])
        self.jaw_idx = QPOS_NAMES.index(spec["jaw"])
        self.mask = np.zeros(len(QPOS_NAMES), dtype=np.int32)
        self.mask[self.qidx] = 1
        lim = np.array([j.get_limits()[0] for j in art.get_active_joints()])
        self.lo, self.hi = lim[self.qidx, 0], lim[self.qidx, 1]

    def root_pose(self) -> sapien.Pose:
        return self.art.get_root_pose()

    def fk(self, qpos) -> sapien.Pose:
        """World pose of the Fixed_Jaw link for full qpos."""
        self.pm.compute_forward_kinematics(np.asarray(qpos, dtype=np.float64))
        return self.root_pose() * self.pm.get_link_pose(self.link_idx)

    def tcp(self, qpos) -> np.ndarray:
        return (self.fk(qpos) * TCP_LOCAL).p

    def solve(self, target_world: sapien.Pose, q_init, restarts: int = 4, tol=(0.005, 0.05), rng=None):
        """IK for the Fixed_Jaw link. Returns (full qpos, ok, (pos_err, rot_err))."""
        rng = rng or np.random.default_rng(0)
        target_root = self.root_pose().inv() * target_world
        q0 = np.asarray(q_init, dtype=np.float64).copy()
        best = (None, False, (np.inf, np.inf))
        for k in range(restarts + 1):
            seed = q0.copy()
            if k > 0:
                seed[self.qidx] = rng.uniform(self.lo, self.hi)
            q, _, _ = self.pm.compute_inverse_kinematics(
                self.link_idx, target_root, initial_qpos=seed, active_qmask=self.mask,
                eps=1e-5, max_iterations=300, dt=0.1, damp=1e-4,
            )
            q = np.asarray(q)
            q[self.qidx] = np.clip(q[self.qidx], self.lo, self.hi)
            err = self._err(q, target_world)
            if err[0] < best[2][0] or (best[0] is None):
                best = (q, err[0] < tol[0] and err[1] < tol[1], err)
            if best[1]:
                break
        return best

    def _err(self, q, target_world):
        cur = self.fk(q)
        dp = float(np.linalg.norm(cur.p - target_world.p))
        dq = abs(float(np.dot(cur.q, target_world.q)))
        return dp, float(2 * np.arccos(min(1.0, dq)))
