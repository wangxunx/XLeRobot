"""Numerical IK for one XLeRobot arm (5 DoF + jaw), via SAPIEN's Pinocchio model.

Gripper frame facts (``Fixed_Jaw`` link, measured from the URDF at zero qpos):
  * local -y is the approach direction (finger tip is ~0.097 m along -y)
  * local -x is the jaw opening direction (moving jaw swings towards -x)
A 5-DoF arm can only realise approach directions inside its vertical arm plane (the plane
through the pan axis and the target). ``grasp_rotation`` builds such an orientation: approach
tilted down by ``pitch`` (90 deg = top-down) towards the target, closing axis horizontal and
perpendicular to the arm plane (rolled by ``roll`` about the approach axis).
At a 0.92 m counter top-down grasps are mostly out of reach for XLeRobot, so
``ArmIK.solve_grasp`` tries pitches from steep to shallow and keeps the steepest feasible one.
"""

from __future__ import annotations

import numpy as np
import sapien
from transforms3d.quaternions import mat2quat

from .kitchen_env import ARM1, ARM2, QPOS_NAMES

# Tool-centre point in the Fixed_Jaw frame: between the pads, 8 cm along the approach axis.
TCP_LOCAL = sapien.Pose([-0.012, -0.080, 0.0])
FIXED_PAD_X = 0.008  # local x of the fixed finger's inner face (measured from collision shapes)


# Grasp depth rule (see experts/scripted_pnp.py for the sweep): fixed depth for bread/fruit,
# width-based for tall cups.
DEFAULT_DEPTH = 0.082
DEPTH_AUTO_CATEGORIES = ("mug", "coffee_cup", "cup", "milk")
PALM_CLEAR_Y = -0.05  # with the jaw fully open (1.7 rad) the moving jaw is out of the way beyond this depth
FINGER_TIP_Y = -0.106


def tcp_for_width(width: float, margin: float = 0.004, depth: float | None = None) -> sapien.Pose:
    """TCP for grasping an object of ``width`` (along the closing axis) centred on the TCP.

    x: the fixed pad must sit width/2 + margin away from the object centre.
    y: the object must sit deep enough along the approach axis that its near side clears the
       (retracted) moving jaw, but not beyond the finger tips.
    """
    if depth is None:
        depth = float(np.clip(-PALM_CLEAR_Y + width / 2 + margin, 0.075, 0.095))
    return sapien.Pose([FIXED_PAD_X - width / 2 - margin, -depth, 0.0])

ARMS = {
    "right": dict(link="Fixed_Jaw", joints=ARM1, jaw="Jaw", shoulder="Rotation_Pitch"),
    "left": dict(link="Fixed_Jaw_2", joints=ARM2, jaw="Jaw_2", shoulder="Rotation_Pitch_2"),
}
PITCHES_DEG = (80, 70, 60, 50, 40, 30, 20, 10)


def top_down_rotation(yaw: float) -> np.ndarray:
    """Fixed_Jaw orientation with approach (-y) pointing down and closing axis (x) at ``yaw``."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, 1.0])
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def grasp_rotation(horiz_dir, pitch: float, roll: float = 0.0) -> np.ndarray:
    """Fixed_Jaw orientation: approach (-y) = horizontal ``horiz_dir`` tilted down by ``pitch``."""
    h = np.array([horiz_dir[0], horiz_dir[1], 0.0])
    h /= np.linalg.norm(h)
    a = np.cos(pitch) * h + np.array([0, 0, -np.sin(pitch)])  # approach
    c = np.array([-h[1], h[0], 0.0])  # closing axis, horizontal, normal to arm plane
    if roll:
        c = np.cos(roll) * c + np.sin(roll) * np.cross(a, c)
    y = -a
    z = np.cross(c, y)
    return np.stack([c, y, z], axis=1)


def tool_pose(pos, rot: np.ndarray, tcp_local: sapien.Pose = TCP_LOCAL) -> sapien.Pose:
    """Fixed_Jaw world pose that puts the TCP at ``pos`` with orientation ``rot``."""
    return sapien.Pose(np.asarray(pos, dtype=np.float64), mat2quat(rot)) * tcp_local.inv()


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
        self.shoulder_idx = next(i for i, l in enumerate(links) if l.entity.name == spec["shoulder"])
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

    def tcp(self, qpos, tcp_local: sapien.Pose = TCP_LOCAL) -> np.ndarray:
        return (self.fk(qpos) * tcp_local).p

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

    def shoulder_xy(self, qpos) -> np.ndarray:
        self.pm.compute_forward_kinematics(np.asarray(qpos, dtype=np.float64))
        return (self.root_pose() * self.pm.get_link_pose(self.shoulder_idx)).p[:2]

    def _plane_dir(self, tcp_pos, q_init, tcp_local):
        d = np.asarray(tcp_pos[:2]) - self.shoulder_xy(q_init)
        # The TCP sits tcp_local.x off the Fixed_Jaw origin along the closing axis, i.e. out of
        # the arm plane when the closing axis is horizontal. Rotate the plane direction so the
        # wrist stays in-plane: with c = rot90(h), d . c = tcp_local.x  =>  sin(th) = -x / |d|.
        th = np.arcsin(np.clip(-tcp_local.p[0] / max(np.linalg.norm(d), 1e-6), -1, 1))
        return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ d

    def solve_grasp(self, tcp_pos, q_init, pitches_deg=PITCHES_DEG, roll=0.0, restarts=3, rng=None,
                    tcp_local: sapien.Pose = TCP_LOCAL):
        """Steepest feasible in-plane grasp at ``tcp_pos``.

        Returns (qpos, pitch_deg, approach_dir) or (None, None, None).
        """
        h = self._plane_dir(tcp_pos, q_init, tcp_local)
        for pd in pitches_deg:
            rot = grasp_rotation(h, np.deg2rad(pd), roll)
            q, ok, _ = self.solve(tool_pose(tcp_pos, rot, tcp_local), q_init, restarts=restarts, rng=rng)
            if ok:
                return q, pd, -rot[:, 1]
        return None, None, None

    def plan_grasp(self, tcp_pos, q_init, back=0.06, pitches_deg=PITCHES_DEG, roll=0.0, rng=None,
                   tcp_local: sapien.Pose = TCP_LOCAL):
        """Steepest pitch for which both the grasp and a pre-grasp ``back`` m up the approach
        line are feasible (the steepest grasp alone often sits on a joint limit).

        Returns dict(q_pre, q_grasp, pitch, approach) or None.
        """
        for pd in pitches_deg:
            qg, _, appr = self.solve_grasp(tcp_pos, q_init, pitches_deg=(pd,), roll=roll, rng=rng, tcp_local=tcp_local)
            if qg is None:
                continue
            qp = self.solve_line(tcp_pos, appr, pd, qg, back=back, roll=roll, rng=rng, tcp_local=tcp_local)
            if qp is not None:
                return dict(q_pre=qp, q_grasp=qg, pitch=pd, approach=appr)
        return None

    def solve_line(self, tcp_pos, approach, pitch_deg, q_init, back: float, roll=0.0, restarts=3, rng=None,
                   tcp_local: sapien.Pose = TCP_LOCAL):
        """Same orientation as a grasp at ``tcp_pos``, but backed off ``back`` m along the approach."""
        h = self._plane_dir(tcp_pos, q_init, tcp_local)
        rot = grasp_rotation(h, np.deg2rad(pitch_deg), roll)
        pos = np.asarray(tcp_pos, dtype=np.float64) - back * np.asarray(approach)
        q, ok, _ = self.solve(tool_pose(pos, rot, tcp_local), q_init, restarts=restarts, rng=rng)
        return q if ok else None

    def _err(self, q, target_world):
        cur = self.fk(q)
        dp = float(np.linalg.norm(cur.p - target_world.p))
        dq = abs(float(np.dot(cur.q, target_world.q)))
        return dp, float(2 * np.arccos(min(1.0, dq)))


def tcp_for_object(category: str, width: float, margin: float = 0.004, depth: float | None = DEFAULT_DEPTH,
                   auto_for: tuple = DEPTH_AUTO_CATEGORIES) -> sapien.Pose:
    """TCP used for grasping a given object (shared by the env's reachability checks and the expert)."""
    return tcp_for_width(width, margin, None if category in auto_for else depth)


def grasp_height_for(category: str, height: float) -> float:
    """TCP height above the support surface for grasping an object of ``height``.

    Grasp-only sweeps (60 seeds): cups lift 63 % at min(0.6 h, 4.5 cm) and 85 % at
    min(0.8 h, 8.5 cm) - a high grasp keeps tall cups from tipping out of the rotary jaw.
    """
    if category in DEPTH_AUTO_CATEGORIES:
        return min(0.8 * height, 0.085)
    return min(0.6 * height, 0.045)
