"""Scripted bimanual handover expert for the XLeOffice-Handover* tasks.

Both arms are commanded every step (pd_joint_pos_dual_arm, absolute joint targets = the recorded
action). Segments move one or both arms along joint-space waypoints with a minimum-jerk profile;
speeds and pauses are randomised. Phases:

  giver:    ready -> hover -> grasp (top-down) -> close -> lift -> handover pose
  receiver: ready -> hover / pre-grasp at the handover -> grasp -> close
  giver:    open -> up -> ready                         (receiver holds)
  receiver: carry -> over the container -> (lower) -> open -> up -> ready

Flat objects (marker, eraser, bread; box task): both grippers top-down. The giver takes the object
near one end and turns it so its long axis points at the receiver (closing axes along robot x, the
grippers ~6+ cm apart along the object); the receiver takes the other end and sets the object into
the box with its long axis along the box.
Glue stick (cup task): the giver takes it top-down by the cap end and lifts it upright; the receiver
takes it near the bottom with an in-plane side grasp below the giver's finger tips, then lets it drop
into the pen cup from just above the rim.

The receiver's grasp and the release are planned from the object's actual pose once the giver holds it
still at the handover point (the object can slip / turn in the grasp).
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np
import sapien
from transforms3d.quaternions import quat2mat

from xlerobot_kitchen.experts.scripted_pnp import min_jerk
from xlerobot_kitchen.ik import FINGER_TIP_Y, tcp_for_width, tool_pose, top_down_rotation
from xlerobot_kitchen.kitchen_env import CONTROL_FREQ, QIDX

JAW = {"right": QIDX["Jaw"], "left": QIDX["Jaw_2"]}
FINRAY_TIP_Y = -0.110  # fixed fin-ray finger tip in the Fixed_Jaw frame (hull; stock rigid jaw: -0.106)


@dataclass
class HandoverConfig:
    max_joint_speed: float = 1.0  # rad/s at speed factor 1
    speed_range: tuple = (0.7, 1.2)
    min_segment_steps: int = 8
    pause_max: int = 5
    jaw_open: float = 1.7
    jaw_closed: float | None = None  # None: the agent's lower jaw limit (fin-ray agent: -0.26 rad)
    close_steps: int = 12
    open_steps: int = 10
    grip_settle_steps: int = 8
    observe_steps: int = 8
    hover_dz: float = 0.06
    lift_dz: float = 0.06
    tip_clear: float = 0.004  # finger tips above the desk when grasping flat objects
    end_margin: float = 0.022  # grasp point (TCP) from the object end, flat objects
    # TCP spacing along the object (gripper 4.8 cm thick + clearance; 6.2 cm left the eraser handover with
    # 3-8 mm between the grippers once their full collision hulls counted)
    min_gap: float = 0.074
    handover_x: tuple = (0.29, 0.33)  # robot frame, object centre
    handover_y: tuple = (-0.02, 0.02)
    handover_h: tuple = (0.06, 0.08)  # object bottom above the desk (flat objects)
    handover_axis_tol: float = 45.0  # deg: flat objects' long axis from the window centre at the handover
    # deg: window centre turned from robot y towards the robot. With both wrist cameras on the same side of
    # their grippers, the receiver's least-turning yaw points its camera away from the giver only when the
    # giver holds the rear end (right giver: heading -180..-105 deg)
    handover_axis_center: float = 0.0
    stick_top_grasp: float = 0.006  # giver TCP below the glue stick top
    # receiver TCP above the object bottom, tried in order: a third of the way up the 14.5 cm marker (grasped
    # 2.2 cm above its bottom it rotated ~28 deg in the fingers while carried, then leant on the pen cup rim)
    recv_heights: tuple = (0.045, 0.035, 0.055, 0.025)
    # upright handovers: object centre (robot frame) / bottom above the desk. Under the real joint limits the
    # receiver's side grasp is level enough to keep the object's upper part off its palm only further out
    upright_handover_x: tuple = (0.36, 0.42)
    upright_handover_y: tuple = (-0.04, 0.02)
    upright_handover_h: tuple = (0.06, 0.12)
    stick_pitches: tuple = (90, 85, 80, 75, 70, 65, 60, 55)  # giver grasp of the cap end
    stick_jaw_open: float = 1.0  # receiver: a thin stick needs little opening; the wide swing knocked it over
    marker_top_grasp: float = 0.02  # giver TCP from the marker end it holds (that end ends up on top)
    marker_hang_pitches: tuple = (0, 5, 10, 15, 20)  # giver pitch at the handover: 0 = marker exactly upright
    marker_swing_speed: float = 0.4
    marker_max_tilt: float = 25.0  # deg from vertical at the handover
    # upright handover receiver wrist roll candidates (40 deg: the tilted jaws no longer closed on the stick)
    recv_rolls: tuple = (0.0, 0.35, -0.35, 0.5, -0.5)
    predict_margin: float = 0.004  # extra clearance when the giver picks its roll from an FK prediction
    release_open_clear: float = 0.004  # giver's opening moving jaw to the receiver's gripper
    target_clear: float = 0.006  # receiver's gripper to the container (approach, release)
    self_clear: float = 0.006  # gripper / wrist camera to its own arm and the robot body
    roll_limit_margin: float = 15.0  # deg: giver grasps keep the wrist roll this far from its joint limits
    # upright release over the storage box: may let go up to this high above the rim (the 5 cm box is too low
    # for the receiver to reach down to under the real joint limits; it is wide, the object topples inside)
    box_release_max_drop: float = 0.08
    # over the pen cup (8 cm across, marker 1.5 cm): an upright marker still drops straight in from 3 cm
    cup_release_max_drop: float = 0.03
    box_wall: float = 0.008  # storage box: wall + margin inside its outer footprint for the released object
    obj_clear: float = 0.004  # receiver's open jaw to the object at the grasp pose
    close_clear: float = 0.002  # giver's closing jaw to the object / receiver after backing off
    recv_clear: float = 0.008  # receiver wrist camera / fixed jaw to the giver's gripper hulls
    stick_giver_rolls: tuple = (0.0, 0.4, -0.4, 0.8, -0.8)
    stick_giver_depth: float = 0.095  # giver TCP along the approach (larger: holds the cap with the finger tips)
    stick_giver_jaw: float = 0.08  # giver jaw angle holding the glue stick (for the FK clearance prediction)
    camera_clear: float = 0.01  # receiver camera above the desk / container rim
    stick_release_clear: float = 0.006  # stick bottom above the cup rim at release (a longer drop bounced it out)
    stick_recv_margin: float = 0.012  # receiver: fixed pad 12 mm from the stick (4 mm: arm tracking error knocked it)
    recv_pitches: tuple = (10, 15, 5, 20, 0, 25, 30, 35)  # level first: keeps a tall object off the palm
    release_clear: float = 0.015  # object bottom above the box rim at release
    # fixed pad to object side while the receiver comes down: with 4 mm it brushed the eraser (held at its
    # other end by the giver) and turned it ~36 deg out of the planned grasp (left giver: 0/16)
    recv_margin: float = 0.010
    recv_depth: float = 0.090  # receiver TCP depth (flat objects); fin-ray sweep on 24 box seeds: 0.072 5, 0.077 8, 0.082 7, 0.090 10
    pos_noise: float = 0.003
    final_settle_steps: int = 45  # a dropped stick keeps rocking in the cup for ~1 s
    handover_tries: int = 6  # handover points sampled before giving up
    carry_speed: float = 0.6
    lift_speed: float = 0.5


# Wrist camera module: in the Fixed_Jaw frame it sits at +z (2.2..8.9 cm), i.e. it sticks out sideways along
# the closing-perpendicular axis. Top-down grippers that hand an object over side by side must point their
# cameras away from each other, or the cameras collide (they are collision shapes since 2026-12-18).
_HULLS: dict = {}
# fin-ray agent collision hulls per gripper link (link frames)
JAW_HULLS = {"Fixed_Jaw": ("fixed_body", "fixed_finger", "wrist_camera"), "Moving_Jaw": ("moving_body", "moving_finger")}


EDGE_STEP = 0.003  # m: hull edges sampled at this spacing for the clearance test


def _sphere_dirs(n: int = 100) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


KDOP_DIRS = np.r_[np.eye(3), -np.eye(3), _sphere_dirs(250)]


def hull_from_points(v: np.ndarray):
    """Conservative convex bound of the points ``v`` for the clearance test: a k-DOP (the tightest
    polytope with faces along ~250 fixed directions; it contains the convex hull, bulging out by up to
    ~2-3 mm at sharp corners). Returns (surface points, plane normals, plane offsets); the points are its
    vertices plus samples along its edges (so edge-edge near misses are seen)."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    v = np.asarray(v, float)
    off = (v @ KDOP_DIRS.T).max(0)
    inner = v.mean(0)
    corners = HalfspaceIntersection(np.c_[KDOP_DIRS, -off], inner).intersections
    h = ConvexHull(corners)
    eq = h.equations
    pts = [corners[h.vertices]]
    for i, nb in enumerate(h.neighbors):
        for k, j in enumerate(nb):
            if j < i or eq[i, :3] @ eq[j, :3] > 0.9998:  # each edge once; skip edges inside a flat face
                continue
            a, b = np.delete(h.simplices[i], k)
            n = int(np.linalg.norm(corners[b] - corners[a]) / EDGE_STEP)
            if n > 0:
                t = np.arange(1, n + 1)[:, None] / (n + 1)
                pts.append(corners[a] + t * (corners[b] - corners[a]))
    return Hull(np.concatenate(pts), KDOP_DIRS.copy(), off)


def hull(name: str):
    """Hull of the ``{name}_v040_hull.stl`` collision mesh (link frame), see ``hull_from_points``."""
    if name not in _HULLS:
        import trimesh
        from xlerobot_kitchen.robot import HERE as KITCHEN

        m = trimesh.load(KITCHEN / f"assets/gripper_v040/{name}_v040_hull.stl", force="mesh")
        _HULLS[name] = hull_from_points(np.asarray(m.vertices))
    return _HULLS[name]


def camera_points() -> np.ndarray:
    """Vertices of the wrist camera collision hull in the Fixed_Jaw frame."""
    return hull("wrist_camera").v


class Hull:
    """Convex bound for the clearance test: surface points ``v``, face normals ``n`` and offsets ``d``
    (inside: n @ x <= d), and a bounding sphere (``c``, ``r``) for a cheap far-apart test."""

    __slots__ = ("v", "n", "d", "c", "r")

    def __init__(self, v, n, d):
        self.v, self.n, self.d = v, n, d
        self.c = v.mean(0)
        self.r = float(np.linalg.norm(v - self.c, axis=1).max())

    def __iter__(self):  # (v, n, d) unpacking
        return iter((self.v, self.n, self.d))


class PosedHull:
    """A Hull moved by a 4x4 pose; points / planes are transformed only if a close test needs them."""

    __slots__ = ("h", "M", "c", "r", "_v", "_n", "_d")

    def __init__(self, h: Hull, M: np.ndarray):
        self.h, self.M, self.r = h, M, h.r
        self.c = M[:3, :3] @ h.c + M[:3, 3]
        self._v = None

    def _pose(self):
        R, t = self.M[:3, :3], self.M[:3, 3]
        self._v = self.h.v @ R.T + t
        self._n = self.h.n @ R.T
        self._d = self.h.d + self._n @ t

    @property
    def v(self):
        if self._v is None:
            self._pose()
        return self._v

    @property
    def n(self):
        if self._v is None:
            self._pose()
        return self._n

    @property
    def d(self):
        if self._v is None:
            self._pose()
        return self._d


def hull_gap(a, b) -> float:
    """Approximate clearance of two convex bounds (Hull / PosedHull): the largest signed plane distance of
    each surface point of one to the other, minimised over both directions (< 0: overlap)."""
    far = float(np.linalg.norm(a.c - b.c)) - a.r - b.r
    if far > 0.02:
        return far  # bounding spheres far apart (a lower bound, more than every clearance used)
    return min(float((a.v @ b.n.T - b.d).max(1).min()), float((b.v @ a.n.T - a.d).max(1).min()))


GRIP_LINKS = ("Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw")  # links checked for clearance at the handover
_LINK_HULLS: dict = {}


def link_hulls(robot, link: str) -> list:
    """Collision hulls (vertices, normals, offsets) of a link in its own frame, from the PhysX shapes."""
    if link not in _LINK_HULLS:
        out = []
        for sh in robot.links_map[link]._objs[0].collision_shapes:
            M = sh.local_pose.to_transformation_matrix()
            if hasattr(sh, "vertices"):
                v = np.asarray(sh.vertices) * sh.scale
            elif hasattr(sh, "half_size"):
                h = np.asarray(sh.half_size)
                v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
            else:
                continue  # (no other shape types on the robot links used here)
            out.append(hull_from_points(v @ M[:3, :3].T + M[:3, 3]))
        _LINK_HULLS[link] = out
    return _LINK_HULLS[link]


def end_grasp_tcp(W: float, H: float, cfg) -> sapien.Pose:
    """Giver's top-down grasp of a lying object's end (upright handovers): fin-ray tips cfg.tip_clear above
    the desk. Shared with the task's layout check (tasks._MarkerUprightPick)."""
    return tcp_for_width(W, 0.004, max(0.082, -FINRAY_TIP_Y - (H / 2 - cfg.tip_clear)))


def interp(qa, qb, max_step: float = 0.03) -> list:
    """Joint-space samples from ``qa`` (excluded) to ``qb`` (included), at most ``max_step`` rad apart."""
    n = max(1, int(np.ceil(np.abs(np.asarray(qb) - qa).max() / max_step)))
    return [qa + t * (qb - qa) for t in np.arange(1, n + 1) / n]


def gripper_hulls_at(u, arm, q, jaw: float) -> list:
    """World collision hulls of ``arm``'s wrist and gripper at qpos ``q`` and jaw angle ``jaw`` (FK; ``u``:
    the office env)."""
    R, sfx = u.agent.robot, ("" if arm == "right" else "_2")
    F = u.ik[arm].fk(q)
    rx = lambda a: sapien.Pose(q=[np.cos(a / 2), np.sin(a / 2), 0, 0])  # noqa: E731  joints turn about their x axis
    j = R.joints_map["Jaw" + sfx]._objs[0]
    w = R.joints_map["Wrist_Roll" + sfx]._objs[0]
    poses = {"Fixed_Jaw": F, "Moving_Jaw": F * j.pose_in_parent * rx(jaw) * j.pose_in_child.inv(),
             "Wrist_Pitch_Roll": F * w.pose_in_child * rx(-float(q[u.ik[arm].qidx[-1]])) * w.pose_in_parent.inv()}
    return [world_hull(h, poses[ln].to_transformation_matrix()) for ln in GRIP_LINKS for h in link_hulls(R, ln)]


def world_hull(h, M: np.ndarray) -> PosedHull:
    """Hull ``h`` (name of an STL hull, or a Hull) moved by the 4x4 pose ``M``."""
    return PosedHull(hull(h) if isinstance(h, str) else h, M)


def _yaw_of_rot(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class ScriptedHandover:
    def __init__(self, env, rng: np.random.RandomState, cfg: HandoverConfig | None = None):
        self.env = env
        self.u = env.unwrapped
        self.rng = rng
        self.cfg = cfg or HandoverConfig()
        self.reason = ""
        self.diag = {}

    # ------------------------------------------------------------------ helpers
    @property
    def top(self):
        return self.u.desk_top_z

    def qpos(self):
        return self.u.agent.robot.get_qpos()[0].cpu().numpy().astype(np.float64)

    def obj_pose(self):
        a = self.u.task_objs["pick"].actor
        return quat2mat(a.pose.q[0].cpu().numpy()), a.pose.p[0].cpu().numpy().astype(np.float64)

    def obj_dims(self):
        """(length, width, height) of the pick object: long horizontal side first."""
        e = self.u.task_objs["pick"].hi - self.u.task_objs["pick"].lo
        return (e[0], e[1], e[2]) if e[0] >= e[1] else (e[1], e[0], e[2])

    def obj_centre_axis(self):
        """World centre of the object's bounding box, its long horizontal axis and its up axis."""
        o = self.u.task_objs["pick"]
        R, t = self.obj_pose()
        e = o.hi - o.lo
        return R @ (0.5 * (o.lo + o.hi)) + t, (R[:, 0] if e[0] >= e[1] else R[:, 1]), R[:, 2]

    def hang_axis(self):
        """(centre, unit long axis pointing up, length, width) of the pick object, for objects carried upright."""
        o = self.u.task_objs["pick"]
        R, t = self.obj_pose()
        e = o.hi - o.lo
        i = int(np.argmax(e))
        ax = R[:, i] * (1.0 if R[2, i] >= 0 else -1.0)
        return R @ (0.5 * (o.lo + o.hi)) + t, ax, float(e[i]), float(np.min(np.delete(e, i)))

    def solve_td(self, arm, pos, yaw, tcp_local, q_init):
        """Top-down IK; tries yaw and yaw + pi (the gripper is symmetric enough for these grasps)."""
        best = None
        for y in (yaw, yaw + np.pi):
            q, ok, _ = self.u.ik[arm].solve(tool_pose(pos, top_down_rotation(y), tcp_local), q_init, restarts=3)
            if ok:
                d = abs(_wrap(q[self.u.ik[arm].qidx[-1]] - q_init[self.u.ik[arm].qidx[-1]]))
                if best is None or d < best[0]:
                    best = (d, q, y)
        return (best[1], best[2]) if best else (None, None)

    def td_line(self, arm, pa, pb, yaw_a, yaw_b, tcp_local, q_init, step=0.025):
        """Top-down waypoints with the TCP on a straight line and the yaw blended (None if infeasible)."""
        n = max(1, int(np.ceil(np.linalg.norm(np.asarray(pb) - pa) / step)))
        out, q = [], q_init
        dy = yaw_b - yaw_a  # not wrapped: callers choose the turning direction
        for i in range(1, n + 1):
            t = i / n
            q2, ok, _ = self.u.ik[arm].solve(tool_pose(pa + t * (np.asarray(pb) - pa), top_down_rotation(yaw_a + t * dy), tcp_local), q, restarts=2)
            if not ok:
                return None
            out.append(q2)
            q = q2
        return out

    def jaw_hulls(self, arm) -> list:
        """World collision hulls of ``arm``'s wrist and gripper as they are now in the sim."""
        R, sfx = self.u.agent.robot, ("" if arm == "right" else "_2")
        return [world_hull(h, R.links_map[ln + sfx].pose.sp.to_transformation_matrix())
                for ln in GRIP_LINKS for h in link_hulls(R, ln)]

    def gripper_hulls(self, arm, q, jaw: float) -> list:
        return gripper_hulls_at(self.u, arm, q, jaw)

    SELF_LINKS = ("Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Base")  # own-arm links the gripper can reach
    BODY_LINKS = ("base_link", "top_base_link")

    def self_gap(self, arm, q, jaw: float) -> float:
        """Clearance of ``arm``'s gripper (wrist camera included) to its own upper arm / shoulder and the robot
        body at qpos ``q`` (a wrist rolled ~180 deg put the camera into its own shoulder when grasping close to
        the base: the arm stalled above the object)."""
        u = self.u
        ik, R = u.ik[arm], u.agent.robot
        sfx = "" if arm == "right" else "_2"
        if not hasattr(self, "_link_index"):
            self._link_index = {l.entity.name: i for i, l in enumerate(ik.art.get_links())}
        ik.pm.compute_forward_kinematics(np.asarray(q, dtype=np.float64))
        root = ik.root_pose()
        others = []
        for ln in [n + sfx for n in self.SELF_LINKS] + list(self.BODY_LINKS):
            M = (root * ik.pm.get_link_pose(self._link_index[ln])).to_transformation_matrix()
            others += [world_hull(h, M) for h in link_hulls(R, ln)]
        mine = self.gripper_hulls(arm, q, jaw)[len(link_hulls(R, "Wrist_Pitch_Roll")):]  # not the wrist link (jointed to Lower_Arm)
        return min(hull_gap(a, b) for a in mine for b in others)

    def self_clear(self, arm, qs, jaw: float) -> bool:
        return all(self.self_gap(arm, q, jaw) >= self.cfg.self_clear for q in qs)

    def receiver_gap(self, arm, q, others, jaw: float) -> float:
        """Clearance of ``arm``'s gripper (jaw angle ``jaw``) at arm qpos ``q`` to the hulls ``others``."""
        return min(hull_gap(a, b) for a in self.gripper_hulls(arm, q, jaw) for b in others)

    def target_hull(self):
        """World convex hull of the container (solid: a pen cup counts as a cylinder)."""
        return hull_from_points(np.asarray(self.u.task_objs["target"].actor.get_first_collision_mesh(to_world_frame=True).vertices))

    def plan_side_receive(self, Rv, r, tcp_r, q_cur, giver_hulls, clear=None, obj=None):
        """Receiver in-plane side grasp at TCP ``r`` over the (roll, pitch) candidates: the first whose
        approach keeps the gripper (wrist camera included) ``clear`` from the giver's gripper hulls, the
        camera above the desk, ``target_clear`` from the container and -- with ``obj``, the held object's
        hull -- its jaws (palm included) ``obj_clear`` from the object at the narrowest jaw opening that
        allows it. Every pitch is tried (a steep side grasp of a tall upright object puts its upper part
        through the jaw's printed base); per (roll, pitch) the first reachable pre-grasp distance. Cheapest,
        most selective checks first. Returns (plan, roll, gap, opening); plan None if none is clear (then
        roll / gap of the best one; gap None if nothing gets past the object / desk / container checks)."""
        cfg, ikr = self.cfg, self.u.ik[Rv]
        clear = cfg.recv_clear if clear is None else clear
        cont = [self.target_hull()]
        best = (None, 0.0, None, cfg.stick_jaw_open)
        openings = (cfg.stick_jaw_open, 1.3, cfg.jaw_open)
        for roll in cfg.recv_rolls:
            for pitch in cfg.recv_pitches:
                p = None
                for back in (0.06, 0.045, 0.035):
                    p = ikr.plan_grasp(r, q_cur, back=back, pitches_deg=(pitch,), roll=roll, tcp_local=tcp_r)
                    if p is not None:
                        break
                if p is None:
                    self.rej["unreachable"] += 1
                    continue
                qg = p["q_grasp"]
                # 1. at the grasp itself: the widest opening must clear the object (palm / jaw bases)
                if obj is not None and self.receiver_gap(Rv, qg, obj, cfg.jaw_open) < cfg.obj_clear:
                    self.rej[f"palm/jaw on object (pitch {pitch})"] += 1
                    continue
                path = interp(q_cur, p["q_pre"]) + interp(p["q_pre"], qg, 0.01)
                if min(self.camera_low(Rv, q) for q in path) - self.top < cfg.camera_clear:
                    self.rej["camera low"] += 1
                    continue
                opening = cfg.stick_jaw_open
                if obj is not None:  # narrowest opening whose fingers slide in clear of the object
                    near = path[-12:]  # the last ~10 cm of the approach (further away it is far apart anyway)
                    opening = next((a for a in openings if min(self.receiver_gap(Rv, q, obj, a) for q in near) >= cfg.obj_clear), None)
                    if opening is None:
                        self.rej["fingers hit object on the way in"] += 1
                        continue
                # the container stands next to the handover spot: the tilted jaws swept into the pen cup
                if min(self.receiver_gap(Rv, q, cont, opening) for q in path + [q_cur]) < cfg.target_clear:
                    self.rej["container"] += 1
                    continue
                gap = min(self.receiver_gap(Rv, q, giver_hulls, opening) for q in path)
                # closing on the object (the moving jaw swings towards the giver for some rolls)
                gap = min([gap] + [self.receiver_gap(Rv, qg, giver_hulls, a) for a in np.linspace(opening, 0.0, 4)[1:]])
                if gap >= clear:
                    return p, roll, gap, opening
                self.rej["near giver gripper"] += 1
                self.near_gaps.append(round(1000 * gap, 1))
                if best[2] is None or gap > best[2]:
                    best = (None, roll, gap, opening)
        return best

    def home_path(self, arm, q_from, hulls, jaw, clear) -> list:
        """Waypoints from ``q_from`` home: straight in joint space, or (if that sweeps the gripper within
        ``clear`` of ``hulls``) first a subset of joints, then the rest."""
        qh, J = self.q_home, self.u.ik[arm].qidx
        for S in ((), (4,), (3, 4), (1, 2), (1,), (2,), (0,)):
            q_mid = q_from.copy()
            q_mid[J[list(S)]] = qh[J[list(S)]]
            wps = [q_mid, qh] if S else [qh]
            pts = interp(q_from, q_mid) + interp(q_mid, qh) if S else interp(q_from, qh)
            # also clear of its own arm: unwinding a flipped wrist on the way swept the camera into the upper arm
            if min(self.receiver_gap(arm, q, hulls, jaw) for q in pts) >= clear and self.self_clear(arm, pts[::2] + [qh], jaw):
                self.diag[f"{arm}_home_via"] = list(S)
                return wps
        self.diag[f"{arm}_home_via"] = "none clear"
        return [qh]

    def pick_hull(self):
        """World convex hull of the object being handed over."""
        return hull_from_points(np.asarray(self.u.task_objs["pick"].actor.get_first_collision_mesh(to_world_frame=True).vertices))

    def _giver_home(self, G, away, q0, rh):
        """Giver back home after letting go (receiver hulls ``rh``). After backing off the object (``away``
        waypoints) it closes its jaw where it is if the closing fingers miss the object, then goes home: the
        wide open fin-ray jaw swept into the receiver's gripper on the way home and knocked the object out of
        its grasp (eraser, right giver: 0/12). Without a back-off, or if closing would touch the object, the
        jaw stays open until home (closing next to the object dragged it out of the receiver's grasp)."""
        cfg = self.cfg
        if away is not None:
            self._run_segment({G: away}, {}, speed=0.6)
        q_end = self.q_cmd.copy()
        cur = float(self.qpos()[JAW[G]])
        sweep = np.linspace(cur, cfg.jaw_closed, 5)[1:]
        obj = [self.pick_hull()]
        if away is not None:
            # close as far as the fingers stay clear of the object and the receiver (fully if possible)
            a_ok = cur
            for a in sweep:
                if self.receiver_gap(G, q_end, obj + rh, a) < cfg.close_clear:
                    break
                a_ok = a
            if a_ok < cur - 0.05:
                self._run_segment({G: [q_end]}, {G: a_ok}, "close")
            # home clear of the receiver and of the object it now holds (the giver's fingers caught the top of
            # the marker on the way home and pulled it out of the receiver's grasp)
            self._run_segment({G: self.home_path(G, q_end, rh + obj, a_ok, cfg.release_open_clear)}, {})
            if a_ok > cfg.jaw_closed + 1e-3:
                self._run_segment({G: [q0]}, {G: cfg.jaw_closed}, "close")
            self.diag["giver_home"] = "closed" if a_ok <= cfg.jaw_closed + 1e-3 else f"part {a_ok:.2f}"
            return
        # no back-off: the open jaw goes home along a path that keeps it off the receiver
        self._run_segment({G: self.home_path(G, q_end, rh + obj, cur, cfg.release_open_clear)}, {})
        self._run_segment({G: [q0]}, {G: cfg.jaw_closed}, "close")
        self.diag["giver_home"] = "open"

    def giver_release_open(self, G, qg, Rv) -> float:
        """Widest jaw opening (from jaw_open down) whose swing keeps the giver's gripper clear of the
        receiver's gripper (the moving jaw of a fin-ray gripper swings ~4 cm at full opening)."""
        cfg = self.cfg
        rh = self.jaw_hulls(Rv)
        cur = float(self.qpos()[JAW[G]])
        for a in (cfg.jaw_open, 1.2, 0.9, 0.6, 0.4, 0.25, cur + 0.15):
            sweep = np.linspace(cur, a, 5)[1:]
            if min(hull_gap(x, y) for j in sweep for x in self.gripper_hulls(G, qg, j) for y in rh) >= cfg.release_open_clear:
                return a
        return cur + 0.15

    def camera_low(self, arm, q) -> float:
        """Lowest world z of ``arm``'s wrist camera at qpos ``q``."""
        M = self.u.ik[arm].fk(q).to_transformation_matrix()
        return float((camera_points() @ M[:3, :3].T + M[:3, 3])[:, 2].min())

    def ip_line(self, arm, pa, pb, pitch, tcp_local, q_init, step=0.025, roll=0.0):
        """In-plane waypoints (fixed pitch) with the TCP on a straight line (None if infeasible)."""
        n = max(1, int(np.ceil(np.linalg.norm(np.asarray(pb) - pa) / step)))
        out, q = [], q_init
        for i in range(1, n + 1):
            q2, _, _ = self.u.ik[arm].solve_grasp(pa + i / n * (np.asarray(pb) - pa), q, pitches_deg=(pitch,), roll=roll,
                                                  tcp_local=tcp_local)
            if q2 is None:
                return None
            out.append(q2)
            q = q2
        return out

    def pitch_of(self, arm, q) -> float:
        R = self.u.ik[arm].fk(q).to_transformation_matrix()[:3, :3]
        return float(np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1))))  # approach = -y, pitch down

    def ip_cart(self, arm, qa, qb, tcp_local, step=0.025, roll=0.0):
        """Waypoints from qa to qb with the TCP on a straight line and the pitch blended (in-plane IK).
        Falls back to the direct joint move if an intermediate point has no solution."""
        ik = self.u.ik[arm]
        pa, pb = ik.tcp(qa, tcp_local), ik.tcp(qb, tcp_local)
        n = int(np.ceil(np.linalg.norm(pb - pa) / step))
        da, db = self.pitch_of(arm, qa), self.pitch_of(arm, qb)
        out, q = [], qa
        for i in range(1, n):
            t = i / n
            pd = da + t * (db - da)
            q2, _, _ = ik.solve_grasp(pa + t * (pb - pa), q, pitches_deg=(pd, pd - 10, pd + 10, pd - 20, pd + 20), roll=roll, tcp_local=tcp_local)
            if q2 is None:
                return [qb]
            out.append(q2)
            q = q2
        return out + [qb]

    def joint_line(self, arm, qa, qb):
        """Joint-space path (ready <-> hover moves high above the desk)."""
        return [qb]

    # ------------------------------------------------------------------ execution
    def _run_segment(self, moves: dict, jaws: dict, kind="move", speed=1.0):
        """moves: {arm: [full-qpos waypoints]}; jaws: {arm: target}. Executes until all arrive."""
        u, cfg = self.u, self.cfg
        self.marks.append((self.steps, f"{len(self.marks)}:{kind}:{','.join(moves) or '-'}/{','.join(jaws) or '-'}"))
        start = self.q_cmd.copy()
        paths = {}
        n = cfg.min_segment_steps
        for arm, wps in moves.items():
            J = u.ik[arm].qidx
            pts = [start[J]] + [np.asarray(w)[J] for w in wps]
            legs = np.array([np.abs(b - a).max() for a, b in zip(pts[:-1], pts[1:])])
            paths[arm] = (J, pts, legs, np.concatenate([[0.0], np.cumsum(legs)]))
            n = max(n, int(np.ceil(paths[arm][3][-1] / (self.speed * speed))))
        if kind in ("close", "open"):
            n = cfg.open_steps if kind == "open" else cfg.close_steps
        for s in min_jerk(n):
            q = start.copy()
            for arm, (J, pts, legs, cum) in paths.items():
                if cum[-1] > 1e-9:
                    d = s * cum[-1]
                    i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(legs) - 1)
                    f = (d - cum[i]) / max(legs[i], 1e-9)
                    q[J] = pts[i] + f * (pts[i + 1] - pts[i])
                else:
                    q[J] = pts[-1]
            for arm, jt in jaws.items():
                q[JAW[arm]] = start[JAW[arm]] + s * (jt - start[JAW[arm]])
            self._step(q)
        hold = (cfg.grip_settle_steps if kind == "close" else 0) + self.rng.randint(0, cfg.pause_max + 1)
        for _ in range(hold):
            self._step(self.q_cmd)

    def _step(self, q):
        if self.steps >= self.max_steps:
            raise TimeoutError
        self.q_cmd = q.copy()
        _, _, _, _, self.info = self.env.step(self.u.hold_action(q))
        self.steps += 1

    def _set_arm(self, q_full, arm, q_src):
        J = self.u.ik[arm].qidx
        q_full = q_full.copy()
        q_full[J] = q_src[J]
        return q_full

    # ------------------------------------------------------------------ main
    def run(self, max_steps: int = 1200):
        self.max_steps, self.steps, self.info = max_steps, 0, {}
        cfg, rng = self.cfg, self.rng
        self.speed = cfg.max_joint_speed * rng.uniform(*cfg.speed_range) / CONTROL_FREQ
        if cfg.jaw_closed is None:
            cfg.jaw_closed = float(getattr(self.u.agent, "jaw_lower", 0.0))
        self.finger_tip = FINRAY_TIP_Y if getattr(self.u.agent, "jaw_lower", 0.0) < 0 else FINGER_TIP_Y
        self.q_cmd = self.qpos()
        self.q_home = self.q_cmd.copy()
        self.marks = []  # (step, segment) for diagnostics
        self.rej = collections.Counter()  # why receiver side-grasp candidates were rejected (diagnostics)
        self.near_gaps = []
        self.debug = getattr(self, "debug", False)
        self.recv_h = cfg.recv_heights[0]  # receiver grasp height on an upright object (set by the giver's plan)
        self.giver_roll = 0.0  # wrist roll of the giver's in-plane grasp (upright handovers)
        try:
            for _ in range(cfg.observe_steps + rng.randint(0, 6)):
                self._step(self.q_cmd)
            cat = self.u.task_objs["pick"].category
            if cat == "glue_stick":
                ok = self._run_stick()
            elif cat in ("marker", "eraser"):
                # upright handover for every container: the flat top-down handover needs one wrist rolled
                # ~180 deg (both wrist cameras sit on the same side of their grippers), beyond the real
                # robots' calibrated wrist-roll range (~+-90 deg)
                ok = self._run_marker_upright()
            else:
                ok = self._run_flat()
        except TimeoutError:
            return False, self.steps, "timeout"
        if not ok:
            if self.rej:
                self.diag["receiver_rejects"] = dict(self.rej.most_common(6))
            return False, self.steps, self.reason
        try:
            for _ in range(cfg.final_settle_steps):
                self._step(self.q_cmd)
                if bool(self.info["success"][0]):
                    return True, self.steps, "ok"
        except TimeoutError:
            pass
        info = {k: bool(v[0]) for k, v in self.info.items() if hasattr(v, "__len__")}
        self.diag["final"] = info
        return False, self.steps, "not placed" if not info.get("in_target") else ("no handover" if not info.get("handed_over") else "not settled")

    # ------------------------------------------------------------------ flat objects (box)
    def _run_flat(self) -> bool:
        u, cfg, rng = self.u, self.cfg, self.rng
        G, Rv, s = u.giver, u.receiver, u.side
        o = u.task_objs["pick"]
        c, ax, _ = self.obj_centre_axis()
        L, W, H = self.obj_dims()
        q0 = self.qpos()
        noise = lambda: rng.uniform(-cfg.pos_noise, cfg.pos_noise, 3) * [1, 1, 0.3]  # noqa: E731

        # grasp offsets along the object: both TCPs >= min_gap apart, each end_margin from its end
        d = max(L / 2 - cfg.end_margin, cfg.min_gap / 2)
        if 2 * d > L - 0.01:
            self.reason = "object too short"
            return False
        # The giver ends with the object's long axis along robot y, its grasped end on the giver side
        # (+s). Candidates: which end it grasps, which of the two top-down yaws it grasps with, and the
        # turning direction (the wrist roll has a ~40 deg dead band the turn must not cross); the
        # feasible plan with the smallest turn wins.
        _, yaw_r = u._robot_frame()
        y_dir = np.array([-np.sin(yaw_r), np.cos(yaw_r), 0.0]) * s  # robot +s*y in world
        zt = min(H / 2, 0.045)
        depth = max(0.082, -self.finger_tip - (zt - cfg.tip_clear))
        tcp_g = tcp_for_width(W, 0.004, depth)
        # handover spots (object centre)
        hcs = []
        for _ in range(cfg.handover_tries):
            hc_r = np.array([rng.uniform(*cfg.handover_x), rng.uniform(*cfg.handover_y)])
            hcs.append(np.r_[u.to_world(hc_r), self.top + rng.uniform(*cfg.handover_h) + zt])
        nz = noise()
        yaw_close = np.arctan2(ax[1], ax[0]) + np.pi / 2  # closing axis across the object
        # At the handover the object's long axis lies within handover_axis_tol of robot y (grasped end on the
        # giver side): the giver turns it only as far as needed. Candidates: which end it grasps, which of the
        # two symmetric top-down yaws, and the turning direction (the wrist roll has a ~40 deg dead band the
        # turn must not cross). They are tried in order of total wrist roll travel (to the grasp + the turn):
        # forcing the wrist camera away from the partner made the giver wind its wrist 90-240 deg before
        # grasping; the clearance checks of the receiver's approach now keep the grippers apart instead.
        tol = np.deg2rad(cfg.handover_axis_tol)
        # window centre: robot y turned handover_axis_center towards the robot (giver's end towards the back)
        h_y = np.arctan2(y_dir[1], y_dir[0]) + np.deg2rad(cfg.handover_axis_center) * np.sign(y_dir @ [-np.sin(yaw_r), np.cos(yaw_r), 0.0])
        J = u.ik[G].qidx
        cands = []
        for e in (1.0, -1.0):
            diff = _wrap(h_y - np.arctan2(e * ax[1], e * ax[0]))
            turn0 = 0.0 if abs(diff) <= tol else diff - np.sign(diff) * tol
            turns = [turn0] if turn0 == 0.0 else [turn0, turn0 - 2 * np.pi * np.sign(turn0)]
            g = c + e * d * ax
            g[2] = self.top + zt
            g += nz
            for k in (0, 1):
                yaw_g = yaw_close + k * np.pi
                qg, ok, _ = u.ik[G].solve(tool_pose(g, top_down_rotation(yaw_g), tcp_g), q0, restarts=3)
                if not ok:
                    continue
                # grasps with the wrist roll near its limit lost the object (5/24, right giver)
                if min(qg[J[-1]] - u.ik[G].lo[-1], u.ik[G].hi[-1] - qg[J[-1]]) < np.deg2rad(cfg.roll_limit_margin):
                    continue
                for turn in turns:
                    cost = abs(qg[J[-1]] - q0[J[-1]]) + abs(turn)
                    cands.append((cost, e, g, yaw_g, qg, turn))
        plan, feasible = None, []
        self.best_gap = -np.inf
        tcp_r_pred = tcp_for_width(W, cfg.recv_margin, cfg.recv_depth)
        for cost, e, g, yaw_g, qg, turn in sorted(cands, key=lambda c_: c_[0]):
            q_hover, okh, _ = u.ik[G].solve(tool_pose(g + [0, 0, cfg.hover_dz], top_down_rotation(yaw_g), tcp_g), qg, restarts=2)
            q_lift = self.td_line(G, g, g + [0, 0, cfg.lift_dz], yaw_g, yaw_g, tcp_g, qg)
            if not okh or q_lift is None:
                continue
            if not self.self_clear(G, interp(q0, q_hover, 0.1) + [qg] + q_lift, cfg.jaw_open):
                continue  # wrist camera into its own shoulder
            a_end = np.arctan2(e * ax[1], e * ax[0]) + turn  # grasped end's heading at the handover
            g_dir = np.array([np.cos(a_end), np.sin(a_end), 0.0])
            for hc in hcs:  # every handover spot the giver reaches, until one suits the receiver
                carry = self.td_line(G, g + [0, 0, cfg.lift_dz], hc + d * g_dir, yaw_g, yaw_g + turn, tcp_g, q_lift[-1])
                if carry is None or min(min(q[J[-1]] - u.ik[G].lo[-1], u.ik[G].hi[-1] - q[J[-1]]) for q in carry) < np.deg2rad(cfg.roll_limit_margin) / 2:
                    continue
                if not self.self_clear(G, carry[::2] + [carry[-1]], cfg.jaw_closed):
                    continue
                if self.flat_handover_ok(G, qg, carry, tcp_g, tcp_r_pred, d, a_end, cost, (qg, q_hover, q_lift, carry, yaw_g, yaw_g + turn), turn, feasible):
                    break
        if feasible:
            _, plan, turn = min(feasible, key=lambda f: f[0])
            qg = plan[0]
            self.diag["giver_turn_deg"] = round(float(np.degrees(turn)), 1)
            self.diag["giver_roll_to_grasp_deg"] = round(float(np.degrees(qg[J[-1]] - q0[J[-1]])), 1)
        if plan is None:
            self.reason = "giver plan infeasible" if self.best_gap == -np.inf else "no handover clear of the giver's gripper"
            self.diag["predicted_gap_mm"] = round(1000 * self.best_gap, 1)
            return False
        qg, q_hover, q_lift, carry, yaw_g, yaw_gh = plan

        o_, c_ = cfg.jaw_open, cfg.jaw_closed
        self._run_segment({G: [q_hover]}, {G: o_})
        self._run_segment({G: [qg]}, {G: o_})
        self._run_segment({G: [qg]}, {G: c_}, "close")
        self._run_segment({G: q_lift}, {}, speed=cfg.lift_speed)
        if not u.grasped_by(o.actor, G):
            self.reason = "giver lost the object"
            return False
        self._run_segment({G: carry}, {}, speed=cfg.carry_speed)

        # receiver grasp from the actual pose: the other end
        c2, ax2, _ = self.obj_centre_axis()
        e2 = 1.0 if ax2 @ y_dir >= 0 else -1.0  # +e2*ax2 points to the giver
        r = c2 - e2 * d * ax2 + noise() * [1, 1, 0]
        tcp_r = tcp_for_width(W, cfg.recv_margin, cfg.recv_depth)
        yaw_rc = np.arctan2(ax2[1], ax2[0]) + np.pi / 2
        q_cur = self.q_cmd.copy()
        self.diag["handover_obj_tilt_deg"] = round(float(np.degrees(np.arcsin(abs(ax2[2])))), 1)
        # the two symmetric top-down yaws, least wrist roll travel first
        JR = u.ik[Rv].qidx
        yaws = []
        for y in (yaw_rc, yaw_rc + np.pi):
            q, ok, _ = u.ik[Rv].solve(tool_pose(r, top_down_rotation(y), tcp_r), q_cur, restarts=3)
            if ok:
                yaws.append((abs(q[JR[-1]] - q_cur[JR[-1]]), y, q))
        if not yaws:
            self.reason = "receiver grasp unreachable"
            return False
        x_dir = np.array([np.cos(yaw_r), np.sin(yaw_r), 0.0])  # robot forward
        gh, obj = self.jaw_hulls(G), [self.pick_hull()]
        o_r, best, reached = None, -np.inf, False
        for _, yaw_r_g, qr in sorted(yaws, key=lambda t: t[0])[:1]:  # least-turning yaw only (see the giver plan)
            # Approach: joint-space swing to a via point, then a straight TCP line through the pre-grasp down
            # to the grasp (a joint-space move swung the fixed finger into the object). Candidates: pre-grasp
            # above or beside the object's free end, via = the pre-grasp or a point higher / further out.
            legs = []
            for pre in [r + [0, 0, dz] for dz in (cfg.hover_dz, 0.04, 0.025)] + [r - e2 * ax2 * k + [0, 0, 0.008] for k in (0.06, 0.045)]:
                q_rh, ok, _ = u.ik[Rv].solve(tool_pose(pre, top_down_rotation(yaw_r_g), tcp_r), qr, restarts=3)
                descent = self.td_line(Rv, pre, r, yaw_r_g, yaw_r_g, tcp_r, q_rh, step=0.01) if ok else None
                if descent is None:
                    continue
                kind = "above" if pre[2] > r[2] + 0.02 else "side"
                legs.append((q_rh, descent, kind))
                for off in ([0, 0, 0.04], -0.05 * y_dir, -0.05 * y_dir + [0, 0, 0.03], -0.05 * x_dir):
                    via = self.td_line(Rv, pre, pre + np.asarray(off), yaw_r_g, yaw_r_g, tcp_r, q_rh, step=0.01)
                    if via is not None:
                        legs.append((via[-1], via[::-1][1:] + [q_rh] + descent, kind + "+via"))
            reached |= bool(legs)
            # jaw opening: the widest whose moving jaw stays clear of the giver's gripper (wrist camera
            # included) on the way in and still clears the object at the grasp
            for q1, line, kind in legs:
                swing = interp(q_cur, q1)
                if not self.self_clear(Rv, swing[::3] + line[::3] + [line[-1]], cfg.jaw_open):
                    continue
                for a in (o_, 1.2, 0.9, 0.7, 0.55):
                    if min(self.receiver_gap(Rv, q, obj, a) for q in swing + line[:-1]) < cfg.obj_clear:
                        continue  # the open jaws must clear the object on the way and straddle it all the way down
                    gap = min(self.receiver_gap(Rv, q, gh, a) for q in swing + line)
                    best = max(best, gap)
                    if gap >= cfg.recv_clear:
                        o_r = a
                        break
                if o_r is not None:
                    break
            if o_r is not None:
                break
        if not reached:
            self.reason = "receiver pre-grasp unreachable"
            return False
        if o_r is None:
            self.reason = "receiver would hit the giver's gripper"
            self.diag["receiver_gap_mm"] = round(1000 * best, 1)
            return False
        self.diag["receiver_roll_to_grasp_deg"] = round(float(np.degrees(qr[JR[-1]] - q_cur[JR[-1]])), 1)
        self.diag["receiver_open"] = o_r
        self.diag["receiver_pre"] = kind
        qr = line[-1]
        self._run_segment({Rv: [q1]}, {Rv: o_r})
        self._run_segment({Rv: line}, {Rv: o_r}, speed=0.5)
        self._run_segment({Rv: [qr]}, {Rv: c_}, "close")
        if not u.grasped_by(o.actor, Rv):
            self.reason = "receiver did not get the object"
            return False

        # giver lets go and leaves: up if the arm still reaches higher, else sideways to its own side; the
        # jaw stays open until it is home (closing on the way back dragged the object out of the receiver's
        # grasp whenever no "up" move was reachable: eraser with the left giver 0/16)
        qg_now = self.q_cmd.copy()
        tcp_now = (u.ik[G].fk(qg_now) * tcp_g).p
        o_g = self.giver_release_open(G, qg_now, Rv)
        self.diag["giver_open"] = round(o_g, 2)
        rh = self.jaw_hulls(Rv)
        away = None
        for off in [np.array([0, 0, dz]) for dz in (0.05, 0.035, 0.02)] + [0.05 * y_dir + [0, 0, 0.01], 0.05 * y_dir]:
            away = self.td_line(G, tcp_now, tcp_now + off, yaw_gh, yaw_gh, tcp_g, qg_now, step=0.01)
            if away is not None and min(self.receiver_gap(G, q, rh, o_g) for q in away) >= cfg.release_open_clear:
                break
            away = None
        self.diag["giver_retreat"] = "none" if away is None else ("up" if off[2] > 0.015 and np.linalg.norm(off[:2]) < 1e-6 else "side")
        self._run_segment({G: [qg_now]}, {G: o_g}, "open")
        self._giver_home(G, away, q0, rh)
        if not u.grasped_by(o.actor, Rv):
            self.reason = "receiver dropped the object at the handover"
            return False

        # receiver: carry the object over the box, long axis along the box
        return self._place_box(tcp_r, yaw_r_g)

    def place_solve(self, arm, tcp_local, T_obj, target_xy, z_min, q_init, pitches, rolls=(0.0, np.pi)):
        """In-plane pose (pitch from ``pitches``) that puts the held object's centre over ``target_xy``
        with its lowest corner at ``z_min``. ``T_obj``: object pose in the TCP frame (4x4, fixed while
        held). Fixed-point iteration on the TCP position. Returns (qpos, pitch, roll) or None."""
        ik, o = self.u.ik[arm], self.u.task_objs["pick"]
        corners = np.array([[x, y, z, 1.0] for x in (o.lo[0], o.hi[0]) for y in (o.lo[1], o.hi[1]) for z in (o.lo[2], o.hi[2])])
        centre = np.r_[0.5 * (o.lo + o.hi), 1.0]
        for p in pitches:
            for roll in rolls:
                tcp = np.array([target_xy[0], target_xy[1], z_min + 0.03])
                q = q_init
                for _ in range(6):
                    q, _, _ = ik.solve_grasp(tcp, q, pitches_deg=(p,), roll=roll, tcp_local=tcp_local)
                    if q is None:
                        break
                    M = (ik.fk(q) * tcp_local).to_transformation_matrix() @ T_obj
                    c = (M @ centre)[:3]
                    zlo = (corners @ M.T)[:, 2].min()
                    err = np.r_[np.asarray(target_xy) - c[:2], z_min - zlo]
                    if np.abs(err).max() < 0.003:
                        return q, p, roll
                    tcp = tcp + err
                    q = q.copy()
        return None

    def flat_handover_ok(self, G, qg, carry, tcp_g, tcp_r, d, a_end, cost, plan, turn, feasible) -> bool:
        """Adds the giver plan to ``feasible`` (with both wrists' roll travel as cost) if the receiver's
        least-turning yaw takes the other end clear of the giver's gripper (FK prediction)."""
        cfg = self.cfg
        recv = self.predict_flat_receive(G, qg, carry[-1], tcp_g, tcp_r, d, a_end)
        if recv:
            t_near, gap_near = min(recv)
            self.best_gap = max(self.best_gap, gap_near)
            if gap_near >= cfg.recv_clear + cfg.predict_margin:
                feasible.append((cost + t_near, plan, turn))
                return True
        return False

    def predict_upright_receive(self, G, qg, q_h, tcp_g):
        """Can the receiver take the object the giver grasped at ``qg`` and holds upright at ``q_h`` (carried
        rigidly; FK)? Checked as the receiver will plan it (plan_side_receive, real joint limits): clear of the
        giver's gripper with extra margin, of the container and desk, and its jaws (palm included) clear of the
        held object. Returns the receiver's grasp height above the object bottom that works, or None."""
        u, cfg = self.u, self.cfg
        M = (u.ik[G].fk(q_h) * tcp_g).to_transformation_matrix() @ np.linalg.inv((u.ik[G].fk(qg) * tcp_g).to_transformation_matrix())
        v = np.asarray(u.task_objs["pick"].actor.get_first_collision_mesh(to_world_frame=True).vertices) @ M[:3, :3].T + M[:3, 3]
        obj = hull_from_points(v)
        jaw = cfg.jaw_open  # giver jaw holding it: the narrowest that does not cut into it
        for a in np.linspace(cfg.jaw_closed, cfg.jaw_open, 24):
            if min(hull_gap(h, obj) for h in self.gripper_hulls(G, q_h, a)[-2:]) > -0.001:
                jaw = a
                break
        gh = self.gripper_hulls(G, q_h, jaw)
        o = u.task_objs["pick"]
        R, t = self.obj_pose()
        e = o.hi - o.lo
        i = int(np.argmax(e))
        ax = M[:3, :3] @ R[:, i]
        up = ax * (1.0 if ax[2] >= 0 else -1.0)
        bottom = v[np.argmin(v @ up)]
        bottom = bottom - ((bottom - v.mean(0)) - ((bottom - v.mean(0)) @ up) * up)  # on the axis
        tcp_r = self.receiver_tcp()
        for h in cfg.recv_heights:
            plan, _, gap, _ = self.plan_side_receive(u.receiver, bottom + h * up, tcp_r, self.q_cmd.copy(), gh,
                                                     cfg.recv_clear + cfg.predict_margin, obj=[obj])
            if plan is not None:
                return h
        return None

    def receiver_tcp(self):
        """Receiver's side-grasp TCP: fixed pad well clear of the object while sliding in; a flat cross-section
        (eraser 5 x 3.5 cm) can face the jaws at any angle, so its diagonal counts."""
        cross = sorted(self.u.task_objs["pick"].hi - self.u.task_objs["pick"].lo)[:2]
        return tcp_for_width(float(np.hypot(*cross)) if cross[1] > 0.025 else float(cross[0]), self.cfg.stick_recv_margin, 0.082)

    def predict_flat_receive(self, G, qg, q_h, tcp_g, tcp_r, d, a_end) -> list:
        """For the receiver's two top-down yaws: (wrist roll travel to the grasp, clearance between the
        receiver's gripper on its way down to the free end and the giver's gripper), with the giver at ``q_h``
        holding the object it grasps at ``qg`` (rigidly carried). Yaws the receiver cannot reach, or where its
        open jaws do not straddle the object, are left out."""
        u, cfg = self.u, self.cfg
        Rv = u.receiver
        M = (u.ik[G].fk(q_h) * tcp_g).to_transformation_matrix() @ np.linalg.inv((u.ik[G].fk(qg) * tcp_g).to_transformation_matrix())
        v0 = np.asarray(u.task_objs["pick"].actor.get_first_collision_mesh(to_world_frame=True).vertices)
        obj = hull_from_points(v0 @ M[:3, :3].T + M[:3, 3])
        # giver jaw angle holding the object: the narrowest that does not cut into it
        jaw = cfg.jaw_open
        for a in np.linspace(cfg.jaw_closed, cfg.jaw_open, 24):
            if min(hull_gap(h, obj) for h in self.gripper_hulls(G, q_h, a)[-2:]) > -0.001:  # moving jaw hulls
                jaw = a
                break
        gh = self.gripper_hulls(G, q_h, jaw)
        P = (u.ik[G].fk(q_h) * tcp_g).p
        g_dir = np.array([np.cos(a_end), np.sin(a_end), 0.0])
        r = P - 2 * d * g_dir
        q_cur = self.q_cmd.copy()
        jr = u.ik[Rv].qidx[-1]
        out = []
        sols = []
        for y in (a_end + np.pi / 2, a_end - np.pi / 2):
            qr, ok, _ = u.ik[Rv].solve(tool_pose(r, top_down_rotation(y), tcp_r), q_cur, restarts=2)
            if ok:
                sols.append((abs(qr[jr] - q_cur[jr]), y, qr))
        # the receiver goes for its least-turning yaw only (as in _run_flat): judge that one
        for _, y, qr in sorted(sols, key=lambda t: t[0])[:1]:
            for dz in (cfg.hover_dz, 0.04, 0.025):
                line = self.td_line(Rv, r + [0, 0, dz], r, y, y, tcp_r, qr, step=0.01)
                if line is not None:
                    break
            if line is None:
                continue
            for a in (cfg.jaw_open, 1.2, 0.9, 0.7, 0.55):
                if min(self.receiver_gap(Rv, q, [obj], a) for q in line[:-1]) < cfg.obj_clear:
                    continue
                out.append((abs(qr[jr] - q_cur[jr]), min(self.receiver_gap(Rv, q, gh, a) for q in line)))
                break
        return out

    def obj_in_tool(self, arm, tcp_local) -> np.ndarray:
        a = self.u.task_objs["pick"].actor
        T_tool = (self.u.ik[arm].fk(self.qpos()) * tcp_local).to_transformation_matrix()
        T_o = np.eye(4)
        T_o[:3, :3] = quat2mat(a.pose.q[0].cpu().numpy())
        T_o[:3, 3] = a.pose.p[0].cpu().numpy()
        return np.linalg.inv(T_tool) @ T_o

    def _place_box(self, tcp_r, yaw_r_g) -> bool:
        u, cfg = self.u, self.cfg
        Rv = u.receiver
        t = u.task_objs["target"]
        ik = u.ik[Rv]
        q_now = self.q_cmd.copy()
        T_obj = self.obj_in_tool(Rv, tcp_r)
        Rt = quat2mat(t.actor.pose.q[0].cpu().numpy())
        tc = Rt @ (0.5 * (t.lo + t.hi)) + t.actor.pose.p[0].cpu().numpy()
        rim = self.top + t.height
        pitches = (90, 85, 80, 75, 70, 65, 60, 55, 50)
        # wrist roll about the approach: the candidate that turns the wrist least, as long as the object fits
        # the box (a fixed roll of 0 / 180 deg wound the receiver's wrist by 400+ deg over an episode)
        o = u.task_objs["pick"]
        corners = np.array([[x, y, z, 1.0] for x in (o.lo[0], o.hi[0]) for y in (o.lo[1], o.hi[1]) for z in (o.lo[2], o.hi[2])])
        half = 0.5 * (t.hi[:2] - t.lo[:2]) - cfg.box_wall
        jr = ik.qidx[-1]
        rel = None
        for p_ in pitches:
            sols = []
            for roll in np.deg2rad(np.arange(-180, 180, 30)):
                sol = self.place_solve(Rv, tcp_r, T_obj, tc[:2], rim + cfg.release_clear, q_now, (p_,), (roll,))
                if sol is None:
                    continue
                Mo = (ik.fk(sol[0]) * tcp_r).to_transformation_matrix() @ T_obj
                loc = ((corners @ Mo.T)[:, :3] - tc) @ Rt
                if np.all(np.abs(loc[:, :2]) <= half):
                    sols.append((abs(sol[0][jr] - q_now[jr]), sol))
            if sols:
                rel = min(sols, key=lambda x: x[0])[1]
                break
        if rel is None:
            self.reason = "box release unreachable"
            return False
        q_rel, p_rel, roll = rel
        over = self.place_solve(Rv, tcp_r, T_obj, tc[:2], rim + cfg.release_clear + 0.03, q_rel, (p_rel, p_rel - 5, p_rel - 10), (roll,))
        # lift a little before carrying (whatever height the arm still reaches)
        tcp_now = (ik.fk(q_now) * tcp_r).p
        q_up = None
        for dz in (0.04, 0.025, 0.012):
            q_up = self.td_line(Rv, tcp_now, tcp_now + [0, 0, dz], yaw_r_g, yaw_r_g, tcp_r, q_now)
            if q_up is not None:
                break
        if q_up is not None:
            self._run_segment({Rv: q_up}, {}, speed=cfg.lift_speed)
        if over is not None:
            self._run_segment({Rv: [over[0]]}, {}, speed=cfg.carry_speed)
        self._run_segment({Rv: [q_rel]}, {}, speed=cfg.carry_speed)
        self.diag["release_pitch"] = p_rel
        self.diag["release_err_xy"] = round(float(np.linalg.norm(self.obj_centre_axis()[0][:2] - tc[:2])), 3)
        self._run_segment({Rv: [self.q_cmd.copy()]}, {Rv: cfg.jaw_open}, "open")
        # back out along the approach, then home
        R = (ik.fk(q_rel)).to_transformation_matrix()[:3, :3]
        q_back = ik.solve_line((ik.fk(q_rel) * tcp_r).p, -R[:, 1], p_rel, q_rel, back=0.05, roll=roll, tcp_local=tcp_r)
        if q_back is not None:
            self._run_segment({Rv: [q_back]}, {})
        self._run_segment({Rv: [self.q_home]}, {Rv: cfg.jaw_closed})
        return True

    # ------------------------------------------------------------------ glue stick (cup)
    def _run_stick(self) -> bool:
        u, cfg, rng = self.u, self.cfg, self.rng
        G = u.giver
        o = u.task_objs["pick"]
        c, _, up_ax = self.obj_centre_axis()
        Hs, Ws = o.hi[2] - o.lo[2], o.hi[0] - o.lo[0]
        q0 = self.qpos()
        noise = lambda: rng.uniform(-cfg.pos_noise, cfg.pos_noise, 3) * [1, 1, 0]  # noqa: E731
        tcp_g = tcp_for_width(Ws, 0.004, cfg.stick_giver_depth)
        g = c + (Hs / 2 - cfg.stick_top_grasp) * up_ax + noise()
        # In-plane grasp of the cap end, as steep as reachable (top-down is out of reach this high).
        # Keeping the pitch while lifting and carrying keeps the stick upright in the gripper.
        ikg = u.ik[G]
        # handover spot (bottom height lowered if the arm does not reach it)
        spots = []
        for _ in range(cfg.handover_tries):
            hc_r = np.array([rng.uniform(*cfg.upright_handover_x), rng.uniform(*cfg.upright_handover_y)])
            spots.append(np.r_[u.to_world(hc_r), self.top + rng.uniform(*cfg.upright_handover_h) + Hs - cfg.stick_top_grasp])
        # giver wrist roll (at this steep pitch ~ the yaw of its closing axis): the one whose gripper at the
        # handover leaves the receiver's side grasp (and its wrist camera) clear, predicted by FK
        best, reason = None, "giver grasp unreachable"
        for groll in cfg.stick_giver_rolls:
            grasp = ikg.plan_grasp(g, q0, back=0.06, pitches_deg=cfg.stick_pitches, roll=groll, tcp_local=tcp_g)
            if grasp is None:
                continue
            qg, pg = grasp["q_grasp"], grasp["pitch"]
            lift = self.ip_line(G, g, g + [0, 0, 0.05], pg, tcp_g, qg, roll=groll)
            if lift is None:
                reason = "giver lift unreachable"
                continue
            # every spot / height the giver reaches is a candidate (the receiver's side grasp is only clear of
            # the object's upper part where it can approach fairly level: further out / higher)
            carry = None
            for g_h in spots:
                c_ = self.ip_line(G, g + [0, 0, 0.05], g_h, pg, tcp_g, lift[-1], roll=groll)
                if c_ is None:
                    continue
                if self.predict_upright_receive(G, qg, c_[-1], tcp_g) is not None:
                    carry = c_
                    break
                reason = "no handover the receiver can take"
            if carry is None:
                if reason == "giver grasp unreachable":
                    reason = "giver handover pose unreachable"
                continue
            h_r = self.predict_upright_receive(G, qg, carry[-1], tcp_g)
            if h_r is None:
                reason = "no handover the receiver can take"
                continue
            best = (h_r, groll, grasp, lift, carry)
            break
        if best is None:
            self.reason = reason
            return False
        self.recv_h, groll, grasp, lift, carry = best
        self.giver_roll = groll
        qg, q_hover, pg = grasp["q_grasp"], grasp["q_pre"], grasp["pitch"]
        self.diag["giver_pitch"] = pg
        self.diag["giver_roll_deg"] = round(float(np.degrees(groll)))

        o_, c_ = cfg.jaw_open, cfg.jaw_closed
        self._run_segment({G: [q_hover]}, {G: o_})
        self._run_segment({G: [qg]}, {G: o_})
        self._run_segment({G: [qg]}, {G: c_}, "close")
        self._run_segment({G: lift}, {}, speed=cfg.lift_speed)
        if not u.grasped_by(o.actor, G):
            self.reason = "giver lost the stick"
            return False
        self._run_segment({G: carry}, {}, speed=cfg.carry_speed)

        return self._receive_upright(G, tcp_g, pg, q0)

    def _receive_upright(self, G, tcp_g, pg, q0) -> bool:
        """The giver holds the object upright by its top end (giver pitch ``pg``): the receiver takes it near
        the bottom with an in-plane side grasp, the giver lets go and leaves, the receiver lets it drop into
        the container from just above the rim (pen cup or box)."""
        u, cfg = self.u, self.cfg
        Rv = u.receiver
        o = u.task_objs["pick"]
        c_ = cfg.jaw_closed
        c2, up2, Hs, Ws = self.hang_axis()
        bottom = c2 - Hs / 2 * up2
        r = bottom + self.recv_h * up2  # grasp height chosen with the giver's plan (predict_upright_receive)
        self.diag["receiver_grasp_h_cm"] = round(100 * self.recv_h, 1)
        tcp_r = self.receiver_tcp()
        q_cur = self.q_cmd.copy()
        # pitch: the first (preferred order) for which both the grasp and a pre-grasp backed off along
        # the approach are reachable (a near-horizontal approach backs into the folded-arm limits)
        # wrist roll: the wrist camera sticks out ~6.5 cm on the upper side of an in-plane grasp and ran
        # into the giver's gripper holding the top; tilt it to the side, away from the giver's gripper
        # (camera straight down is in the wrist-roll dead band)
        plan, roll, gap, o_s = self.plan_side_receive(Rv, r, tcp_r, q_cur, self.jaw_hulls(G), obj=[self.pick_hull()])
        if gap is None:
            self.reason = "receiver pre-grasp unreachable"
            return False
        if plan is None:
            self.reason = "receiver would hit the giver's gripper"
            self.diag["receiver_gap_mm"] = round(1000 * gap, 1)
            return False
        qr, pr, q_pre = plan["q_grasp"], plan["pitch"], plan["q_pre"]
        self.diag["receiver_roll_deg"] = round(float(np.degrees(roll)))
        self.diag["receiver_gap_mm"] = round(1000 * gap, 1)
        self.diag["receiver_pitch"] = pr
        self.diag["stick_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(up2[2], -1, 1)))), 1)
        self.diag["receiver_open"] = o_s
        self._run_segment({Rv: [self.q_cmd.copy()]}, {Rv: o_s}, "open")
        self._run_segment({Rv: self.ip_cart(Rv, self.q_cmd.copy(), q_pre, tcp_r, roll=roll)}, {}, speed=0.7)
        self._run_segment({Rv: self.ip_cart(Rv, q_pre, qr, tcp_r, step=0.01, roll=roll)}, {}, speed=0.4)
        self._run_segment({Rv: [qr]}, {Rv: c_}, "close")
        if not u.grasped_by(o.actor, Rv):
            self.reason = "receiver did not get the object"
            return False

        # giver lets go, moves straight up and home
        qg_now = self.q_cmd.copy()
        tcp_now = (u.ik[G].fk(qg_now) * tcp_g).p
        # open only enough to let go: a full swing of the moving jaw knocked the object out of the receiver's
        # grasp (eraser, left giver: 9/16 dropped at the handover)
        o_g = self.giver_release_open(G, qg_now, Rv)
        self.diag["giver_open"] = round(o_g, 2)
        self._run_segment({G: [qg_now]}, {G: o_g}, "open")
        # back off until the open fingers are clear of the object: straight up (the object slides out between
        # them), back along the approach, or both; the move itself must stay clear of the receiver
        rh, obj = self.jaw_hulls(Rv), [self.pick_hull()]
        appr = -np.asarray(u.ik[G].fk(qg_now).to_transformation_matrix()[:3, 1])
        appr_h = np.r_[appr[:2], 0.0] / max(1e-6, np.linalg.norm(appr[:2]))
        away = None
        for off in ([0, 0, 0.06], [0, 0, 0.045], -0.06 * appr_h, -0.05 * appr_h + [0, 0, 0.03], [0, 0, 0.03]):
            q_up, _, _ = u.ik[G].solve_grasp(tcp_now + np.asarray(off), qg_now, pitches_deg=(pg, pg - 5, pg - 10, pg + 5),
                                             roll=self.giver_roll, tcp_local=tcp_g)
            if q_up is None:
                continue
            path = interp(qg_now, q_up, 0.02)
            if min(self.receiver_gap(G, q, rh, o_g) for q in path) < cfg.release_open_clear:
                continue
            if self.receiver_gap(G, q_up, obj, o_g) < cfg.close_clear:
                continue
            away = [q_up]
            break
        self.diag["giver_retreat"] = "none" if away is None else "ok"
        self._giver_home(G, away, q0, rh)
        if not u.grasped_by(o.actor, Rv):
            self.reason = "receiver dropped the object at the handover"
            return False

        return self._upright_release(Rv, tcp_r, pr, roll, Hs)

    def _upright_release(self, Rv, tcp_r, pr, roll, Hs) -> bool:
        """``Rv`` holds an upright object (side grasp at pitch ``pr``, wrist roll ``roll``): over the container,
        object bottom just above the rim (a wide box: up to box_release_max_drop above it), let go, leave."""
        u, cfg = self.u, self.cfg
        ikr = u.ik[Rv]
        o_, c_ = cfg.jaw_open, cfg.jaw_closed
        # receiver: object over the container, bottom just above the rim, then let go
        t = u.task_objs["target"]
        tc = t.actor.pose.p[0].cpu().numpy()
        qr_now = self.q_cmd.copy()
        T_tool = ikr.fk(qr_now) * tcp_r
        c3, up3, _, _ = self.hang_axis()
        bottom = c3 - Hs / 2 * up3
        b_local = T_tool.inv() * sapien.Pose(bottom)  # object bottom in the TCP frame (carried rigidly)
        up_local = T_tool.to_transformation_matrix()[:3, :3].T @ up3  # its up axis in the TCP frame
        rim = self.top + t.height
        z_bottom = rim + cfg.stick_release_clear
        q_over = q_rel = None
        cont = [self.target_hull()]
        jaw_now = float(self.qpos()[JAW[Rv]])

        def place(target, p_, q_init):
            """TCP pose at pitch ``p_`` (roll kept) that puts the object bottom at ``target``: the bottom
            turns with the gripper, so iterate on the TCP position (fixed point)."""
            goal_, q = target - (bottom - T_tool.p), q_init
            for _ in range(5):
                q, _, _ = ikr.solve_grasp(goal_, q, pitches_deg=(p_,), roll=roll, tcp_local=tcp_r)
                if q is None:
                    return None, None
                err = target - (ikr.fk(q) * tcp_r * b_local).p
                if np.abs(err).max() < 0.002:
                    return q, goal_
                goal_ = goal_ + err
            return None, None

        for _ in range(12):  # raise the release until reachable and the (tilted) jaws / camera clear the container
            target = np.array([tc[0], tc[1], z_bottom])
            # pen cup: a pitch near the receiving one (the object tilts with any change of pitch); the wide box
            # takes a tilted object too, and the receiver only reaches down to it pitched further down
            p_cands = (pr, pr - 5, pr + 5, pr - 10, pr + 10)
            if t.category == "storage_box":
                p_cands += tuple(pr + d for d in (15, 20, 25, 30, 35, 40, 45))
            # every reachable candidate (roll kept); over the pen cup the one holding the object most upright
            sols = []
            for p_rel_ in p_cands:
                q_rel_, goal_ = place(target, p_rel_, qr_now)
                if q_rel_ is None:
                    continue
                q_over_, _ = place(target + [0, 0, 0.04], p_rel_, q_rel_)
                if q_over_ is None:
                    continue
                M = (ikr.fk(q_rel_) * tcp_r).to_transformation_matrix()
                tilt = float(np.degrees(np.arccos(np.clip((M[:3, :3] @ up_local)[2], -1, 1))))
                sols.append((tilt, p_rel_, q_rel_, q_over_, goal_))
                if t.category == "storage_box":
                    break  # any reachable one: the object topples inside the wide box anyway
            q_over = q_rel = None
            if sols:
                tilt, p_over, q_rel, q_over, goal = min(sols, key=lambda x: x[0])
                self.diag["release_tilt_deg"] = round(tilt, 1)
            if q_over is None or q_rel is None:
                # out of reach this low: a wide open container (storage box) can take the object from higher up
                if z_bottom - rim + 0.01 <= (cfg.box_release_max_drop if t.category == "storage_box" else cfg.cup_release_max_drop):
                    z_bottom += 0.01
                    continue
                break
            # opening swings the moving jaw: check the release pose at the closed and the open jaw
            short = cfg.target_clear - min(self.receiver_gap(Rv, q_rel, cont, a) for a in (jaw_now, cfg.jaw_open))
            if short <= 0:
                break
            z_bottom += short + 0.003
            q_rel = None
        if q_over is None or q_rel is None:
            self.reason = "container release unreachable"
            return False
        self.diag["release_drop_cm"] = round(100 * (z_bottom - rim), 1)
        q_lift, _, _ = ikr.solve_grasp(T_tool.p + [0, 0, 0.04], qr_now, pitches_deg=(pr,), roll=roll, tcp_local=tcp_r)
        if q_lift is not None:
            self._run_segment({Rv: [q_lift]}, {}, speed=cfg.lift_speed)
        self._run_segment({Rv: [q_over]}, {}, speed=cfg.carry_speed)
        self._run_segment({Rv: [q_rel]}, {}, speed=cfg.carry_speed)
        self._run_segment({Rv: [q_rel]}, {Rv: o_}, "open")
        # leave: straight up out of the container if reachable (backing off sideways swept the tilted fingers
        # into the pen cup rim), else back along the approach; the jaw closes once clear of the container
        q_back = None
        for dz in (0.06, 0.04, 0.025):
            q_back = self.ip_line(Rv, goal, goal + [0, 0, dz], p_over, tcp_r, q_rel, step=0.01, roll=roll)
            if q_back is not None:
                break
        if q_back is None:
            q_back = ikr.solve_line(goal, -np.asarray(ikr.fk(q_rel).to_transformation_matrix()[:3, 1]), p_over, q_rel, back=0.06,
                                    roll=roll, tcp_local=tcp_r)
            q_back = None if q_back is None else [q_back]
        if q_back is not None:
            self._run_segment({Rv: q_back}, {})
        # avoid the container and the object now standing in it (a marker sticks out 4 cm above the pen cup rim:
        # the gripper swept over it on the way home and tipped the cup); double margin for the arm lagging the
        # commanded joint path on the long move home
        self._run_segment({Rv: self.home_path(Rv, self.q_cmd.copy(), cont + [self.pick_hull()], cfg.jaw_open, 2 * cfg.target_clear)}, {})
        self._run_segment({Rv: [self.q_home]}, {Rv: c_}, "close")
        return True

    # ------------------------------------------------------------------ marker -> pen cup
    def _run_marker_upright(self) -> bool:
        """The marker lies roughly along the giver's arm plane (task layout). The giver takes its far end with
        an in-plane top-down grasp, lifts, and pitches its wrist up while rising: the marker swings down and
        hangs upright from the gripper (free end first pointed back towards the shoulder). From there the
        receiver takes it like the glue stick (_receive_upright)."""
        u, cfg, rng = self.u, self.cfg, self.rng
        G = u.giver
        o = u.task_objs["pick"]
        c, ax, _ = self.obj_centre_axis()
        L, W, H = self.obj_dims()
        q0 = self.qpos()
        ikg = u.ik[G]
        sh = ikg.shoulder_xy(q0)
        h = c[:2] - sh
        h /= np.linalg.norm(h)
        e = 1.0 if ax[:2] @ h >= 0 else -1.0  # +e*ax points away from the shoulder
        d = L / 2 - cfg.marker_top_grasp
        zt = H / 2
        tcp_g = end_grasp_tcp(W, H, cfg)
        g = c + e * d * ax
        g[2] = self.top + zt
        g += rng.uniform(-cfg.pos_noise, cfg.pos_noise, 3) * [1, 1, 0]
        grasp = ikg.plan_grasp(g, q0, back=0.06, pitches_deg=(90, 85, 80, 75), tcp_local=tcp_g)
        if grasp is None:
            self.reason = "giver grasp unreachable"
            return False
        qg, q_hover, pg0 = grasp["q_grasp"], grasp["q_pre"], grasp["pitch"]
        lift = self.ip_line(G, g, g + [0, 0, cfg.lift_dz], pg0, tcp_g, qg)
        if lift is None:
            self.reason = "giver lift unreachable"
            return False
        # handover: marker hanging below the TCP (grasp marker_top_grasp below its top), bottom at the chosen height
        hang = L - cfg.marker_top_grasp
        q_h, reason = None, "giver handover pose unreachable"
        for _ in range(cfg.handover_tries):
            hc_r = np.array([rng.uniform(*cfg.upright_handover_x), rng.uniform(*cfg.upright_handover_y)])
            g_h = np.r_[u.to_world(hc_r), self.top + rng.uniform(*cfg.upright_handover_h) + hang]
            for pg_ in cfg.marker_hang_pitches:
                q_, _, _ = ikg.solve_grasp(g_h, lift[-1], pitches_deg=(pg_,), tcp_local=tcp_g)
                if q_ is None:
                    continue
                h_r = self.predict_upright_receive(G, qg, q_, tcp_g)
                if h_r is not None:
                    q_h, pg, self.recv_h = q_, pg_, h_r
                    break
                reason = "no handover the receiver can take"
            if q_h is not None:
                break
        if q_h is None:
            self.reason = reason
            return False
        swing = self.ip_cart(G, lift[-1], q_h, tcp_g, step=0.015)
        self.diag["giver_pitch"] = pg
        o_, c_ = cfg.jaw_open, cfg.jaw_closed
        self._run_segment({G: [q_hover]}, {G: o_})
        self._run_segment({G: [qg]}, {G: o_})
        self._run_segment({G: [qg]}, {G: c_}, "close")
        self._run_segment({G: lift}, {}, speed=cfg.lift_speed)
        if not u.grasped_by(o.actor, G):
            self.reason = "giver lost the marker"
            return False
        self._run_segment({G: swing}, {}, speed=cfg.marker_swing_speed)
        _, up, _, _ = self.hang_axis()
        tilt = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
        self.diag["marker_tilt_deg"] = round(tilt, 1)
        if not u.grasped_by(o.actor, G) or tilt > cfg.marker_max_tilt:
            self.reason = "marker not hanging upright"
            return False
        return self._receive_upright(G, tcp_g, pg, q0)
