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
    min_gap: float = 0.062  # TCP spacing along the object (gripper is 4.8 cm thick + clearance)
    handover_x: tuple = (0.29, 0.33)  # robot frame, object centre
    handover_y: tuple = (-0.02, 0.02)
    handover_h: tuple = (0.06, 0.08)  # object bottom above the desk (flat objects)
    stick_handover_h: tuple = (0.06, 0.075)  # glue stick bottom above the desk
    # further out than for flat objects: the receiver's side grasp needs room to back off along its
    # approach (closer in, every pre-grasp folded the arm past its limits)
    stick_handover_x: tuple = (0.34, 0.38)
    stick_top_grasp: float = 0.006  # giver TCP below the glue stick top
    stick_recv_h: float = 0.022  # receiver TCP above the stick bottom (= HandoverCupEnv.RECEIVER_GRASP_H)
    stick_pitches: tuple = (90, 85, 80, 75, 70, 65, 60, 55)  # giver grasp of the cap end
    stick_jaw_open: float = 1.0  # receiver: a thin stick needs little opening; the wide swing knocked it over
    marker_top_grasp: float = 0.02  # giver TCP from the marker end it holds (that end ends up on top)
    marker_hang_pitches: tuple = (0, 5, 10, 15, 20)  # giver pitch at the handover: 0 = marker exactly upright
    marker_swing_speed: float = 0.4
    marker_max_tilt: float = 25.0  # deg from vertical at the handover
    stick_release_clear: float = 0.006  # stick bottom above the cup rim at release (a longer drop bounced it out)
    stick_recv_margin: float = 0.012  # receiver: fixed pad 12 mm from the stick (4 mm: arm tracking error knocked it)
    recv_pitches: tuple = (25, 20, 30, 15, 35, 10, 5, 0)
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

    def ip_line(self, arm, pa, pb, pitch, tcp_local, q_init, step=0.025):
        """In-plane waypoints (fixed pitch) with the TCP on a straight line (None if infeasible)."""
        n = max(1, int(np.ceil(np.linalg.norm(np.asarray(pb) - pa) / step)))
        out, q = [], q_init
        for i in range(1, n + 1):
            q2, _, _ = self.u.ik[arm].solve_grasp(pa + i / n * (np.asarray(pb) - pa), q, pitches_deg=(pitch,), tcp_local=tcp_local)
            if q2 is None:
                return None
            out.append(q2)
            q = q2
        return out

    def pitch_of(self, arm, q) -> float:
        R = self.u.ik[arm].fk(q).to_transformation_matrix()[:3, :3]
        return float(np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1))))  # approach = -y, pitch down

    def ip_cart(self, arm, qa, qb, tcp_local, step=0.025):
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
            q2, _, _ = ik.solve_grasp(pa + t * (pb - pa), q, pitches_deg=(pd, pd - 10, pd + 10, pd - 20, pd + 20), tcp_local=tcp_local)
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
    def run(self, max_steps: int = 900):
        self.max_steps, self.steps, self.info = max_steps, 0, {}
        cfg, rng = self.cfg, self.rng
        self.speed = cfg.max_joint_speed * rng.uniform(*cfg.speed_range) / CONTROL_FREQ
        if cfg.jaw_closed is None:
            cfg.jaw_closed = float(getattr(self.u.agent, "jaw_lower", 0.0))
        self.finger_tip = FINRAY_TIP_Y if getattr(self.u.agent, "jaw_lower", 0.0) < 0 else FINGER_TIP_Y
        self.q_cmd = self.qpos()
        self.q_home = self.q_cmd.copy()
        try:
            for _ in range(cfg.observe_steps + rng.randint(0, 6)):
                self._step(self.q_cmd)
            cat, tgt = self.u.task_objs["pick"].category, self.u.task_objs["target"].category
            if cat == "glue_stick":
                ok = self._run_stick()
            elif cat == "marker" and tgt == "pen_cup":
                ok = self._run_marker_upright()
            else:
                ok = self._run_flat()
        except TimeoutError:
            return False, self.steps, "timeout"
        if not ok:
            return False, self.steps, self.reason
        for _ in range(cfg.final_settle_steps):
            self._step(self.q_cmd)
            if bool(self.info["success"][0]):
                return True, self.steps, "ok"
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
        hcs = []
        for _ in range(cfg.handover_tries):
            hc_r = np.array([rng.uniform(*cfg.handover_x), rng.uniform(*cfg.handover_y)])
            hcs.append(np.r_[u.to_world(hc_r), self.top + rng.uniform(*cfg.handover_h) + zt] + d * y_dir)
        nz = noise()
        yaw_close = np.arctan2(ax[1], ax[0]) + np.pi / 2  # closing axis across the object
        cands = []
        for e in (1.0, -1.0):
            base_turn = _wrap(np.arctan2(y_dir[1], y_dir[0]) - np.arctan2(e * ax[1], e * ax[0]))
            for k in (0, 1):
                for turn in (base_turn, base_turn - 2 * np.pi * np.sign(base_turn)):
                    cands.append((abs(turn), e, yaw_close + k * np.pi, turn))
        plan = None
        for _, e, yaw_g, turn in sorted(cands, key=lambda c_: c_[0]):
            g = c + e * d * ax
            g[2] = self.top + zt
            g += nz
            qg, ok, _ = u.ik[G].solve(tool_pose(g, top_down_rotation(yaw_g), tcp_g), q0, restarts=3)
            if not ok:
                continue
            q_hover, okh, _ = u.ik[G].solve(tool_pose(g + [0, 0, cfg.hover_dz], top_down_rotation(yaw_g), tcp_g), qg, restarts=2)
            q_lift = self.td_line(G, g, g + [0, 0, cfg.lift_dz], yaw_g, yaw_g, tcp_g, qg)
            if not okh or q_lift is None:
                continue
            for g_h in hcs:
                carry = self.td_line(G, g + [0, 0, cfg.lift_dz], g_h, yaw_g, yaw_g + turn, tcp_g, q_lift[-1])
                if carry is not None:
                    break
            if carry is None:
                continue
            plan = (qg, q_hover, q_lift, carry, yaw_g, yaw_g + turn)
            self.diag["giver_turn_deg"] = round(float(np.degrees(turn)), 1)
            break
        if plan is None:
            self.reason = "giver plan infeasible"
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
        qr, yaw_r_g = self.solve_td(Rv, r, yaw_rc, tcp_r, q_cur)
        if qr is None:
            self.reason = "receiver grasp unreachable"
            return False
        # pre-grasp: from above if the arm still reaches there, else sideways from beyond the object's
        # end (the open jaws straddle the object as the gripper slides in along its axis)
        q_rh = None
        for pre in [r + [0, 0, dz] for dz in (cfg.hover_dz, 0.04, 0.025)] + [r - e2 * ax2 * k + [0, 0, 0.008] for k in (0.06, 0.045)]:
            q_rh, ok, _ = u.ik[Rv].solve(tool_pose(pre, top_down_rotation(yaw_r_g), tcp_r), qr, restarts=3)
            if ok:
                self.diag["receiver_pre"] = "above" if pre[2] > r[2] + 0.02 else "side"
                break
            q_rh = None
        if q_rh is None:
            self.reason = "receiver pre-grasp unreachable"
            return False
        self.diag["handover_obj_tilt_deg"] = round(float(np.degrees(np.arcsin(abs(ax2[2])))), 1)
        self._run_segment({Rv: [q_rh]}, {Rv: o_})
        self._run_segment({Rv: [qr]}, {Rv: o_})
        self._run_segment({Rv: [qr]}, {Rv: c_}, "close")
        if not u.grasped_by(o.actor, Rv):
            self.reason = "receiver did not get the object"
            return False

        # giver lets go and leaves: up if the arm still reaches higher, else sideways to its own side; the
        # jaw stays open until it is home (closing on the way back dragged the object out of the receiver's
        # grasp whenever no "up" move was reachable: eraser with the left giver 0/16)
        qg_now = self.q_cmd.copy()
        tcp_now = (u.ik[G].fk(qg_now) * tcp_g).p
        away = None
        for off in [np.array([0, 0, dz]) for dz in (0.05, 0.035, 0.02)] + [0.05 * y_dir + [0, 0, 0.01], 0.05 * y_dir]:
            away = self.td_line(G, tcp_now, tcp_now + off, yaw_gh, yaw_gh, tcp_g, qg_now, step=0.01)
            if away is not None:
                break
        self.diag["giver_retreat"] = "none" if away is None else ("up" if off[2] > 0.015 and np.linalg.norm(off[:2]) < 1e-6 else "side")
        self._run_segment({G: [qg_now]}, {G: o_}, "open")
        if away is not None:
            self._run_segment({G: away}, {}, speed=0.6)
        self._run_segment({G: [q0]}, {})
        self._run_segment({G: [q0]}, {G: c_}, "close")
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
        rel = self.place_solve(Rv, tcp_r, T_obj, tc[:2], rim + cfg.release_clear, q_now, pitches)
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
        G, Rv, s = u.giver, u.receiver, u.side
        o = u.task_objs["pick"]
        c, _, up_ax = self.obj_centre_axis()
        Hs, Ws = o.hi[2] - o.lo[2], o.hi[0] - o.lo[0]
        q0 = self.qpos()
        noise = lambda: rng.uniform(-cfg.pos_noise, cfg.pos_noise, 3) * [1, 1, 0]  # noqa: E731
        tcp_g = tcp_for_width(Ws, 0.004, 0.082)
        g = c + (Hs / 2 - cfg.stick_top_grasp) * up_ax + noise()
        # In-plane grasp of the cap end, as steep as reachable (top-down is out of reach this high).
        # Keeping the pitch while lifting and carrying keeps the stick upright in the gripper.
        ikg = u.ik[G]
        grasp = ikg.plan_grasp(g, q0, back=0.06, pitches_deg=cfg.stick_pitches, tcp_local=tcp_g)
        if grasp is None:
            self.reason = "giver grasp unreachable"
            return False
        qg, q_hover, pg = grasp["q_grasp"], grasp["q_pre"], grasp["pitch"]
        lift = self.ip_line(G, g, g + [0, 0, 0.05], pg, tcp_g, qg)
        if lift is None:
            self.reason = "giver lift unreachable"
            return False
        # handover: stick bottom at the chosen height (lower if the arm does not reach)
        carry = None
        for _ in range(cfg.handover_tries):
            hc_r = np.array([rng.uniform(*cfg.stick_handover_x), rng.uniform(*cfg.handover_y)])
            bottom_h = rng.uniform(*cfg.stick_handover_h)
            for dh in (0.0, -0.01, -0.02):
                g_h = np.r_[u.to_world(hc_r), self.top + bottom_h + dh + Hs - cfg.stick_top_grasp]
                carry = self.ip_line(G, g + [0, 0, 0.05], g_h, pg, tcp_g, lift[-1])
                if carry is not None:
                    break
            if carry is not None:
                break
        if carry is None:
            self.reason = "giver handover pose unreachable"
            return False
        self.diag["giver_pitch"] = pg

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
        o_, c_ = cfg.jaw_open, cfg.jaw_closed
        c2, up2, Hs, Ws = self.hang_axis()
        bottom = c2 - Hs / 2 * up2
        r = bottom + cfg.stick_recv_h * up2
        tcp_r = tcp_for_width(Ws, cfg.stick_recv_margin, 0.082)  # fixed pad well clear while sliding in
        q_cur = self.q_cmd.copy()
        ikr = u.ik[Rv]
        # pitch: the first (preferred order) for which both the grasp and a pre-grasp backed off along
        # the approach are reachable (a near-horizontal approach backs into the folded-arm limits)
        plan = None
        for back in (0.06, 0.045, 0.035):
            plan = ikr.plan_grasp(r, q_cur, back=back, pitches_deg=cfg.recv_pitches, tcp_local=tcp_r)
            if plan is not None:
                break
        if plan is None:
            self.reason = "receiver pre-grasp unreachable"
            return False
        qr, pr, q_pre = plan["q_grasp"], plan["pitch"], plan["q_pre"]
        self.diag["receiver_pitch"] = pr
        self.diag["stick_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(up2[2], -1, 1)))), 1)
        o_s = cfg.stick_jaw_open
        self._run_segment({Rv: [self.q_cmd.copy()]}, {Rv: o_s}, "open")
        self._run_segment({Rv: self.ip_cart(Rv, self.q_cmd.copy(), q_pre, tcp_r)}, {}, speed=0.7)
        self._run_segment({Rv: self.ip_cart(Rv, q_pre, qr, tcp_r, step=0.01)}, {}, speed=0.4)
        self._run_segment({Rv: [qr]}, {Rv: c_}, "close")
        if not u.grasped_by(o.actor, Rv):
            self.reason = "receiver did not get the object"
            return False

        # giver lets go, moves straight up and home
        qg_now = self.q_cmd.copy()
        tcp_now = (u.ik[G].fk(qg_now) * tcp_g).p
        # open only enough to let go: a full swing of the moving jaw knocked the object out of the receiver's
        # grasp (eraser, left giver: 9/16 dropped at the handover)
        self._run_segment({G: [qg_now]}, {G: o_}, "open")
        q_up = None
        for dz in (0.04, 0.025):
            q_up, _, _ = u.ik[G].solve_grasp(tcp_now + [0, 0, dz], qg_now, pitches_deg=(pg, pg - 5, pg - 10), tcp_local=tcp_g)
            if q_up is not None:
                break
        if q_up is not None:
            self._run_segment({G: [q_up]}, {})
        self._run_segment({G: [q0]}, {})  # jaw open until home (see _run_flat)
        self._run_segment({G: [q0]}, {G: c_}, "close")
        if not u.grasped_by(o.actor, Rv):
            self.reason = "receiver dropped the object at the handover"
            return False

        # receiver: object over the container, bottom just above the rim, then let go
        t = u.task_objs["target"]
        tc = t.actor.pose.p[0].cpu().numpy()
        qr_now = self.q_cmd.copy()
        T_tool = ikr.fk(qr_now) * tcp_r
        c3, up3, _, _ = self.hang_axis()
        bottom = c3 - Hs / 2 * up3
        rel = bottom - T_tool.p  # stick bottom from the TCP
        z_bottom = self.top + t.height + cfg.stick_release_clear
        goal = np.array([tc[0], tc[1], z_bottom]) - rel
        q_over, p_over, _ = ikr.solve_grasp(goal + [0, 0, 0.04], qr_now, pitches_deg=(pr, pr - 10, pr + 10, pr + 20), tcp_local=tcp_r)
        q_rel, _, _ = ikr.solve_grasp(goal, q_over if q_over is not None else qr_now, pitches_deg=(p_over or pr,), tcp_local=tcp_r)
        if q_over is None or q_rel is None:
            self.reason = "container release unreachable"
            return False
        q_lift, _, _ = ikr.solve_grasp(T_tool.p + [0, 0, 0.04], qr_now, pitches_deg=(pr,), tcp_local=tcp_r)
        if q_lift is not None:
            self._run_segment({Rv: [q_lift]}, {}, speed=cfg.lift_speed)
        self._run_segment({Rv: [q_over]}, {}, speed=cfg.carry_speed)
        self._run_segment({Rv: [q_rel]}, {}, speed=cfg.carry_speed)
        self._run_segment({Rv: [q_rel]}, {Rv: o_}, "open")
        q_back = ikr.solve_line(goal, -np.asarray(ikr.fk(q_rel).to_transformation_matrix()[:3, 1]), p_over, q_rel, back=0.06, tcp_local=tcp_r)
        if q_back is not None:
            self._run_segment({Rv: [q_back]}, {})
        self._run_segment({Rv: [self.q_home]}, {Rv: c_})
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
        tcp_g = tcp_for_width(W, 0.004, max(0.082, -self.finger_tip - (zt - cfg.tip_clear)))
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
        q_h = None
        for _ in range(cfg.handover_tries):
            hc_r = np.array([rng.uniform(*cfg.stick_handover_x), rng.uniform(*cfg.handover_y)])
            g_h = np.r_[u.to_world(hc_r), self.top + rng.uniform(*cfg.stick_handover_h) + hang]
            q_h, pg, _ = ikg.solve_grasp(g_h, lift[-1], pitches_deg=cfg.marker_hang_pitches, tcp_local=tcp_g)
            if q_h is not None:
                break
        if q_h is None:
            self.reason = "giver handover pose unreachable"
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
