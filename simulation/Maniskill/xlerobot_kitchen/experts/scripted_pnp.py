"""Scripted pick-and-place expert for the XLeKitchen-PnP* tasks.

Joint-space waypoints from IK (``ArmIK``), executed with the ``pd_joint_pos_dual_arm``
controller (absolute joint targets, i.e. exactly what is recorded as the action):

  ready -> hover -> pre-grasp -> grasp -> close -> lift -> carry -> place -> open -> retreat -> ready

Grasps are in-plane oblique grasps (5-DoF arm at a 0.92 m counter): the steepest pitch for
which grasp and pre-grasp (on the approach line) are feasible. Each segment uses a minimum-
jerk profile; speed, pauses and waypoints are randomised so demonstrations are not identical.
The grasp is verified by jaw contact after lifting; failed attempts are aborted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..kitchen_env import CONTROL_FREQ, QIDX
from ..ik import ARMS


@dataclass
class ExpertConfig:
    max_joint_speed: float = 1.0  # rad/s at speed factor 1
    speed_range: tuple = (0.7, 1.3)
    min_segment_steps: int = 8
    pause_max: int = 6  # random extra hold steps between segments
    jaw_open: float = 1.7  # rad, fully open: the moving jaw clears the grasp region (URDF 0..1.7)
    jaw_closed: float = 0.0
    hover_dz: float = 0.04
    pre_back: float = 0.07
    lift_dz: float = 0.07
    place_hover_dz: float = 0.03
    retreat_back: float = 0.08
    pos_noise: float = 0.004  # m, on grasp / place points
    close_steps: int = 12
    open_steps: int = 10
    settle_steps: int = 20
    observe_steps: int = 8  # hold still at the start (objects settle), then plan
    carry_max_dz: float = 0.15  # highest TCP height (above the counter) tried for the carry via point
    pitch_window: tuple = field(default=(0, -10, 10, -20, 20, -30, -40))


def min_jerk(n: int) -> np.ndarray:
    t = np.linspace(0, 1, n + 1)[1:]
    return 10 * t**3 - 15 * t**4 + 6 * t**5


class ScriptedPnP:
    def __init__(self, env, rng: np.random.RandomState, cfg: ExpertConfig | None = None):
        self.env = env
        self.u = env.unwrapped
        self.rng = rng
        self.cfg = cfg or ExpertConfig()
        self.reason = ""

    # ---------------------------------------------------------------- planning
    def _near_pitch(self, ik, tcp, q_init, pitch):
        pitches = tuple(p for p in (pitch + d for d in self.cfg.pitch_window) if 0 <= p <= 85)
        q, pd, appr = ik.solve_grasp(tcp, q_init, pitches_deg=pitches, tcp_local=self.tcp_local)
        return q, pd, appr

    def _pitch_of(self, ik, q) -> float:
        R = ik.fk(q).to_transformation_matrix()[:3, :3]
        return float(np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1))))  # approach = -y, pitch down

    def _cart_path(self, ik, qa, qb, step_m: float = 0.025):
        """Full-qpos waypoints from qa to qb whose TCP follows a straight line (pitch blended).

        Joint-space interpolation between distant poses can dip into the counter or sweep
        through objects; with only a few cm of clearance over containers that matters.
        Falls back to the direct move if an intermediate point has no IK solution.
        """
        pa, pb = ik.tcp(qa, self.tcp_local), ik.tcp(qb, self.tcp_local)
        n_mid = int(np.ceil(np.linalg.norm(pb - pa) / step_m)) - 1
        if n_mid <= 0:
            return [qb]
        da, db = self._pitch_of(ik, qa), self._pitch_of(ik, qb)
        out, q_prev = [], qa
        for i in range(1, n_mid + 1):
            t = i / (n_mid + 1)
            pd = da + t * (db - da)
            q, _, _ = ik.solve_grasp(pa + t * (pb - pa), q_prev, pitches_deg=(pd, pd - 10, pd + 10, pd - 20, pd + 20),
                                     tcp_local=self.tcp_local)
            if q is None:
                return [qb]
            out.append(q)
            q_prev = q
        return out + [qb]

    def plan(self):
        u, cfg, rng = self.u, self.cfg, self.rng
        arm = u.arm
        ik = u.ik[arm]
        q0 = u.agent.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
        pick = u.task_objs["pick"]
        top = u.scene_builder.counter_top_z[0]
        pp = pick.actor.pose.p[0].cpu().numpy().astype(np.float64)
        noise = lambda: rng.uniform(-cfg.pos_noise, cfg.pos_noise, 3) * [1, 1, 0.5]  # noqa: E731

        self.tcp_local = pick.tcp_local  # object centred between the pads
        g = np.array([pp[0], pp[1], u.grasp_height(pick, top)]) + noise()
        grasp = ik.plan_grasp(g, q0, back=cfg.pre_back, tcp_local=self.tcp_local)
        if grasp is None:
            self.reason = "grasp unreachable"
            return None
        pitch, appr = grasp["pitch"], grasp["approach"]
        pre_tcp = g - cfg.pre_back * appr
        q_hover, _, _ = self._near_pitch(ik, pre_tcp + [0, 0, cfg.hover_dz], grasp["q_pre"], pitch)
        q_lift, _, _ = self._near_pitch(ik, g + [0, 0, cfg.lift_dz], grasp["q_grasp"], pitch)
        place = np.asarray(u.place_point, dtype=np.float64) + noise()
        if q_hover is None:  # come straight to the pre-grasp
            q_hover = grasp["q_pre"]
        if q_lift is None:
            self.reason = "lift unreachable"
            return None
        q_place, p_pitch, p_appr = self._near_pitch(ik, place, q_lift, pitch)
        if q_place is None:
            self.reason = "place unreachable"
            return None
        q_phover, _, _ = self._near_pitch(ik, place + [0, 0, cfg.place_hover_dz], q_place, p_pitch)
        if q_phover is None:  # carry directly to the release pose
            q_phover = q_place
        q_retreat = ik.solve_line(place, p_appr, p_pitch, q_place, back=cfg.retreat_back, tcp_local=self.tcp_local)
        if q_retreat is None:
            q_retreat = q_phover

        # carry over the highest reachable via point between lift and place (other objects and
        # container rims are only a few cm below the carried object otherwise)
        carry = self._cart_path(ik, q_lift, q_phover)
        mid = 0.5 * (ik.tcp(q_lift, self.tcp_local) + ik.tcp(q_phover, self.tcp_local))
        for z in np.arange(top + cfg.carry_max_dz, mid[2], -0.01):
            q_mid, _, _ = self._near_pitch(ik, [mid[0], mid[1], z], q_lift, pitch)
            if q_mid is not None:
                carry = self._cart_path(ik, q_lift, q_mid) + self._cart_path(ik, q_mid, q_phover)
                break

        J = ik.qidx
        o, c = cfg.jaw_open, cfg.jaw_closed
        W = lambda *qs: [q[J] for q in qs]  # noqa: E731  arm-joint waypoints
        # (arm joint waypoints, jaw target, kind); approach, carry and return follow straight
        # TCP lines, the short moves near the objects are joint-space
        return [
            (W(*self._cart_path(ik, q0, q_hover)), o, "move"),
            (W(grasp["q_pre"]), o, "move"),
            (W(grasp["q_grasp"]), o, "move"),
            (W(grasp["q_grasp"]), c, "close"),
            (W(q_lift), c, "move"),
            (W(*carry), c, "move"),
            (W(q_place), c, "move"),
            (W(q_place), o, "open"),
            (W(q_retreat), o, "move"),
            (W(*self._cart_path(ik, q_retreat, q0)), c, "move"),
        ], q0, ik

    # ---------------------------------------------------------------- execution
    def run(self, max_steps: int = 600):
        """Execute in the env. Returns (success, n_steps, reason)."""
        # let freshly spawned objects settle, then plan from their actual poses
        hold = self.u.hold_action(self.u.agent.robot.get_qpos()[0].cpu().numpy())
        pre_steps = self.cfg.observe_steps + self.rng.randint(0, 6)
        for _ in range(pre_steps):
            self.env.step(hold)
        planned = self.plan()
        if planned is None:
            return False, 0, self.reason
        segments, q0, ik = planned
        u, cfg, rng = self.u, self.cfg, self.rng
        jaw_i = QIDX[ARMS[u.arm]["jaw"]]
        q_cmd = q0.copy()
        speed = cfg.max_joint_speed * rng.uniform(*cfg.speed_range) / CONTROL_FREQ
        steps, info = pre_steps, {}

        def step(q):
            nonlocal steps, info
            _, _, term, trunc, info = self.env.step(u.hold_action(q))
            steps += 1
            return steps < max_steps

        for k, (waypoints, jaw, kind) in enumerate(segments):
            start = q_cmd.copy()
            pts = [start[ik.qidx]] + list(waypoints)
            legs = np.array([np.abs(b - a).max() for a, b in zip(pts[:-1], pts[1:])])
            cum = np.concatenate([[0.0], np.cumsum(legs)])
            if kind in ("close", "open"):
                n = cfg.close_steps if kind == "close" else cfg.open_steps
            else:
                n = max(cfg.min_segment_steps, int(np.ceil(cum[-1] / speed)))
            for s in min_jerk(n):
                q_cmd = start.copy()
                if cum[-1] > 1e-9:  # position along the piecewise-linear joint path
                    d = s * cum[-1]
                    i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(legs) - 1)
                    f = (d - cum[i]) / max(legs[i], 1e-9)
                    q_cmd[ik.qidx] = pts[i] + f * (pts[i + 1] - pts[i])
                else:
                    q_cmd[ik.qidx] = pts[-1]
                q_cmd[jaw_i] = start[jaw_i] + s * (jaw - start[jaw_i])
                if not step(q_cmd):
                    return False, steps, "timeout"
            for _ in range(rng.randint(0, cfg.pause_max + 1)):
                if not step(q_cmd):
                    return False, steps, "timeout"
            if k == 3:  # closed: remember the object height
                z_closed = float(u.task_objs["pick"].actor.pose.p[0, 2])
            if k == 4:  # lifted: the object must have come up with the gripper
                rise = float(u.task_objs["pick"].actor.pose.p[0, 2]) - z_closed
                if rise < 0.5 * cfg.lift_dz:
                    return False, steps, f"not lifted ({rise:.3f} m)"
        for _ in range(cfg.settle_steps):
            if not step(q_cmd):
                break
            if bool(info["success"][0]):
                return True, steps, "ok"
        return bool(info["success"][0]), steps, "ok" if bool(info["success"][0]) else "not placed"
