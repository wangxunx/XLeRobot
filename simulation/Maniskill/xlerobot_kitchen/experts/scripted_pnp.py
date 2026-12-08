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
from ..ik import ARMS, grasp_rotation, tcp_for_object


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
    retreat_up: float = 0.06
    pos_noise: float = 0.004  # m, on grasp / place points
    close_steps: int = 12
    grip_settle_steps: int = 8  # hold after closing so the grip force builds up
    # object centre along the approach axis (m); None = from the width (ik.tcp_for_width).
    # Grasp-only sweep (40 seeds/task): bread/fruit lift 70/80 % (auto) -> 88/85 % (0.082);
    # cups are tall and do best with the width rule (70 % vs 55 %).
    tcp_depth: float | None = 0.082
    tcp_depth_auto_for: tuple = ("mug", "coffee_cup", "cup", "milk")
    tcp_margin: float = 0.004  # gap between the object and the fixed pad before closing
    grasp_h_frac: float | None = None  # None: env rule (ik.grasp_height_for); else fraction of the height ...
    grasp_h_max: float = 0.045  # ... capped (m above the counter)
    stop_after_lift: bool = False  # evaluation of grasping only
    upright_categories: tuple = ("mug", "coffee_cup", "cup", "milk")  # release pitch chosen to put them down upright
    lift_speed: float = 0.5  # speed factor for the lift segment
    carry_speed: float = 0.6  # speed factor for carry + set-down (fingertip grasps slip under acceleration)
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
        self.diag = {}
        self.grasp_pitch = None
        self.place_pitch = None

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

        self.tcp_local = tcp_for_object(pick.category, pick.width, cfg.tcp_margin, cfg.tcp_depth,
                                        cfg.tcp_depth_auto_for)  # object between the pads
        gh = (u.grasp_height(pick, top) - top if cfg.grasp_h_frac is None
              else min(cfg.grasp_h_frac * pick.height, cfg.grasp_h_max))  # override for sweeps
        g = np.array([pp[0], pp[1], top + gh]) + noise()
        grasp = ik.plan_grasp(g, q0, back=cfg.pre_back, tcp_local=self.tcp_local)
        if grasp is None:
            self.reason = "grasp unreachable"
            return None
        pitch, appr = grasp["pitch"], grasp["approach"]
        self.grasp_pitch = pitch
        pre_tcp = g - cfg.pre_back * appr
        q_hover, _, _ = self._near_pitch(ik, pre_tcp + [0, 0, cfg.hover_dz], grasp["q_pre"], pitch)
        q_lift, _, _ = self._near_pitch(ik, g + [0, 0, cfg.lift_dz], grasp["q_grasp"], pitch)
        place = np.asarray(u.place_point, dtype=np.float64) + noise()
        if q_hover is None:  # come straight to the pre-grasp
            q_hover = grasp["q_pre"]
        if q_lift is None:
            self.reason = "lift unreachable"
            return None
        self._q0, self._ik, self._top, self._place = q0, ik, top, place
        place_segs = self._plan_place(q_lift, (pitch, pitch - 10, pitch + 10))
        if place_segs is None:
            self.reason = "place unreachable"
            return None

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
        ] + place_segs, q0, ik

    def _plan_place(self, q_lift, pitches):
        """Segments from the lifted pose to the end: carry, place, open, retreat, return.

        ``pitches`` (deg) are tried in order for the release pose: the object turns with the
        gripper, so the release pitch decides how the object is put down.
        """
        cfg, ik, q0, top, place = self.cfg, self._ik, self._q0, self._top, self._place
        pitches = tuple(p for p in pitches if 0 <= p <= 85)
        q_place, p_pitch, p_appr = ik.solve_grasp(place, q_lift, pitches_deg=pitches, tcp_local=self.tcp_local)
        if q_place is None:
            return None
        q_phover, _, _ = self._near_pitch(ik, place + [0, 0, cfg.place_hover_dz], q_place, p_pitch)
        if q_phover is None:  # carry directly to the release pose
            q_phover = q_place
        q_retreat = ik.solve_line(place, p_appr, p_pitch, q_place, back=cfg.retreat_back, tcp_local=self.tcp_local)
        if q_retreat is None:
            q_retreat = q_phover
        # then straight up, clear of the container and the released object
        q_up = None
        r_tcp = ik.tcp(q_retreat, self.tcp_local)
        for dz in (cfg.retreat_up, cfg.retreat_up / 2):
            q_up, _, _ = self._near_pitch(ik, r_tcp + [0, 0, dz], q_retreat, p_pitch)
            if q_up is not None:
                break
        if q_up is None:
            q_up = q_retreat
        # carry over the highest reachable via point between lift and place (other objects and
        # container rims are only a few cm below the carried object otherwise)
        carry = self._cart_path(ik, q_lift, q_phover)
        mid = 0.5 * (ik.tcp(q_lift, self.tcp_local) + ik.tcp(q_phover, self.tcp_local))
        for z in np.arange(top + cfg.carry_max_dz, mid[2], -0.01):
            q_mid, _, _ = self._near_pitch(ik, [mid[0], mid[1], z], q_lift, p_pitch)
            if q_mid is not None:
                carry = self._cart_path(ik, q_lift, q_mid) + self._cart_path(ik, q_mid, q_phover)
                break
        self.place_pitch = p_pitch
        J = ik.qidx
        o, c = cfg.jaw_open, cfg.jaw_closed
        W = lambda *qs: [q[J] for q in qs]  # noqa: E731
        return [
            (W(*carry), c, "move"),
            (W(q_place), c, "move"),
            (W(q_place), o, "open"),
            (W(q_retreat), o, "move"),
            (W(*self._cart_path(ik, q_retreat, q_up)), o, "move"),
            # back to ready with the jaw still open: a closing moving jaw sweeps towards the
            # finger tips and knocked released objects out of the bowl / off the plate
            (W(*self._cart_path(ik, q_up, q0)), o, "move"),
            (W(q0), c, "close_end"),
        ]

    def _upright_pitch_order(self, q_now):
        """Release pitches sorted by how upright the held object would end up.

        The rotary jaw tilts tall objects about the closing axis while closing; a 5-DoF arm can
        undo exactly that tilt with the release pitch.
        """
        from transforms3d.quaternions import quat2mat

        ik, pick = self._ik, self.u.task_objs["pick"]
        R_now = ik.fk(q_now).to_transformation_matrix()[:3, :3]
        R_rel = R_now.T @ quat2mat(pick.actor.pose.q[0].cpu().numpy())  # object in the gripper
        h = ik._plane_dir(self._place, q_now, self.tcp_local)
        g = self.grasp_pitch
        cands = [p for p in range(g - 40, g + 41, 5) if 0 <= p <= 85]
        up = {p: (grasp_rotation(h, np.deg2rad(p)) @ R_rel)[2, 2] for p in cands}
        return tuple(sorted(cands, key=lambda p: -up[p])), up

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
        pick, tgt = u.task_objs["pick"], u.task_objs["target"]
        tgt_p0 = tgt.actor.pose.p[0].cpu().numpy().copy()
        self.diag = dict(arm=u.arm, pick=pick.category, width=round(pick.width, 3), pitch=self.grasp_pitch)

        def obj_in_tool(q):  # object centre in the planned TCP frame (m)
            T = ik.fk(q) * self.tcp_local
            return np.round((T.inv() * __import__("sapien").Pose(pick.actor.pose.p[0].cpu().numpy())).p, 3).tolist()

        def tilt():
            from transforms3d.quaternions import quat2mat
            return round(float(np.degrees(np.arccos(np.clip(quat2mat(pick.actor.pose.q[0].cpu().numpy())[2, 2], -1, 1)))), 1)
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
            if kind in ("close", "open", "close_end"):
                n = cfg.open_steps if kind == "open" else cfg.close_steps
            else:
                seg_speed = speed * (cfg.lift_speed if k == 4 else cfg.carry_speed if k in (5, 6) else 1.0)
                n = max(cfg.min_segment_steps, int(np.ceil(cum[-1] / seg_speed)))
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
            extra = cfg.grip_settle_steps if kind == "close" else 0
            for _ in range(extra + rng.randint(0, cfg.pause_max + 1)):
                if not step(q_cmd):
                    return False, steps, "timeout"
            qa = u.agent.robot.get_qpos()[0].cpu().numpy().astype(np.float64)
            if k == 2:  # at the grasp pose, jaw open
                self.diag["obj_in_tool_grasp"] = obj_in_tool(qa)
            if k == 3:  # closed: remember the object height
                z_closed = float(pick.actor.pose.p[0, 2])
                self.diag["jaw_closed"] = round(float(qa[jaw_i]), 3)
            if k == 4:  # lifted: the object must have come up with the gripper
                rise = float(pick.actor.pose.p[0, 2]) - z_closed
                self.diag["rise"] = round(rise, 3)
                if rise < 0.5 * cfg.lift_dz:
                    return False, steps, f"not lifted ({rise:.3f} m)"
                if cfg.stop_after_lift:
                    return True, steps, "lifted"
                if pick.category in cfg.upright_categories:  # re-plan the release to put it down upright
                    order, up = self._upright_pitch_order(qa)
                    replanned = self._plan_place(qa, order[:6])
                    if replanned is not None:
                        segments[5:] = replanned
                        self.diag["upright_pitch"] = self.place_pitch
                        self.diag["pred_up"] = round(float(up[self.place_pitch]), 3)
            if k == 6:  # at the release pose, still closed
                pp = pick.actor.pose.p[0].cpu().numpy()
                self.diag["obj_in_tool_release"] = obj_in_tool(qa)
                self.diag["release_err_xy"] = round(float(np.linalg.norm(pp[:2] - np.asarray(u.place_point)[:2])), 3)
                self.diag["tilt_release"] = tilt()
                self.diag["target_moved"] = round(float(np.linalg.norm(tgt.actor.pose.p[0].cpu().numpy()[:2] - tgt_p0[:2])), 3)
        ok = False
        for _ in range(cfg.settle_steps):
            if not step(q_cmd):
                break
            if bool(info["success"][0]):
                ok = True
                break
        pp = pick.actor.pose.p[0].cpu().numpy()
        self.diag.update(final_err_xy=round(float(np.linalg.norm(pp[:2] - np.asarray(u.place_point)[:2])), 3),
                         tilt_final=tilt(), on_target=bool(info.get("on_target", [False])[0]),
                         grasped_final=bool(info.get("is_grasped", [False])[0]))
        return ok, steps, "ok" if ok else "not placed"
