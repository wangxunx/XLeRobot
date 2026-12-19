"""Bimanual handover tasks at the office desk.

One arm (the giver) picks the object on its side of the desk and hands it to the other arm (the
receiver), which puts it into the container on its own side:

  XLeOffice-HandoverBox-v1        whiteboard marker / eraser (flat handover)  -> storage box
  XLeOffice-HandoverCup-v1        glue stick (upright handover)               -> pen cup
  XLeOffice-HandoverStickBox-v1   glue stick (upright handover)               -> storage box
  XLeOffice-HandoverMarkerCup-v1  whiteboard marker, swung upright by the giver -> pen cup

The giver side is drawn per episode (``giver`` option / ctor argument: left, right or random). The
episode counts as a success only if the object ended in the container *and* the handover happened:
at some step the receiver held the object while the giver did not (``handed_over`` latch), so a
giver reaching across to the container does not count.

Layout (robot frame, x forward from the base origin; the desk front edge is at x = 0.206): the
object on the giver side, the container on the receiver side, both inside the reachable strip,
checked for a valid top-down grasp (giver) and a valid release pose (receiver) by IK.
"""

from __future__ import annotations

import numpy as np
import sapien.physx as physx
import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from transforms3d.quaternions import quat2mat

from xlerobot_kitchen.geometry import yaw_quat
from xlerobot_kitchen.ik import tool_pose, top_down_rotation, tcp_for_width
from xlerobot_kitchen.tasks.base_pnp import OBJ_ANGULAR_DAMPING, OBJ_LINEAR_DAMPING, XLeKitchenPnPEnv

from .expert import HandoverConfig, end_grasp_tcp
from .objects import PARK_Z, build_object
from .office_env import XLeRobotOfficeEnv

MAX_STEPS = 900  # 30 s at 30 Hz
PRETTY = {"marker": "whiteboard marker", "eraser": "whiteboard eraser", "bread": "bread", "glue_stick": "glue stick",
          "pen_cup": "pen holder", "storage_box": "storage box"}
DESK_EDGE_X = 0.206  # robot frame (cart front 1 cm behind the edge)


class XLeOfficeHandoverEnv(XLeRobotOfficeEnv):
    PICK_GROUPS: tuple = ()
    TARGET: str = ""
    TEMPLATES = (
        "hand the {obj} over to the {receiver} hand and put it in the {target}",
        "pass the {obj} from the {giver} hand to the {receiver} hand, then place it in the {target}",
        "use both hands: give the {obj} to the {receiver} hand and put it into the {target}",
    )
    # robot-frame zones (x range, |y| range); y sign: giver side +, receiver side - (times s)
    PICK_X = (0.25, 0.38)
    PICK_Y = (0.08, 0.26)
    TARGET_X = (0.27, 0.36)
    TARGET_Y = (0.13, 0.24)
    PICK_YAW_RANGE = np.pi  # flat objects: any yaw (upright glue stick: irrelevant)
    TARGET_READY_CLEAR = 0.0  # min horizontal distance of the container from the receiver's ready TCP
    TARGET_READY_GAP = 0.0  # min clearance of the container to the receiver's ready gripper (hulls)

    def __init__(self, *args, giver="random", pick_groups=None, **kwargs):
        self.giver_mode = giver
        if pick_groups:  # restrict the pick categories (debugging / per-object collection)
            self.PICK_GROUPS = tuple(pick_groups)
        self.giver = "left"
        self.task_objs = {}
        self.objects_ok = True
        self.instruction = ""
        self.handed_over = False
        self._ik_cache = (None, None)
        super().__init__(*args, **kwargs)
        assert self.num_envs == 1, "office tasks run one env per process (CPU backend)"

    # ------------------------------------------------------------------ scene
    def _load_scene(self, options: dict):
        super()._load_scene(options)
        rng = self._batched_episode_rng[0]
        cat = self.PICK_GROUPS[rng.randint(len(self.PICK_GROUPS))]
        self.task_objs = {"pick": build_object(self.scene, "pick", cat, rng, 0),
                          "target": build_object(self.scene, "target", self.TARGET, rng, 1)}

    @property
    def receiver(self) -> str:
        return "right" if self.giver == "left" else "left"

    @property
    def side(self) -> float:  # +1: giver on the robot's left (+y)
        return 1.0 if self.giver == "left" else -1.0

    ik = XLeKitchenPnPEnv.ik
    _robot_frame = XLeKitchenPnPEnv._robot_frame
    to_world = XLeKitchenPnPEnv.to_world
    to_robot = XLeKitchenPnPEnv.to_robot
    pick_visible_from_head = XLeKitchenPnPEnv.pick_visible_from_head
    PICK_MIN_VISIBLE = XLeKitchenPnPEnv.PICK_MIN_VISIBLE

    # ------------------------------------------------------------------ episode
    def _initialize_episode(self, env_idx, options: dict):
        super()._initialize_episode(env_idx, options)
        forced = (options or {}).get("giver", self.giver_mode)
        self.giver = forced if forced in ("left", "right") else self._episode_rng.choice(["left", "right"])
        self.handed_over = False
        self.objects_ok = False
        for _ in range(6):
            if self._place_objects() and self._settle_objects() and self.robot_clear() and self.pick_visible_from_head():
                self.objects_ok = True
                break
        self.instruction = self._make_instruction() if self.objects_ok else ""

    def reset(self, seed=None, options=None):
        """Reset; rebuild (new objects) while no valid layout is found."""
        obs, info = super().reset(seed=seed, options=options)
        for k in range(1, 8):
            if self.objects_ok:
                break
            base = seed[0] if isinstance(seed, (list, tuple)) else seed
            new_seed = None if base is None else int(base) + 7919 * k
            obs, info = super().reset(seed=new_seed, options=dict(options or {}, reconfigure=True))
        else:
            if not self.objects_ok:
                raise RuntimeError("no valid handover layout after 8 rebuilds")
        return obs, info

    def _park_all(self):
        for i, o in enumerate(self.task_objs.values()):
            o.actor.set_pose(Pose.create_from_pq(p=torch.tensor([[0.0, 0.0, PARK_Z - i]])))

    def _ready_gap(self, obj, wxy, yaw, q0) -> float:
        """Clearance of the receiver's ready gripper (closed or opened for the grasp) to ``obj`` placed at
        (``wxy``, ``yaw``) on the desk (convex hulls)."""
        from xlerobot_office.expert import gripper_hulls_at, hull_from_points, hull_gap

        v = np.asarray(obj.actor.get_first_collision_mesh(to_world_frame=False).vertices)
        c, s = np.cos(yaw), np.sin(yaw)
        v = v @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [wxy[0], wxy[1], self.desk_top_z - obj.lo[2] + 0.002]
        h = hull_from_points(v)
        return min(hull_gap(g, h) for a in (0.0, 1.0) for g in gripper_hulls_at(self, self.receiver, q0, a))

    def _set_pose(self, obj, wxy, yaw):
        p = torch.tensor([[wxy[0], wxy[1], self.desk_top_z - obj.lo[2] + 0.002]], dtype=torch.float32)
        obj.actor.set_pose(Pose.create_from_pq(p=p, q=torch.tensor(np.array([yaw_quat(yaw)]), dtype=torch.float32)))
        obj.actor.set_linear_velocity(torch.zeros(1, 3))
        obj.actor.set_angular_velocity(torch.zeros(1, 3))

    def _footprint_on_desk(self, obj, wxy, yaw, margin=0.01) -> bool:
        c, s = np.cos(yaw), np.sin(yaw)
        for lx in (obj.lo[0], obj.hi[0]):
            for ly in (obj.lo[1], obj.hi[1]):
                w = wxy + np.array([c * lx - s * ly, s * lx + c * ly])
                if w[0] < margin or abs(w[1]) > 0.70 - margin:
                    return False
        return True

    def pick_grasp_tcp(self, obj, wxy, yaw) -> np.ndarray:
        """World TCP position the giver grasps at (top-down), for reachability checks."""
        return np.array([wxy[0], wxy[1], self.desk_top_z + min(obj.height * 0.5, 0.045)])

    def _place_objects(self) -> bool:
        rng = self._episode_rng
        s = self.side
        q0 = self.start_qpos().astype(np.float64)
        pick, target = self.task_objs["pick"], self.task_objs["target"]
        for _ in range(40):
            self._park_all()
            # container on the receiver side
            txy_r = np.array([rng.uniform(*self.TARGET_X), -s * rng.uniform(*self.TARGET_Y)])
            tyaw = self.to_world_yaw(rng.uniform(-np.deg2rad(20), np.deg2rad(20)))
            twxy = self.to_world(txy_r)
            if not self._footprint_on_desk(target, twxy, tyaw):
                continue
            if self.TARGET_READY_CLEAR and np.linalg.norm(twxy - self.ik[self.receiver].tcp(q0)[:2]) < self.TARGET_READY_CLEAR:
                continue  # tall container right under the receiver's ready gripper: opening the jaw knocks it over
            if self.TARGET_READY_GAP and self._ready_gap(target, twxy, tyaw, q0) < self.TARGET_READY_GAP:
                continue
            if not self.release_ok(self.release_tcp(twxy), tyaw, q0):
                continue
            # object on the giver side, clear of the container
            pxy_r = np.array([rng.uniform(*self.PICK_X), s * rng.uniform(*self.PICK_Y)])
            pwxy = self.to_world(pxy_r)
            pyaw = self._sample_pick_yaw(pwxy, rng, q0)
            if np.linalg.norm(pwxy - twxy) < pick.radius + target.radius + 0.03:
                continue
            if not self._footprint_on_desk(pick, pwxy, pyaw):
                continue
            if not self.giver_grasp_ok(pick, pwxy, pyaw, q0):
                continue
            self._set_pose(target, twxy, tyaw)
            self._set_pose(pick, pwxy, pyaw)
            return True
        self._park_all()
        return False

    def _sample_pick_yaw(self, wxy, rng, q0) -> float:
        return self.to_world_yaw(rng.uniform(-self.PICK_YAW_RANGE / 2, self.PICK_YAW_RANGE / 2))

    def giver_grasp_ok(self, obj, wxy, yaw, q0) -> bool:
        """Top-down grasp (either of the two yaws across the object) reachable for the giver."""
        g = self.pick_grasp_tcp(obj, wxy, yaw)
        return any(self.ik[self.giver].solve(tool_pose(g, top_down_rotation(yaw + np.pi / 2 + k * np.pi), tcp_for_width(0.03)), q0)[1]
                   for k in (0, 1))

    def to_world_yaw(self, yaw_robot: float) -> float:
        return yaw_robot + self._robot_frame()[1]

    def release_tcp(self, target_wxy) -> np.ndarray:
        """Rough receiver TCP position over the container (reachability check only)."""
        t = self.task_objs["target"]
        return np.array([target_wxy[0], target_wxy[1], self.desk_top_z + t.height + 0.05])

    def release_ok(self, tcp, target_yaw, q0) -> bool:
        """Receiver can hold the object top-down over the container (box: any of 4 yaws)."""
        return any(self.ik[self.receiver].solve(tool_pose(tcp, top_down_rotation(target_yaw + k * np.pi / 2), tcp_for_width(0.03)), q0)[1]
                   for k in (0, 1, 2, 3))

    SETTLE_STEPS = 120  # physics steps (240 Hz)
    SETTLE_MAX_SHIFT = 0.02

    def _settle_objects(self) -> bool:
        bodies = {k: o.actor._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent) for k, o in self.task_objs.items()}
        p0 = {k: o.actor.pose.p[0].cpu().numpy().copy() for k, o in self.task_objs.items()}
        for b in bodies.values():
            b.set_linear_damping(20.0)
            b.set_angular_damping(20.0)
        self.pinned_physics_steps(self.SETTLE_STEPS)
        for b in bodies.values():
            b.set_linear_damping(OBJ_LINEAR_DAMPING)
            b.set_angular_damping(OBJ_ANGULAR_DAMPING)
            b.set_linear_velocity(np.zeros(3))
            b.set_angular_velocity(np.zeros(3))
        for k, o in self.task_objs.items():
            if np.linalg.norm(o.actor.pose.p[0].cpu().numpy()[:2] - p0[k][:2]) > self.SETTLE_MAX_SHIFT:
                return False
        return self._upright_ok()

    def _upright_ok(self) -> bool:
        return all(quat2mat(o.actor.pose.q[0].cpu().numpy())[2, 2] > np.cos(np.deg2rad(10)) for o in self.task_objs.values())

    def _make_instruction(self) -> str:
        tpl = self.TEMPLATES[self._episode_rng.randint(len(self.TEMPLATES))]
        return tpl.format(obj=PRETTY[self.task_objs["pick"].category], target=PRETTY[self.TARGET],
                          giver=self.giver, receiver=self.receiver)

    # ------------------------------------------------------------------ evaluation
    def _in_target(self) -> bool:
        raise NotImplementedError

    def evaluate(self):
        pick = self.task_objs["pick"].actor
        g = self.grasped_by(pick, self.giver)
        r = self.grasped_by(pick, self.receiver)
        if r and not g:
            self.handed_over = True
        p = pick.pose.p[0].cpu().numpy()
        static = float(torch.linalg.norm(pick.linear_velocity[0])) < 0.05
        in_target = self._in_target()
        success = in_target and self.handed_over and not (g or r) and static
        dev = self.device
        return dict(success=torch.tensor([success], device=dev), fail=torch.tensor([bool(p[2] < self.desk_top_z - 0.05)], device=dev),
                    in_target=torch.tensor([in_target], device=dev), handed_over=torch.tensor([self.handed_over], device=dev),
                    giver_grasp=torch.tensor([g], device=dev), receiver_grasp=torch.tensor([r], device=dev))

    def _get_obs_extra(self, info: dict):
        if "state" not in self.obs_mode:
            return dict()
        return {f"{k}_pose": o.actor.pose.raw_pose for k, o in self.task_objs.items()}

    def episode_metadata(self) -> dict:
        return dict(instruction=self.instruction, giver=self.giver, receiver=self.receiver, desk_top_z=self.desk_top_z,
                    head_tilt=round(getattr(self, "episode_head_tilt", self.head_tilt), 4),
                    robot_pose=self.agent.robot.pose.raw_pose[0].cpu().numpy().round(4).tolist(),
                    objects={k: dict(category=o.category, model=o.model) for k, o in self.task_objs.items()})

    def _obj_local(self, name, world_p):
        a = self.task_objs[name].actor
        R, t = quat2mat(a.pose.q[0].cpu().numpy()), a.pose.p[0].cpu().numpy()
        return R.T @ (np.asarray(world_p) - t)


# ---------------------------------------------------------------------- composable task parts
class _BoxTarget:
    TARGET = "storage_box"

    def _in_target(self) -> bool:
        t = self.task_objs["target"]
        c = self.task_objs["pick"]
        pc = c.actor.pose.p[0].cpu().numpy()
        R = quat2mat(c.actor.pose.q[0].cpu().numpy())
        centre = R @ (0.5 * (c.lo + c.hi)) + pc
        loc = self._obj_local("target", centre)
        inside = abs(loc[0]) < (t.hi[0] - t.lo[0]) / 2 - 0.005 and abs(loc[1]) < (t.hi[1] - t.lo[1]) / 2 - 0.005
        return bool(inside and t.lo[2] < loc[2] < t.hi[2])


class _CupTarget:
    TARGET = "pen_cup"
    # the 11 cm cup reaches up to the ready grippers (12 cm above the desk): the receiver opening its jaw
    # knocked it over in every early episode. Keep it out from under the gripper; wider zone to compensate.
    TARGET_READY_CLEAR = 0.09
    # the receiver's ready gripper (wrist, open jaw) stood within millimetres of the cup in a third of the
    # layouts that passed the TCP-distance rule: it could not move off without touching the cup
    TARGET_READY_GAP = 0.02
    TARGET_X = (0.24, 0.40)
    TARGET_Y = (0.08, 0.30)

    def _in_target(self) -> bool:
        t = self.task_objs["target"]
        c = self.task_objs["pick"]
        pc = c.actor.pose.p[0].cpu().numpy()
        R = quat2mat(c.actor.pose.q[0].cpu().numpy())
        centre = R @ (0.5 * (c.lo + c.hi)) + pc
        loc = self._obj_local("target", centre)
        r_in = (t.hi[0] - t.lo[0]) / 2 - 0.004
        return bool(np.hypot(loc[0], loc[1]) < r_in and t.lo[2] < loc[2] < t.hi[2])


class _UprightReceive:
    """The receiver takes the upright object near its bottom with a side grasp (expert._receive_upright) and
    lets it drop into the container from above the rim. Layout check: the receiver reaches the release with
    one of its (level-first) receiving pitches and some release height the expert allows, as the expert
    plans it (expert HandoverConfig)."""

    def release_ok(self, tcp, target_yaw, q0) -> bool:
        cfg = HandoverConfig()
        t, p = self.task_objs["target"], self.task_objs["pick"]
        max_drop = cfg.box_release_max_drop if t.category == "storage_box" else cfg.cup_release_max_drop
        tcp_r = tcp_for_width(p.width, cfg.stick_recv_margin, 0.082)
        for drop in np.arange(cfg.stick_release_clear, max_drop + 1e-6, 0.01):
            g = np.array([tcp[0], tcp[1], self.desk_top_z + t.height + drop + cfg.recv_heights[0]])
            if self.ik[self.receiver].solve_grasp(g, q0, pitches_deg=cfg.recv_pitches, tcp_local=tcp_r)[0] is not None:
                return True
        return False


class _StickPick:
    """Glue stick standing on its base: the giver takes the cap end with a steep in-plane grasp."""
    PICK_GROUPS = ("glue_stick",)
    PICK_YAW_RANGE = 2 * np.pi

    def pick_grasp_tcp(self, obj, wxy, yaw):
        return np.array([wxy[0], wxy[1], self.desk_top_z + obj.height - HandoverConfig.stick_top_grasp])

    def giver_grasp_ok(self, obj, wxy, yaw, q0) -> bool:
        """In-plane grasp of the cap end with a 6 cm pre-grasp at any of the giver's roll candidates, exactly
        as the expert plans it (same TCP depth, pitches, rolls)."""
        cfg = HandoverConfig()
        g = self.pick_grasp_tcp(obj, wxy, yaw)
        tcp = tcp_for_width(obj.width, 0.004, cfg.stick_giver_depth)
        return any(self.ik[self.giver].plan_grasp(g, q0, back=0.06, pitches_deg=cfg.stick_pitches, roll=r, tcp_local=tcp) is not None
                   for r in cfg.stick_giver_rolls)


class _MarkerUprightPick:
    """Marker / eraser lying roughly along the giver's arm plane (+-15 deg): the giver takes its far end
    top-down and swings it upright (expert._run_marker_upright)."""
    PICK_GROUPS = ("marker",)
    PICK_X = (0.24, 0.32)
    MARKER_YAW_JITTER = np.deg2rad(15)
    MARKER_TOP_GRASP = 0.02  # = expert HandoverConfig.marker_top_grasp

    def _sample_pick_yaw(self, wxy, rng, q0) -> float:
        h = np.asarray(wxy) - self.ik[self.giver].shoulder_xy(q0)
        return float(np.arctan2(h[1], h[0]) + rng.uniform(-self.MARKER_YAW_JITTER, self.MARKER_YAW_JITTER) + rng.choice([0.0, np.pi]))

    def giver_grasp_ok(self, obj, wxy, yaw, q0) -> bool:
        ik = self.ik[self.giver]
        u = np.array([np.cos(yaw), np.sin(yaw)])
        if u @ (np.asarray(wxy) - ik.shoulder_xy(q0)) < 0:
            u = -u
        L = obj.hi[0] - obj.lo[0]
        g = np.r_[np.asarray(wxy) + (L / 2 - self.MARKER_TOP_GRASP) * u, self.desk_top_z + obj.height / 2]
        tcp = end_grasp_tcp(obj.hi[1] - obj.lo[1], obj.height, HandoverConfig())  # as the expert grasps it
        return ik.plan_grasp(g, q0, back=0.06, pitches_deg=(90, 85, 80, 75), tcp_local=tcp) is not None


# ---------------------------------------------------------------------- tasks
@register_env("XLeOffice-HandoverBox-v1", max_episode_steps=MAX_STEPS, asset_download_ids=["xlerobot"])
class HandoverBoxEnv(_MarkerUprightPick, _UprightReceive, _BoxTarget, XLeOfficeHandoverEnv):
    # marker only (2026-12-19): under the real joint limits the eraser (and the glue stick tasks below) could
    # not be handed over in the air without touching (flat handover: a wrist would roll ~180 deg, beyond the
    # calibrated +-90; upright: the short / thick object hits the receiver's palm or the giver's fingers)
    PICK_GROUPS = ("marker",)


@register_env("XLeOffice-HandoverCup-v1", max_episode_steps=MAX_STEPS, asset_download_ids=["xlerobot"])
class HandoverCupEnv(_StickPick, _UprightReceive, _CupTarget, XLeOfficeHandoverEnv):
    """Glue stick -> pen cup. NOT executable within the real robots' joint ranges (see HandoverBoxEnv); kept
    for the data collected before 2026-12-19."""


@register_env("XLeOffice-HandoverStickBox-v1", max_episode_steps=MAX_STEPS, asset_download_ids=["xlerobot"])
class HandoverStickBoxEnv(_StickPick, _UprightReceive, _BoxTarget, XLeOfficeHandoverEnv):
    """Glue stick -> storage box. NOT executable within the real robots' joint ranges (see HandoverBoxEnv)."""


@register_env("XLeOffice-HandoverMarkerCup-v1", max_episode_steps=MAX_STEPS, asset_download_ids=["xlerobot"])
class HandoverMarkerCupEnv(_MarkerUprightPick, _UprightReceive, _CupTarget, XLeOfficeHandoverEnv):
    pass
