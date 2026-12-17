"""XLeRobot in RoboCasa kitchens (ManiSkill, CPU sim backend).

``XLeKitchen-Empty-v1`` is the bare scene (robot parked at a counter, no task objects).
Task envs in ``xlerobot_kitchen.tasks`` subclass ``XLeRobotKitchenEnv``.
"""

from __future__ import annotations

import os

import numpy as np
import sapien
import torch
import mani_skill.envs.tasks.mobile_manipulation.robocasa.kitchen as rc_kitchen
from mani_skill.envs.tasks.mobile_manipulation.robocasa.kitchen import RoboCasaKitchenEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import SimConfig

from . import robot as _robot  # noqa: F401  (registers the xlerobot_front agent)
from .scene_builder import ROBOT_UID, XLE_UIDS, XLeRobotRoboCasaSceneBuilder
import mani_skill.envs.utils.system.backend as _ms_backend

# AMD GPUs are selected by PCI bus ("pci:43" = 0000:43:00.0) since CUDA is unavailable;
# mani_skill 3.0.1 splits the backend string on ":" and would drop the bus, so keep "pci:*" whole.
_orig_parse_backend_device_id = _ms_backend.parse_backend_device_id


def _parse_backend_device_id(backend):
    if isinstance(backend, str) and backend.startswith("pci:"):
        return backend, None
    return _orig_parse_backend_device_id(backend)


_ms_backend.parse_backend_device_id = _parse_backend_device_id

# mani_skill 3.0.1's MJCF loader ignores <mesh refquat/refpos> ("# TODO refquat"). Many RoboCasa
# objaverse objects use it (all bananas and pears, most lemons / mugs / croissants, ...), so their meshes
# were loaded in the wrong orientation: bananas standing on end, mugs on their side, and - with our proxy
# container collisions, which follow the model's sites - plates rendered upright while physically flat.
# MuJoCo semantics: vertices are shifted by -refpos and rotated by conj(refquat), i.e. the geom pose is
# composed with the inverse reference pose. Done by rewriting the geom's pos/quat for the call.
import importlib  # noqa: E402

_ms_mjcf = importlib.import_module("mani_skill.utils.building._mjcf_loader")
from transforms3d import quaternions as _tq  # noqa: E402

_orig_build_geom = _ms_mjcf.MJCFLoader._build_geom


def _build_geom_with_refquat(self, geom, builder, defaults):
    mesh = geom.attrib.get("mesh")
    ma = self._meshes[mesh].attrib if mesh and mesh in self._meshes else {}
    if "refquat" not in ma and "refpos" not in ma:
        return _orig_build_geom(self, geom, builder, defaults)
    q_ref = np.fromstring(ma.get("refquat", "1 0 0 0"), sep=" ")
    q_ref = q_ref / np.linalg.norm(q_ref)
    scale = np.fromstring(ma.get("scale", "1 1 1"), sep=" ")
    p_ref = np.fromstring(ma.get("refpos", "0 0 0"), sep=" ") * scale
    q_geom = _ms_mjcf._parse_orientation(geom.attrib, self._use_degrees, self._euler_seq)
    p_geom = np.fromstring(geom.attrib.get("pos", "0 0 0"), sep=" ")
    q_inv = _tq.qinverse(q_ref)
    q_new = _tq.qmult(q_geom, q_inv)
    p_new = p_geom + _tq.rotate_vector(-_tq.rotate_vector(p_ref, q_inv), q_geom)
    saved = dict(geom.attrib)
    for k in ("euler", "axisangle", "xyaxes", "zaxis"):
        geom.attrib.pop(k, None)
    geom.attrib["quat"] = " ".join(f"{v:.10g}" for v in q_new)
    geom.attrib["pos"] = " ".join(f"{v:.10g}" for v in p_new)
    try:
        return _orig_build_geom(self, geom, builder, defaults)
    finally:
        geom.attrib.clear()
        geom.attrib.update(saved)


_ms_mjcf.MJCFLoader._build_geom = _build_geom_with_refquat

# Active-joint order of the xlerobot articulation (mani_skill 3.0.1):
QPOS_NAMES = [
    "root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint",
    "Rotation", "Rotation_2", "head_pan_joint",
    "Pitch", "Pitch_2", "head_tilt_joint",
    "Elbow", "Elbow_2", "Wrist_Pitch", "Wrist_Pitch_2", "Wrist_Roll", "Wrist_Roll_2",
    "Jaw", "Jaw_2",
]
QIDX = {n: i for i, n in enumerate(QPOS_NAMES)}
ARM1 = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]  # right arm (y < 0)
ARM2 = ["Rotation_2", "Pitch_2", "Elbow_2", "Wrist_Pitch_2", "Wrist_Roll_2"]  # left arm

# Start pose for the front-mount robot (IK, see scripts/check_scene.py): TCPs at
# (x=0.24, y=-/+0.16, z=1.04) in the base frame, 30 deg approach, i.e. ~12 cm above a 0.92 m
# counter just past its edge. Left arm = right arm with the pan negated. The two SO-101 arms are
# identical copies, not mirror images: negating the wrist roll as well (as v1/v2 data did) turns
# the left gripper upside down (wrist camera underneath), and every left-arm grasp then started
# with a 180 deg wrist flip to reach the camera-on-top grasp the IK solves for.
# The stock "rest" keyframe folds the arms into the arm bases (self-collision) and, with the
# front mount, into the counter.
_READY_RIGHT = dict(Rotation=0.114, Pitch=2.326, Elbow=1.070, Wrist_Pitch=1.779, Wrist_Roll=1.571)
READY_ARMS = {**_READY_RIGHT, **{f"{k}_2": (-v if k == "Rotation" else v) for k, v in _READY_RIGHT.items()}}

# Height of the work surface the robot is set up for. RoboCasa counters are 0.92 m; the real
# robot works at a 0.73-0.75 m desk. With XLE_WORK_HEIGHT (or work_height=) the robot is lifted
# by (counter top - work height), so robot <-> counter geometry (arm reach, head-camera view)
# equals the real setup while the kitchens stay as they are. None = robot on the kitchen floor
# (v1-v3 data). Ready poses keep the TCPs 12 cm above the work surface (same IK recipe).
WORK_HEIGHT = float(os.environ["XLE_WORK_HEIGHT"]) if os.environ.get("XLE_WORK_HEIGHT") else None
# Per-episode uniform jitter of the head tilt (deg): the real head servo never parks at exactly the
# same angle. Drawn at reset, so it is part of the recorded state (replays reproduce it).
HEAD_TILT_JITTER_DEG = float(os.environ.get("XLE_HEAD_TILT_JITTER_DEG", "0"))
READY_RIGHT_BY_WORK_HEIGHT = {
    None: _READY_RIGHT,
    # 0.74 m desk: TCP (0.24, -0.16) in the base frame, 12 cm above the desk, 50 deg approach
    # (30 deg is out of reach this low; ArmIK.solve_grasp, /tmp-free recipe in check_scene.py)
    0.74: dict(Rotation=0.114, Pitch=3.104, Elbow=2.714, Wrist_Pitch=1.262, Wrist_Roll=1.571),
}


# SO-101 arms (robot.ARMS == "so101", XLE_HW=xle040): joint zeros/directions follow so101_new_calib, and
# the arm plane is offset 1.8 cm from the pan axis, so the two (identical) arms are not mirror images in
# joint space: both solved with ArmIK.solve_grasp. TCP (0.32, -/+0.16) in the base frame, 12 cm above
# the work surface, 50 deg approach (the pan axes sit at x = 0.156, so 0.24 is too close to reach).
READY_SO101_BY_WORK_HEIGHT = {
    0.74: dict(Rotation=0.079, Pitch=-1.134, Elbow=1.090, Wrist_Pitch=0.917, Wrist_Roll=-1.522,
               Rotation_2=-0.224, Pitch_2=-1.134, Elbow_2=1.090, Wrist_Pitch_2=0.917, Wrist_Roll_2=-1.522),
}


def _nearest(table, work_height):
    keys = [k for k in table if k is not None and abs(k - work_height) <= 0.015]
    if not keys:
        raise ValueError(f"no ready pose for work height {work_height} m (have {list(table)})")
    return table[min(keys, key=lambda k: abs(k - work_height))]


def ready_arms(work_height):
    if _robot.ARMS == "so101":
        if work_height is None:
            raise ValueError("SO-101 arms (XLE_HW=xle040) need a work height (XLE_WORK_HEIGHT)")
        return dict(_nearest(READY_SO101_BY_WORK_HEIGHT, work_height))
    right = READY_RIGHT_BY_WORK_HEIGHT[None] if work_height is None else _nearest(READY_RIGHT_BY_WORK_HEIGHT, work_height)
    return {**right, **{f"{k}_2": (-v if k == "Rotation" else v) for k, v in right.items()}}

CONTROL_FREQ = 30  # matches the LeRobot dataset fps
SIM_FREQ = 120

BASE_JOINTS = ["root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint"]
# Velocity drive of the virtual base joints. The stock agent uses damping=1e3/force 500,
# which lets arm-counter contact shove the cart around; real carts do not slide like that.
BASE_DRIVE_DAMPING = 1e6
BASE_DRIVE_FORCE = 1e7
JAW_RANGE = (0.0, 1.7)  # URDF limits of Jaw / Jaw_2
# Jaw drive. The stock agent uses stiffness 50 / damping 100, a ~2 s time constant: the jaw
# is still mostly closed when the gripper reaches the object and shoves it away. The real
# STS3215 opens/closes in a fraction of a second; keep the 2.8 N*m limit (~ its stall torque).
JAW_DRIVE = dict(stiffness=50.0, damping=2.0, force_limit=2.8)
GRIPPER_ACTION_SCALE = 20.0  # stock gripper controller maps action [-1, 1] -> target [-20, 20] rad


@register_env("XLeKitchen-Empty-v1", max_episode_steps=600, asset_download_ids=["RoboCasa", "xlerobot"])
class XLeRobotKitchenEnv(RoboCasaKitchenEnv):
    SUPPORTED_ROBOTS = list(XLE_UIDS)
    SUPPORTED_REWARD_MODES = ["none", "sparse"]

    def __init__(
        self,
        *args,
        robot_uids=ROBOT_UID,
        robot_pose_jitter=(0.02, np.deg2rad(3.0)),
        work_height=WORK_HEIGHT,
        along_counter_range=0.25,
        head_tilt=0.8,  # rad, positive looks down; 0.8 centres the reachable counter strip
        **kwargs,
    ):
        self.robot_pose_jitter = robot_pose_jitter
        self.work_height = work_height
        self.head_tilt = head_tilt
        self._builder_kwargs = dict(along_counter_range=along_counter_range)
        kwargs.setdefault("layout_ids", -2)  # no islands / wall stacks: plain counters
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ---- config --------------------------------------------------------------------------
    @property
    def _default_sim_config(self):
        return SimConfig(spacing=8, sim_freq=SIM_FREQ, control_freq=CONTROL_FREQ)

    @property
    def _default_sensor_configs(self):
        # robot cameras (fetch_head / fetch_*_arm_camera) come from the agent
        return []

    @property
    def _default_human_render_camera_configs(self):
        # third-person view mounted on the robot base: behind-left, looking at the counter
        pose = sapien_utils.look_at([-0.35, 0.75, 1.45], [0.32, 0.0, 0.95])
        return CameraConfig("render_camera", pose, 640, 480, np.deg2rad(60), 0.01, 100,
                            mount=self.agent.base_link)

    # ---- scene ---------------------------------------------------------------------------
    def _load_scene(self, options: dict):
        # RoboCasaKitchenEnv._load_scene instantiates RoboCasaSceneBuilder by module-global
        # name; swap in the xlerobot-aware builder for the duration of the call.
        orig = rc_kitchen.RoboCasaSceneBuilder
        rc_kitchen.RoboCasaSceneBuilder = lambda env: XLeRobotRoboCasaSceneBuilder(env, **self._builder_kwargs)
        try:
            super()._load_scene(options)
        finally:
            rc_kitchen.RoboCasaSceneBuilder = orig

    def reset(self, seed=None, options=None):
        """Reset; rebuild the kitchen (new seed) while the scene is unusable (see ``_scene_ok``)."""
        obs, info = super().reset(seed=seed, options=options)
        for k in range(1, 11):
            if self._scene_ok():
                break
            base = seed[0] if isinstance(seed, (list, tuple)) else seed
            new_seed = None if base is None else int(base) + 7919 * k
            obs, info = super().reset(seed=new_seed, options=dict(options or {}, reconfigure=True))
        else:
            raise RuntimeError("could not place xlerobot at a counter after 10 kitchen rebuilds")
        return obs, info

    def _scene_ok(self) -> bool:
        """Robot found its counter. Task envs extend this (object layout found)."""
        return all(getattr(self.scene_builder, "placement_ok", [True]))

    def pinned_physics_steps(self, steps: int):
        """Raw physics steps with every robot joint pinned at its current position.

        The controller sets drive targets only after _initialize_episode; until then they are
        stale, so pin the joints explicitly and restore the exact qpos afterwards.
        """
        art = self.agent.robot._objs[0]
        q = art.get_qpos().copy()
        for j, qi in zip(art.get_active_joints(), q):
            j.set_drive_target(float(qi))
            j.set_drive_velocity_target(0.0)
        for _ in range(steps):
            self.scene.px.step()
        art.set_qpos(q)
        art.set_qvel(np.zeros_like(q))

    def robot_clear(self, steps: int = 2, max_impulse: float = 1e-3) -> bool:
        """True if no robot link (except the cart, which ignores fixtures) touches the scene.

        Runs ``steps`` raw physics steps (drive targets = current qpos after reset), so call it
        only during episode initialisation. Catches arms overlapping stools, cabinets, ...
        """
        art = self.agent.robot._objs[0]
        links = {l.entity.name for l in art.get_links()}
        self.pinned_physics_steps(steps)
        for c in self.scene.px.get_contacts():
            a, b = c.bodies[0].entity.name, c.bodies[1].entity.name
            if (a in links) == (b in links):
                continue
            link = a if a in links else b
            if link in ("base_link", "top_base_link"):
                continue
            if sum(np.linalg.norm(pt.impulse) for pt in c.points) > max_impulse:
                return False
        return True

    def grasped_by(self, actor, arm: str, min_force: float = 0.5) -> bool:
        """Both jaws of ``arm`` ('right'/'left') press on ``actor`` with >= min_force N.

        (The stock Xlerobot.is_grasping uses the jaw link's local y axis as the opening
        direction, which is the approach axis for this gripper, so its angle test is off.)
        """
        a = self.agent
        links = (a.finger1_link, a.finger2_link) if arm == "right" else (a.finger1_link_2, a.finger2_link_2)
        f = [torch.linalg.norm(self.scene.get_pairwise_contact_forces(l, actor), dim=-1)[0] for l in links]
        return bool(f[0] >= min_force and f[1] >= min_force)

    def _initialize_episode(self, env_idx, options: dict):
        super()._initialize_episode(env_idx, options)
        for name in BASE_JOINTS:
            self.agent.robot.active_joints_map[name].set_drive_properties(
                stiffness=0.0, damping=BASE_DRIVE_DAMPING, force_limit=BASE_DRIVE_FORCE
            )
        for name in ("Jaw", "Jaw_2"):
            self.agent.robot.active_joints_map[name].set_drive_properties(**JAW_DRIVE)

    def hold_action(self, qpos=None) -> np.ndarray:
        """pd_joint_pos_dual_arm action that keeps the robot at ``qpos`` (default: current).

        Layout (16): arm1[0:5] arm2[5:10] gripper1[10] gripper2[11] head-delta[12:14] base[14:16]
        """
        assert self.control_mode == "pd_joint_pos_dual_arm", self.control_mode
        q = self.agent.robot.get_qpos()[0].cpu().numpy() if qpos is None else np.asarray(qpos)
        a = np.zeros(16, dtype=np.float32)
        a[0:5] = q[[QIDX[n] for n in ARM1]]
        a[5:10] = q[[QIDX[n] for n in ARM2]]
        jaw_lo = getattr(self.agent, "jaw_lower", JAW_RANGE[0])  # fin-ray agent closes further
        a[10] = np.clip(q[QIDX["Jaw"]], jaw_lo, JAW_RANGE[1]) / GRIPPER_ACTION_SCALE
        a[11] = np.clip(q[QIDX["Jaw_2"]], jaw_lo, JAW_RANGE[1]) / GRIPPER_ACTION_SCALE
        return a

    def start_qpos(self) -> np.ndarray:
        q = np.array(self.agent.keyframes["rest"].qpos, dtype=np.float32).copy()
        if self.robot_uids in ("xlerobot_front", "xlerobot_front_finray"):
            for name, v in ready_arms(self.work_height).items():
                q[QIDX[name]] = v
            q[QIDX["Jaw"]] = q[QIDX["Jaw_2"]] = 0.0
        tilt = self.head_tilt
        if HEAD_TILT_JITTER_DEG > 0:
            tilt += np.radians(self._episode_rng.uniform(-HEAD_TILT_JITTER_DEG, HEAD_TILT_JITTER_DEG))
        self.episode_head_tilt = float(tilt)
        q[QIDX["head_tilt_joint"]] = tilt
        return q

    # ---- task API (overridden by tasks) ----------------------------------------------------
    def evaluate(self):
        return {}

    def _get_obs_extra(self, info: dict):
        return dict()
