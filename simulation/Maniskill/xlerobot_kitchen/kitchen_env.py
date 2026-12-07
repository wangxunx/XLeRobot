"""XLeRobot in RoboCasa kitchens (ManiSkill, CPU sim backend).

``XLeKitchen-Empty-v1`` is the bare scene (robot parked at a counter, no task objects).
Task envs in ``xlerobot_kitchen.tasks`` subclass ``XLeRobotKitchenEnv``.
"""

from __future__ import annotations

import numpy as np
import sapien
import mani_skill.envs.tasks.mobile_manipulation.robocasa.kitchen as rc_kitchen
from mani_skill.envs.tasks.mobile_manipulation.robocasa.kitchen import RoboCasaKitchenEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import SimConfig

from . import robot as _robot  # noqa: F401  (registers the xlerobot_front agent)
from .scene_builder import ROBOT_UID, XLE_UIDS, XLeRobotRoboCasaSceneBuilder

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
# counter just past its edge. Left arm = right arm with pan and wrist-roll negated.
# The stock "rest" keyframe folds the arms into the arm bases (self-collision) and, with the
# front mount, into the counter.
_READY_RIGHT = dict(Rotation=0.114, Pitch=2.326, Elbow=1.070, Wrist_Pitch=1.779, Wrist_Roll=1.571)
READY_ARMS = {**_READY_RIGHT, **{f"{k}_2": (-v if k in ("Rotation", "Wrist_Roll") else v) for k, v in _READY_RIGHT.items()}}

CONTROL_FREQ = 30  # matches the LeRobot dataset fps
SIM_FREQ = 120

BASE_JOINTS = ["root_x_axis_joint", "root_y_axis_joint", "root_z_rotation_joint"]
# Velocity drive of the virtual base joints. The stock agent uses damping=1e3/force 500,
# which lets arm-counter contact shove the cart around; real carts do not slide like that.
BASE_DRIVE_DAMPING = 1e6
BASE_DRIVE_FORCE = 1e7
JAW_RANGE = (0.0, 1.7)  # URDF limits of Jaw / Jaw_2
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
        along_counter_range=0.25,
        head_tilt=0.6,  # rad, positive looks down at the counter
        **kwargs,
    ):
        self.robot_pose_jitter = robot_pose_jitter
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
        pose = sapien_utils.look_at([-0.9, 0.6, 1.6], [0.35, 0.0, 0.9])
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
        """Reset; rebuild the kitchen (new seed) while the robot could not be placed at a counter."""
        obs, info = super().reset(seed=seed, options=options)
        for k in range(1, 11):
            if all(getattr(self.scene_builder, "placement_ok", [True])):
                break
            base = seed[0] if isinstance(seed, (list, tuple)) else seed
            new_seed = None if base is None else int(base) + 7919 * k
            obs, info = super().reset(seed=new_seed, options=dict(options or {}, reconfigure=True))
        else:
            raise RuntimeError("could not place xlerobot at a counter after 10 kitchen rebuilds")
        return obs, info

    def _initialize_episode(self, env_idx, options: dict):
        super()._initialize_episode(env_idx, options)
        for name in BASE_JOINTS:
            self.agent.robot.active_joints_map[name].set_drive_properties(
                stiffness=0.0, damping=BASE_DRIVE_DAMPING, force_limit=BASE_DRIVE_FORCE
            )

    def hold_action(self, qpos=None) -> np.ndarray:
        """pd_joint_pos_dual_arm action that keeps the robot at ``qpos`` (default: current).

        Layout (16): arm1[0:5] arm2[5:10] gripper1[10] gripper2[11] head-delta[12:14] base[14:16]
        """
        assert self.control_mode == "pd_joint_pos_dual_arm", self.control_mode
        q = self.agent.robot.get_qpos()[0].cpu().numpy() if qpos is None else np.asarray(qpos)
        a = np.zeros(16, dtype=np.float32)
        a[0:5] = q[[QIDX[n] for n in ARM1]]
        a[5:10] = q[[QIDX[n] for n in ARM2]]
        a[10] = np.clip(q[QIDX["Jaw"]], *JAW_RANGE) / GRIPPER_ACTION_SCALE
        a[11] = np.clip(q[QIDX["Jaw_2"]], *JAW_RANGE) / GRIPPER_ACTION_SCALE
        return a

    def start_qpos(self) -> np.ndarray:
        q = np.array(self.agent.keyframes["rest"].qpos, dtype=np.float32).copy()
        if self.robot_uids == "xlerobot_front":
            for name, v in READY_ARMS.items():
                q[QIDX[name]] = v
            q[QIDX["Jaw"]] = q[QIDX["Jaw_2"]] = 0.0
        q[QIDX["head_tilt_joint"]] = self.head_tilt
        return q

    # ---- task API (overridden by tasks) ----------------------------------------------------
    def evaluate(self):
        return {}

    def _get_obs_extra(self, info: dict):
        return dict()
