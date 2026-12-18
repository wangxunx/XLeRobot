"""XLeRobot at the work desk of the reconstructed office (ManiSkill, CPU sim backend).

World frame (assets/office_frame.json, scripts/fit_office_frame.py): origin on the floor below the middle
of the desk front edge, +x into the desk, +z up. Physics only needs the floor (z = 0) and the desk top
(a box, top at ``desk.height``); the reconstruction is appearance only:

  background="mesh"  office_mesh.glb as a visual (previews, debugging)
  background=None    floor / desk boxes rendered plainly
  background="gs"    as None, plus ``composite_sensor_images``: the office 3DGS reconstruction (rendered by
                     the gs/server.py process) replaces every pixel not covered by the robot or a task
                     object in front of it (obs_mode must include rgb, depth and segmentation)

``XLeOffice-Empty-v1`` is the bare scene (robot parked at the desk, no task objects). The robot model,
controller, ready pose and helper methods are the kitchen pipeline's (xlerobot_kitchen), with the
nominal (uncalibrated) camera models: run with XLE_HW=xle040 XLE_CALIB=none.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SceneConfig, SimConfig
from transforms3d.quaternions import mat2quat

from xlerobot_kitchen import kitchen_env as K
from xlerobot_kitchen.geometry import yaw_quat
from xlerobot_kitchen.scene_builder import CART_CLEARANCE, CART_FRONT_X, XLE_UIDS

HERE = Path(__file__).resolve().parent
FRAME = json.loads((HERE / "assets/office_frame.json").read_text())
ASSET_DIR = Path(os.environ.get("XLE_OFFICE_ASSETS", "~/project/xle_office_assets/hf")).expanduser()
DESK = FRAME["desk"]
DESK_THICKNESS = 0.03
# Physics. The kitchen's 120 Hz / default solver squirted the thin, light office objects (1.5 cm marker,
# 40 g) out of the 2.8 N*m grasp; a weaker jaw (0.8 N*m) held them while lifting but let them slip or
# tilt 20-40 deg while carrying. Giver phase (grasp, lift, carry to the handover), 10 seeds:
#   120 Hz default solver, 2.8 N*m: 6-7/10 held     0.8 N*m: 8/10, markers tilted ~35 deg
#   240 Hz, 30 position / 4 velocity iterations, 2.8 N*m: 10/10 held, tilt <= 17 deg
SIM_FREQ = 240
SCENE_CONFIG = SceneConfig(solver_position_iterations=30, solver_velocity_iterations=4)
# Robot: fin-ray finger collisions + wider jaw range (xlerobot_kitchen.robot.XlerobotFrontFinray) unless
# XLE_OFFICE_FINRAY=0 (stock rigid SO-101 jaw collisions, as in the kitchen datasets).
ROBOT_UID = "xlerobot_front" if os.environ.get("XLE_OFFICE_FINRAY", "1") == "0" else "xlerobot_front_finray"
# group-2 collision bit shared by the floor, the desk and the robot cart: the cart is moved by virtual
# root joints and must not touch them (as with the RoboCasa fixtures in the kitchen)
STATIC_BIT = 30


def gltf_to_world_pose() -> tuple[sapien.Pose, float]:
    """(pose, uniform scale) placing office_mesh.glb / the SPZ in the world frame."""
    R = np.array(FRAME["R"])
    return sapien.Pose(p=np.array(FRAME["t"]), q=mat2quat(R)), float(FRAME["scale"])


@register_env("XLeOffice-Empty-v1", max_episode_steps=600, asset_download_ids=["xlerobot"])
class XLeRobotOfficeEnv(BaseEnv):
    SUPPORTED_ROBOTS = list(XLE_UIDS)
    SUPPORTED_REWARD_MODES = ["none", "sparse"]

    # robot base y (along the desk): the reconstruction's robot zone (office_clearance) is centred here
    ROBOT_Y = 0.5 * (FRAME["robot_zone"]["y"][0] + FRAME["robot_zone"]["y"][1])

    def __init__(self, *args, robot_uids=ROBOT_UID, robot_pose_jitter=(0.02, np.deg2rad(3.0)), robot_y_range=0.08,
                 head_tilt=0.8, background: str | None = "mesh", **kwargs):
        self.robot_pose_jitter = robot_pose_jitter
        self.robot_y_range = robot_y_range
        self.work_height = DESK["height"]
        self.head_tilt = head_tilt
        self.background = background
        self.desk_top_z = DESK["height"]
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ---- config ------------------------------------------------------------------------------
    @property
    def _default_sim_config(self):
        return SimConfig(spacing=8, sim_freq=SIM_FREQ, control_freq=K.CONTROL_FREQ, scene_config=SCENE_CONFIG)

    @property
    def _default_sensor_configs(self):
        return []  # robot cameras (fetch_head / fetch_*_arm_camera) come from the agent

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([-0.35, 0.75, 1.45], [0.32, 0.0, 0.95])
        return CameraConfig("render_camera", pose, 640, 480, np.deg2rad(60), 0.01, 100, mount=self.agent.base_link)

    # ---- scene -------------------------------------------------------------------------------
    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-1.0, 0.0, 0.0]))

    def _load_scene(self, options: dict):
        plain = self.background in (None, "gs")
        b = self.scene.create_actor_builder()
        b.add_box_collision(sapien.Pose([0, 0, -0.05]), half_size=[5, 5, 0.05])
        if plain:
            b.add_box_visual(sapien.Pose([0, 0, -0.05]), half_size=[5, 5, 0.05], material=sapien.render.RenderMaterial(base_color=[0.35, 0.35, 0.37, 1]))
        b.initial_pose = sapien.Pose()
        self.floor = b.build_static(name="floor")

        d = DESK
        hx, hy, hz = d["depth"] / 2, (d["y_max"] - d["y_min"]) / 2, DESK_THICKNESS / 2
        top = sapien.Pose([hx, 0.5 * (d["y_max"] + d["y_min"]), d["height"] - hz])
        b = self.scene.create_actor_builder()
        b.add_box_collision(top, half_size=[hx, hy, hz], material=sapien.physx.PhysxMaterial(0.8, 0.8, 0.0))
        if plain:
            b.add_box_visual(top, half_size=[hx, hy, hz], material=sapien.render.RenderMaterial(base_color=[0.22, 0.22, 0.24, 1]))
        b.initial_pose = sapien.Pose()
        self.desk = b.build_static(name="desk")

        if self.background == "mesh":
            pose, s = gltf_to_world_pose()
            b = self.scene.create_actor_builder()
            b.add_visual_from_file(str(ASSET_DIR / "office_mesh.glb"), pose=pose, scale=[s, s, s])
            b.initial_pose = sapien.Pose()
            self.office_visual = b.build_static(name="office_mesh")

        for actor in (self.floor, self.desk):
            actor.set_collision_group_bit(group=2, bit_idx=STATIC_BIT, bit=1)
        for name in ("base_link", "top_base_link"):
            link = next(l for l in self.agent.robot.get_links() if l.name == name)
            link.set_collision_group_bit(group=2, bit_idx=STATIC_BIT, bit=1)

    # ---- episode -----------------------------------------------------------------------------
    def robot_nominal_xy(self) -> np.ndarray:
        """Cart front CART_CLEARANCE before the desk front edge (x = 0), facing +x."""
        return np.array([-(CART_FRONT_X + CART_CLEARANCE), self.ROBOT_Y])

    def _initialize_episode(self, env_idx, options: dict):
        with torch.device(self.device):
            rng = self._episode_rng
            self.agent.robot.set_qpos(torch.as_tensor(self.start_qpos(), dtype=torch.float32))
            jit_xy, jit_yaw = self.robot_pose_jitter
            xy = self.robot_nominal_xy() + [-abs(rng.uniform(0, jit_xy)), rng.uniform(-self.robot_y_range, self.robot_y_range)]
            p = torch.tensor([[xy[0], xy[1], 0.0]], dtype=torch.float32)
            q = torch.tensor(np.array([yaw_quat(rng.uniform(-jit_yaw, jit_yaw))]), dtype=torch.float32)
            self.agent.robot.set_pose(Pose.create_from_pq(p=p, q=q))
        for name in K.BASE_JOINTS:
            self.agent.robot.active_joints_map[name].set_drive_properties(
                stiffness=0.0, damping=K.BASE_DRIVE_DAMPING, force_limit=K.BASE_DRIVE_FORCE)
        for name in ("Jaw", "Jaw_2"):
            self.agent.robot.active_joints_map[name].set_drive_properties(**K.JAW_DRIVE)

    # kitchen helpers that only depend on the robot (plain functions, shared unchanged)
    start_qpos = K.XLeRobotKitchenEnv.start_qpos
    hold_action = K.XLeRobotKitchenEnv.hold_action
    grasped_by = K.XLeRobotKitchenEnv.grasped_by
    pinned_physics_steps = K.XLeRobotKitchenEnv.pinned_physics_steps
    robot_clear = K.XLeRobotKitchenEnv.robot_clear

    def evaluate(self):
        return {}

    # ---- 3DGS background ---------------------------------------------------------------------
    GS_DEPTH_TOL = 0.01  # m: sim pixels within this behind the splat surface still win (contact with the desk)
    # Shadows of the robot / objects on the desk and floor: the sim renders the plain desk and floor with a
    # shadow-casting top light; their brightness relative to the actor's typical (lit) brightness is the shadow
    # factor, softened and applied to the splat. (The reconstruction has the room's own lighting baked in.)
    SHADOW_STRENGTH = 0.75  # 0: no shadows, 1: full sim shadow contrast (darkest ~0.75 on the splat)
    SHADOW_SOFTNESS = 0.008  # blur sigma, fraction of the image width
    HOLE_FILL = 40.0  # rgb filling splat pixels with alpha < 1 (unreconstructed: under the desk, behind the chair)

    def _load_lighting(self, options: dict):
        if self.background != "gs":
            return super()._load_lighting(options)
        # office ceiling light: mostly from above, one shadow caster + ambient + a soft unshadowed fill
        self.scene.set_ambient_light([0.25, 0.25, 0.25])
        self.scene.add_directional_light([0.15, 0.1, -1.0], [1.1, 1.1, 1.1], shadow=True, shadow_scale=2.0,
                                         shadow_map_size=4096)
        self.scene.add_directional_light([-0.6, 0.4, -0.5], [0.2, 0.2, 0.2])

    def _bg_seg_ids(self) -> np.ndarray:
        ids = [i for i, obj in self.segmentation_id_map.items() if getattr(obj, "name", None) in ("floor", "desk")]
        return np.array([0] + ids)

    def _shadow_factor(self, rgb: np.ndarray, seg: np.ndarray) -> np.ndarray:
        import cv2

        lum = rgb.astype(np.float32).mean(-1)
        shade = np.ones_like(lum)
        for i in self._bg_seg_ids()[1:]:
            m = seg == i
            if m.sum() < 50:
                continue
            ref = np.percentile(lum[m], 75)
            shade[m] = np.clip(lum[m] / max(ref, 1.0), 0.0, 1.0)
        sigma = self.SHADOW_SOFTNESS * rgb.shape[1]
        shade = cv2.GaussianBlur(shade, (0, 0), sigma)
        return 1.0 - self.SHADOW_STRENGTH * (1.0 - shade)

    def composite_sensor_images(self, obs: dict) -> dict:
        """{camera: rgb uint8 (H, W, 3)}: sim robot / objects over the office 3DGS background."""
        if getattr(self, "_gs", None) is None:
            from .gs.client import GSClient

            self._gs = GSClient()
        params = self.get_sensor_params()
        bg_ids = self._bg_seg_ids()
        groups = {}
        for cam, d in obs["sensor_data"].items():
            H, W = d["rgb"].shape[1:3]
            groups.setdefault((W, H), []).append(cam)
        out = {}
        for (W, H), cams in groups.items():
            vms = []
            for cam in cams:
                vm = np.eye(4)
                vm[:3] = params[cam]["extrinsic_cv"][0].cpu().numpy()
                vms.append(vm)
            Ks = np.stack([params[cam]["intrinsic_cv"][0].cpu().numpy() for cam in cams])
            g_rgb, g_d, g_a = self._gs.render(np.stack(vms), Ks, W, H)
            for i, cam in enumerate(cams):
                d = obs["sensor_data"][cam]
                rgb = d["rgb"][0].cpu().numpy()
                depth = d["depth"][0, ..., 0].cpu().numpy().astype(np.float32) / 1000.0
                depth[depth <= 0] = np.inf
                seg = d["segmentation"][0, ..., 0].cpu().numpy()
                fg = ~np.isin(seg, bg_ids)
                use_sim = fg & ((depth <= g_d[i] + self.GS_DEPTH_TOL) | (g_a[i] < 0.5))
                a = g_a[i][..., None]
                bg = g_rgb[i].astype(np.float32) + (1.0 - a) * self.HOLE_FILL  # splat (premultiplied) over a dark fill
                bg = np.clip(bg * self._shadow_factor(rgb, seg)[..., None], 0, 255)
                out[cam] = np.where(use_sim[..., None], rgb, bg).astype(np.uint8)
        return out

    def _get_obs_extra(self, info: dict):
        return dict()
