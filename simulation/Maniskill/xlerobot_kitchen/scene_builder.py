"""RoboCasa scene builder with XLeRobot support.

Stock ManiSkill 3.0.1 only handles fetch / unitree_g1 in RoboCasaSceneBuilder
(collision bits, initial pose). This subclass adds the xlerobot branch without
touching site-packages:

* the robot is parked in front of a counter (COUNTER_NON_CORNER by default) with a
  random offset along the counter, then pushed forward until the cart front is
  ``CART_CLEARANCE`` from the cabinet face (measured by raycast, so it works for
  every layout / style);
* the cart (base_link, top_base_link) ignores collisions with fixtures and floor —
  it is driven kinematically by virtual root joints; the arms keep colliding with
  the counter;
* ``initialize`` applies the stored pose plus per-episode jitter and the start qpos.
"""

from __future__ import annotations

import numpy as np
import torch
from mani_skill.utils.scene_builder.robocasa import scene_builder as rc_sb
from mani_skill.utils.scene_builder.robocasa.fixtures.fixture import FixtureType
from mani_skill.utils.structs.pose import Pose

from .geometry import raycast, yaw_of, yaw_quat

ROBOT_UID = "xlerobot_front"  # default: front-mount arms (matches the real robot)
XLE_UIDS = ("xlerobot_front", "xlerobot", "xlerobot_front_finray")
# Initial guess (robot origin -> counter front edge); refined per scene by raycast.
for _uid in XLE_UIDS:
    rc_sb.ROBOT_FRONT_FACING_SIZE.setdefault(_uid, 0.45)

CART_FRONT_X = 0.196  # front of the cart collision mesh in the base frame (same for both mounts)
CART_CLEARANCE = 0.01  # gap kept between cart front and cabinet face
FIXTURE_BITS = range(21, 32)  # RoboCasa: actor bit 21, fixtures 22..30, floor 21..31


class XLeRobotRoboCasaSceneBuilder(rc_sb.RoboCasaSceneBuilder):
    def __init__(self, env, robot_ref=FixtureType.COUNTER_NON_CORNER, along_counter_range=0.25, **kwargs):
        super().__init__(env, init_robot_base_pos=robot_ref, **kwargs)
        self.along_counter_range = along_counter_range
        self.robot_ref_fixtures = []  # per scene_idx: the counter the robot faces
        self.counter_face_dist = []  # per scene_idx: measured origin->cabinet distance after alignment

    # ---- build -------------------------------------------------------------------------
    def compute_robot_base_placement_pose(self, fixtures, ref_fixture, offset=None):
        # random slide along the counter so the robot does not always sit at its centre
        if offset is None and self.along_counter_range > 0:
            half = max(0.0, ref_fixture.size[0] / 2 - 0.35)
            r = min(half, self.along_counter_range)
            offset = (self.env._episode_rng.uniform(-r, r), 0.0)
        self.robot_ref_fixtures.append(ref_fixture)
        return super().compute_robot_base_placement_pose(fixtures, ref_fixture, offset)

    def build(self, build_config_idxs=None):
        self.robot_ref_fixtures = []
        self.counter_face_dist = []
        super().build(build_config_idxs)
        agent = self.env.agent
        if agent is None or self.env.robot_uids not in XLE_UIDS:
            return
        for name in ("base_link", "top_base_link"):
            link = next(l for l in agent.robot.get_links() if l.name == name)
            for bit in FIXTURE_BITS:
                link.set_collision_group_bit(group=2, bit_idx=bit, bit=1)
        self._align_to_counter()

    def _counter_edge(self, p, fwd, ref_name):
        """Distance along ``fwd`` (from ``p``) to the front edge of the reference counter top.

        Downward rays are used because cabinets/drawers under a counter are articulations
        that horizontal rays may pass through; the counter top slab is reliably hit.
        """
        tag = f"_{ref_name}_"
        for s in np.arange(-0.6, 1.2, 0.01):
            o = p + s * fwd
            hit = raycast(self.env, [o[0], o[1], 1.4], [0, 0, -1], 1.0)
            if hit is not None and tag in hit[1] + "_" and 0.7 < 1.4 - hit[0] < 1.1:
                return float(s), 1.4 - hit[0]
        return None

    def _align_to_counter(self):
        """Face the reference counter and stop the cart CART_CLEARANCE before its top edge.

        Runs while the robot is still parked at z=5 (see RoboCasaKitchenEnv._load_agent), so
        rays do not hit the robot itself. Scenes where the counter cannot be found are marked
        in ``placement_ok`` and re-sampled by the env.
        """
        raw = self.robot_poses.raw_pose
        self.placement_ok, self.counter_top_z = [], []
        for i in range(raw.shape[0]):
            p = raw[i, :3].cpu().numpy().astype(np.float64)
            yaw = yaw_of(raw[i, 3:].cpu().numpy())
            ref = self.robot_ref_fixtures[i].name
            found = None
            for flip in (0.0, np.pi):  # RoboCasa orientation is wrong for some groups
                fwd = np.array([np.cos(yaw + flip), np.sin(yaw + flip), 0.0])
                edge = self._counter_edge(p, fwd, ref)
                if edge is not None:
                    found = (yaw + flip, fwd, *edge)
                    break
            if found is None:
                self.placement_ok.append(False)
                self.counter_face_dist.append(float("nan"))
                self.counter_top_z.append(float("nan"))
                continue
            yaw, fwd, s_edge, top_z = found
            p = p + (s_edge - CART_FRONT_X - CART_CLEARANCE) * fwd
            raw[i, :3] = torch.as_tensor(p, dtype=raw.dtype)
            raw[i, 3:] = torch.as_tensor(yaw_quat(yaw), dtype=raw.dtype)
            self.placement_ok.append(True)
            self.counter_face_dist.append(CART_FRONT_X + CART_CLEARANCE)
            self.counter_top_z.append(float(top_z))

    # ---- episode init ------------------------------------------------------------------
    def initialize(self, env_idx: torch.Tensor, init_config_idxs=None):
        if self.env.robot_uids not in XLE_UIDS:
            return super().initialize(env_idx, init_config_idxs)
        env = self.env
        with torch.device(env.device):
            agent = env.agent
            agent.robot.set_qpos(torch.as_tensor(env.start_qpos(), dtype=torch.float32))
            base = self.robot_poses[env_idx]
            p = base.p.clone()
            q = base.q.clone()
            jit_xy, jit_yaw = env.robot_pose_jitter
            for k in range(len(env_idx)):
                yaw = yaw_of(q[k].cpu().numpy())
                fwd = np.array([np.cos(yaw), np.sin(yaw)])
                left = np.array([-fwd[1], fwd[0]])
                # only move backwards/sideways: forward would push the cart into the cabinet
                dx = -abs(env._episode_rng.uniform(0, jit_xy))
                dy = env._episode_rng.uniform(-jit_xy, jit_xy)
                p[k, :2] += torch.as_tensor(dx * fwd + dy * left, dtype=p.dtype)
                q[k] = torch.as_tensor(yaw_quat(yaw + env._episode_rng.uniform(-jit_yaw, jit_yaw)), dtype=q.dtype)
                if env.work_height is not None:  # lift the robot so the counter is at work height for it
                    p[k, 2] += self.counter_top_z[int(env_idx[k])] - env.work_height
            agent.robot.set_pose(Pose.create_from_pq(p=p, q=q))
