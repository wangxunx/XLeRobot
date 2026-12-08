"""Kitchen pick-and-place tasks for XLeRobot (see base_pnp.py for scene/episode logic).

  XLeKitchen-PnPBread-v1   bread / croissant  -> on a plate
  XLeKitchen-PnPFruit-v1   fruit              -> into a bowl
  XLeKitchen-PnPMug-v1     mug / cup          -> to the left / right of a plate or bowl
The counter strip XLeRobot can reach is only ~24 cm deep, so large trays are not used.
"""

from __future__ import annotations

import numpy as np
import torch
from mani_skill.utils.registration import register_env
from transforms3d.quaternions import quat2mat

from .base_pnp import BREADS, CUPS, FRUITS, XLeKitchenPnPEnv

MAX_STEPS = 600  # 20 s at 30 Hz


class _InContainer(XLeKitchenPnPEnv):
    INNER = 0.8  # fraction of the container half-extent that counts as "on/in"

    def _on_target(self) -> bool:
        pick, tgt = self.task_objs["pick"], self.task_objs["target"]
        top = self.scene_builder.counter_top_z[0]
        pp = pick.actor.pose.p[0].cpu().numpy()
        tp = tgt.actor.pose.p[0].cpu().numpy()
        r_in = self.INNER * min(tgt.hi[0] - tgt.lo[0], tgt.hi[1] - tgt.lo[1]) / 2
        inside = np.linalg.norm(pp[:2] - tp[:2]) <= r_in
        # supported by the container (plates are only ~6 mm thick at the centre, so a height
        # test is unreliable once the object tilts) and not resting high above it
        touching = float(torch.linalg.norm(self.scene.get_pairwise_contact_forces(pick.actor, tgt.actor)[0])) > 1e-3
        not_high = pp[2] < tp[2] + tgt.hi[2] + pick.height + 0.03
        return bool(inside and touching and not_high and pp[2] > top)


@register_env("XLeKitchen-PnPBread-v1", max_episode_steps=MAX_STEPS, asset_download_ids=["RoboCasa", "xlerobot"])
class PnPBreadEnv(_InContainer):
    PICK_GROUPS = BREADS
    TARGET_GROUPS = ("plate",)
    TEMPLATES = (
        "put the {obj} on the {target}",
        "place the {obj} onto the {target}",
        "pick up the {obj} and put it on the {target}",
    )


@register_env("XLeKitchen-PnPFruit-v1", max_episode_steps=MAX_STEPS, asset_download_ids=["RoboCasa", "xlerobot"])
class PnPFruitEnv(_InContainer):
    PICK_GROUPS = FRUITS
    TARGET_GROUPS = ("bowl",)
    INNER = 0.7
    # round fruit wider than ~6.5 cm (oranges) mostly slipped out of the rotary jaw (20 % success)
    PICK_MAX_WIDTH = 0.065
    TEMPLATES = (
        "put the {obj} in the {target}",
        "place the {obj} into the {target}",
        "pick up the {obj} and drop it in the {target}",
    )


@register_env("XLeKitchen-PnPMug-v1", max_episode_steps=MAX_STEPS, asset_download_ids=["RoboCasa", "xlerobot"])
class PnPMugEnv(XLeKitchenPnPEnv):
    PICK_GROUPS = CUPS
    TARGET_GROUPS = ("plate", "bowl")
    DISTRACTOR_GROUPS = FRUITS + BREADS
    TEMPLATES = (
        "put the {obj} to the {side} of the {target}",
        "move the {obj} to the {side} side of the {target}",
        "place the {obj} on the {side} of the {target}",
    )
    GAP = 0.03  # target gap between mug and reference object
    side = 1  # +1: robot's left of the reference object, -1: right

    def _place_point(self, target_wxy, top):
        """Spot on the counter beside the reference object (robot's left = +y)."""
        pick, tgt = self.task_objs["pick"], self.task_objs["target"]
        rxy = self.to_robot(target_wxy)
        for side in self._episode_rng.permutation([1, -1]):
            spot = rxy + np.array([0.0, side * (tgt.radius + pick.radius + self.GAP)])
            wxy = self.to_world(spot)
            if self._footprint_ok(pick, wxy, 0.0, top):
                self.side = int(side)
                return [wxy[0], wxy[1], self.grasp_height(pick, top) + 0.003]  # set down, nearly touching
        return None

    def _extra_slots(self) -> dict:
        return dict(side="left" if self.side > 0 else "right")

    def _on_target(self) -> bool:
        pick, tgt = self.task_objs["pick"], self.task_objs["target"]
        top = self.scene_builder.counter_top_z[0]
        pp = pick.actor.pose.p[0].cpu().numpy()
        rel = self.to_robot(pp) - self.to_robot(tgt.actor.pose.p[0].cpu().numpy())
        lateral = self.side * rel[1]
        beside = (tgt.radius * 0.6 + 0.02) <= lateral <= (tgt.radius + 0.22) and abs(rel[0]) <= 0.10
        upright = quat2mat(pick.actor.pose.q[0].cpu().numpy())[2, 2] >= np.cos(np.deg2rad(25))
        on_counter = abs(pp[2] + pick.lo[2] - top) < 0.02
        return bool(beside and upright and on_counter)

    def episode_metadata(self) -> dict:
        return {**super().episode_metadata(), "side": "left" if self.side > 0 else "right"}
