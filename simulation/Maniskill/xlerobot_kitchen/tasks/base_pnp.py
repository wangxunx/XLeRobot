"""Pick-and-place task base for XLeRobot at a RoboCasa counter.

Scene build (``_load_scene``, i.e. on reconfigure): RoboCasa kitchen + robot (parent), then
the task objects are sampled from the RoboCasa object zoo and built once:
  pick       object to grasp (filtered so its narrow side fits the gripper)
  target     container / reference object (plate, bowl, ...)
  distractor 0-2 other kitchen objects
Episode init (``_initialize_episode``): all objects are re-placed in the reachable strip in
front of the robot. Every candidate pose is checked by raycasts (whole footprint on the
reference counter top, nothing in the way) and the pick / place points by IK
(``ArmIK.plan_grasp``), so every episode is solvable by the chosen arm.
If no valid layout is found, ``objects_ok`` is False and the env rebuilds the kitchen.

Subclasses set the object groups, the instruction templates and ``_success_geometry``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sapien
import sapien.physx as physx
import torch
from mani_skill.utils.scene_builder.robocasa.objects.objects import MJCFObject
from mani_skill.utils.scene_builder.robocasa.utils.mjcf_utils import string_to_array
from mani_skill.utils.structs.pose import Pose

from ..geometry import actor_local_aabb, raycast, yaw_of, yaw_quat
from ..ik import ArmIK, tcp_for_width
from ..kitchen_env import XLeRobotKitchenEnv

PRETTY = {
    "coffee_cup": "coffee cup", "cup": "cup", "mug": "mug", "milk": "milk carton",
    "bread": "bread", "croissant": "croissant", "baguette": "baguette",
    "apple": "apple", "orange": "orange", "banana": "banana", "lemon": "lemon", "lime": "lime",
    "peach": "peach", "pear": "pear", "kiwi": "kiwi", "plate": "plate", "bowl": "bowl",
}
FRUITS = ("apple", "orange", "lemon", "lime", "peach", "pear", "kiwi", "banana")
CUPS = ("mug", "coffee_cup", "cup")
BREADS = ("bread", "croissant")

# kg/m^3. RoboCasa builds every object at density 100 (a croissant weighs ~20 g, a plate
# ~30 g), which makes grasps unrealistic. Rough real-world values (collision meshes are
# solid, so cups/bowls use lower values than their material).
DENSITY = {
    "bread": 250, "croissant": 250, "baguette": 250,
    "apple": 850, "orange": 900, "banana": 950, "lemon": 900, "lime": 900, "peach": 950, "pear": 1000, "kiwi": 1050,
    "mug": 800, "coffee_cup": 600, "cup": 500, "milk": 1000,
    "plate": 1500, "bowl": 1000,
}

STRIP_X = (0.22, 0.41)  # object centres, robot frame (counter edge is at x~0.21)
STRIP_Y = 0.34
ARM_Y = {"right": (-STRIP_Y, 0.04), "left": (-0.04, STRIP_Y)}
PARK_Z = -5.0


def mjcf_size(obj: MJCFObject) -> np.ndarray:
    """Full (x, y, z) extent from the RoboCasa object sites, scaled (before building)."""
    site = obj.loader.xml.find(f".//site[@name='{obj.naming_prefix}horizontal_radius_site']")
    hr = np.abs(string_to_array(site.get("pos"))[:2] * obj._scale[:2])
    return np.array([2 * hr[0], 2 * hr[1], obj.top_offset[2] - obj.bottom_offset[2]])


# PhysX has no rolling resistance; some angular damping stands in for it
OBJ_ANGULAR_DAMPING = 3.0
OBJ_LINEAR_DAMPING = 0.2


def set_density(actor, density: float, built_with: float = 100.0):
    """Rescale mass/inertia: RoboCasa MJCF geoms carry density=100 and the loader ignores
    MJCFObject(density=...)."""
    body = actor._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent)
    f = density / built_with
    body.set_mass(body.mass * f)
    body.set_inertia(np.asarray(body.inertia) * f)
    # round fruit would otherwise keep rolling on the counter after spawning (real fruit is
    # irregular and stops); damping only matters while the object moves freely
    body.set_angular_damping(OBJ_ANGULAR_DAMPING)
    body.set_linear_damping(OBJ_LINEAR_DAMPING)


@dataclass
class TaskObject:
    role: str
    category: str
    model: str
    actor: object
    lo: np.ndarray  # local AABB (collision shapes)
    hi: np.ndarray

    @property
    def height(self):
        return float(self.hi[2] - self.lo[2])

    @property
    def width(self):  # narrow horizontal side (aligned with the jaw closing axis when placed)
        return float(min(self.hi[0] - self.lo[0], self.hi[1] - self.lo[1]))

    @property
    def tcp_local(self):
        return tcp_for_width(self.width)

    @property
    def radius(self):  # horizontal bounding radius about the actor origin
        return float(np.linalg.norm(np.maximum(np.abs(self.lo[:2]), np.abs(self.hi[:2]))))


class XLeKitchenPnPEnv(XLeRobotKitchenEnv):
    PICK_GROUPS: tuple = ()
    TARGET_GROUPS: tuple = ()
    DISTRACTOR_GROUPS: tuple = FRUITS + CUPS + BREADS
    # Size limits (m). RoboCasa's own max_size resampling loops forever when no instance fits
    # (e.g. every plate is scaled to ~0.24 m), so oversized instances are shrunk here instead.
    PICK_MAX_WIDTH = 0.085  # narrow horizontal side; URDF jaw opens ~0.10 m at the TCP
    PICK_MAX_HEIGHT = 0.13
    PICK_MAX_SHRINK = 0.25
    TARGET_MAX_DIAM = 0.20  # wide horizontal side (side-plate size), strip is ~0.24 m deep
    TARGET_MAX_HEIGHT = 0.10
    TARGET_MAX_SHRINK = 0.40
    TEMPLATES: tuple = ()

    def __init__(self, *args, num_distractors=(1, 2), **kwargs):
        self.num_distractors = num_distractors
        self.task_objs: dict[str, TaskObject] = {}
        self.objects_ok = True
        self.arm = "right"
        self.instruction = ""
        self._ik_cache = (None, None)
        super().__init__(*args, **kwargs)
        assert self.num_envs == 1, "kitchen tasks run one env per process (CPU backend)"

    # ------------------------------------------------------------------ scene build
    def _load_scene(self, options: dict):
        super()._load_scene(options)
        rng = self._batched_episode_rng[0]
        self.task_objs = {}
        self.task_objs["pick"] = self._make_object("pick", self.PICK_GROUPS, rng, pick=True)
        self.task_objs["target"] = self._make_object("target", self.TARGET_GROUPS, rng, pick=False)
        lo, hi = self.num_distractors
        pick_cat = self.task_objs["pick"].category
        pool = tuple(g for g in self.DISTRACTOR_GROUPS if g != pick_cat)
        for i in range(rng.randint(lo, hi + 1)):
            self.task_objs[f"distractor{i}"] = self._make_object(f"distractor{i}", pool, rng, pick=True)

    def _make_object(self, role, groups, rng, pick=False) -> TaskObject:
        for _ in range(50):
            kwargs, info = self.sample_object(list(groups), graspable=True if pick else None, rng=rng)
            obj = MJCFObject(self.scene, name=role, **kwargs)
            sx, sy, sz = mjcf_size(obj)
            if pick:  # narrow side must fit between the jaws
                f = min(1.0, self.PICK_MAX_WIDTH / min(sx, sy), self.PICK_MAX_HEIGHT / sz)
                max_shrink = self.PICK_MAX_SHRINK
            else:  # container must fit in the reachable strip
                f = min(1.0, self.TARGET_MAX_DIAM / max(sx, sy), self.TARGET_MAX_HEIGHT / sz)
                max_shrink = self.TARGET_MAX_SHRINK
            if f < 1.0 - max_shrink:
                continue
            if f < 1.0:
                scale = np.broadcast_to(np.asarray(kwargs.get("scale", 1.0), dtype=float), (3,)) * f
                kwargs = dict(kwargs, scale=tuple(float(v) for v in scale))
                obj = MJCFObject(self.scene, name=role, **kwargs)
            obj.pos = np.array([0.0, 0.0, PARK_Z - len(self.task_objs)])
            actor = obj.build(scene_idxs=[0]).actor
            set_density(actor, DENSITY.get(info["cat"], 500))
            lo, hi = actor_local_aabb(actor)
            model = info["mjcf_path"].split("/objects/")[-1].rsplit("/", 1)[0]
            return TaskObject(role, info["cat"], model, actor, lo, hi)
        raise RuntimeError(f"no object in {groups} satisfies the size limits")

    # ------------------------------------------------------------------ episode init
    ROBOT_SHIFTS = (0.0, 0.3, -0.3, 0.6, -0.6)  # slide along the counter before rebuilding

    def _initialize_episode(self, env_idx, options: dict):
        super()._initialize_episode(env_idx, options)
        p0, yaw0 = self._robot_frame()
        self.objects_ok = False
        for shift in self.ROBOT_SHIFTS:
            if shift and not self._shift_robot(p0, yaw0, shift):
                continue
            if self._place_objects() and self._settle_objects() and self.robot_clear():
                self.objects_ok = True
                break
        self.instruction = self._make_instruction() if self.objects_ok else ""

    SETTLE_STEPS = 60  # physics steps (sim 120 Hz) to let spawned objects find a resting pose
    SETTLE_MAX_SHIFT = 0.02

    def _settle_objects(self) -> bool:
        """Let objects rotate into a stable resting pose (RoboCasa meshes are spawned in their
        default orientation, round fruit then rolls away). Heavy temporary damping keeps them
        from travelling; layouts where pick/target still move > SETTLE_MAX_SHIFT are rejected."""
        bodies = {k: o.actor._objs[0].find_component_by_type(physx.PhysxRigidDynamicComponent)
                  for k, o in self.task_objs.items()}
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
        for k in ("pick", "target"):
            if np.linalg.norm(self.task_objs[k].actor.pose.p[0].cpu().numpy()[:2] - p0[k][:2]) > self.SETTLE_MAX_SHIFT:
                return False
        return True

    def _shift_robot(self, p0, yaw, shift) -> bool:
        """Move the robot ``shift`` m along the counter (its left axis) and re-align to the edge."""
        from ..scene_builder import CART_CLEARANCE, CART_FRONT_X

        b = self.scene_builder
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        p = p0 + shift * left - 0.5 * fwd  # scan from behind the cart; rays from 1.4 m miss the robot
        edge = b._counter_edge(p, fwd, b.robot_ref_fixtures[0].name)
        if edge is None or abs(edge[1] - b.counter_top_z[0]) > 0.005:
            return False
        p = p + (edge[0] - CART_FRONT_X - CART_CLEARANCE) * fwd
        self.agent.robot.set_pose(Pose.create_from_pq(
            p=torch.tensor(np.array([p]), dtype=torch.float32),
            q=torch.tensor(np.array([yaw_quat(yaw)]), dtype=torch.float32)))
        return True

    def _scene_ok(self) -> bool:
        return super()._scene_ok() and self.objects_ok

    @property
    def ik(self) -> dict[str, ArmIK]:
        art = self.agent.robot._objs[0]
        if self._ik_cache[0] is not art:  # reconfigure rebuilds the articulation
            self._ik_cache = (art, {a: ArmIK(self, a) for a in ("right", "left")})
        return self._ik_cache[1]

    def _robot_frame(self):
        p = self.agent.robot.pose.p[0].cpu().numpy().astype(np.float64)
        yaw = yaw_of(self.agent.robot.pose.q[0].cpu().numpy())
        return p, yaw

    def to_world(self, xy):
        p, yaw = self._robot_frame()
        c, s = np.cos(yaw), np.sin(yaw)
        return p[:2] + np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])

    def to_robot(self, w):
        p, yaw = self._robot_frame()
        d = np.asarray(w[:2]) - p[:2]
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

    def _footprint_ok(self, obj: TaskObject, wxy, yaw, top) -> bool:
        """Whole footprint lies on the reference counter top and the column above is free."""
        tag = f"_{self.scene_builder.robot_ref_fixtures[0].name}_"
        c, s = np.cos(yaw), np.sin(yaw)
        pts = [(0.0, 0.0)] + [(x, y) for x in (obj.lo[0], obj.hi[0]) for y in (obj.lo[1], obj.hi[1])]
        z0 = top + obj.height + 0.02
        for lx, ly in pts:
            w = wxy + np.array([c * lx - s * ly, s * lx + c * ly])
            hit = raycast(self, [w[0], w[1], z0], [0, 0, -1], obj.height + 0.06)
            if hit is None or tag not in hit[1] + "_" or abs((z0 - hit[0]) - top) > 0.005:
                return False
        return True

    def _try_place(self, obj, rng, xr, yr, top, placed, yaw_fn=None, tries=60):
        for _ in range(tries):
            rxy = np.array([rng.uniform(*xr), rng.uniform(*yr)])
            wxy = self.to_world(rxy)
            if any(np.linalg.norm(wxy - q) < obj.radius + r + 0.015 for q, r in placed):
                continue
            yaw = yaw_fn(wxy) if yaw_fn else rng.uniform(-np.pi, np.pi)
            if self._footprint_ok(obj, wxy, yaw, top):
                return wxy, yaw
        return None

    def _set_pose(self, obj: TaskObject, wxy, yaw, top):
        p = torch.tensor([[wxy[0], wxy[1], top - obj.lo[2] + 0.002]], dtype=torch.float32)
        q = torch.tensor(np.array([yaw_quat(yaw)]), dtype=torch.float32)
        obj.actor.set_pose(Pose.create_from_pq(p=p, q=q))
        obj.actor.set_linear_velocity(torch.zeros(1, 3))
        obj.actor.set_angular_velocity(torch.zeros(1, 3))

    def _park_all(self):
        for i, o in enumerate(self.task_objs.values()):
            o.actor.set_pose(Pose.create_from_pq(p=torch.tensor([[0.0, 0.0, PARK_Z - i]])))

    def grasp_height(self, obj: TaskObject, top) -> float:
        return top + min(0.6 * obj.height, 0.045)

    def _pick_yaw_fn(self, obj: TaskObject, arm):
        """Align the object's narrow horizontal axis with the jaw closing axis."""
        ik = self.ik[arm]
        q0 = self.start_qpos().astype(np.float64)
        narrow_is_x = (obj.hi[0] - obj.lo[0]) < (obj.hi[1] - obj.lo[1])
        rng = self._episode_rng

        def fn(wxy):
            h = wxy - ik.shoulder_xy(q0)
            closing = np.arctan2(h[0], -h[1])  # rot90(h)
            base = closing if narrow_is_x else closing + np.pi / 2
            return base + rng.uniform(-np.deg2rad(15), np.deg2rad(15)) + rng.choice([0.0, np.pi])

        return fn

    def _place_objects(self) -> bool:
        rng = self._episode_rng
        top = self.scene_builder.counter_top_z[0]
        q0 = self.start_qpos().astype(np.float64)
        for _ in range(8):
            self._park_all()  # clear objects left by an abandoned attempt / previous episode
            self.arm = rng.choice(["right", "left"])
            placed = []
            pick, target = self.task_objs["pick"], self.task_objs["target"]
            # target first (largest)
            t = self._try_place(target, rng, (STRIP_X[0] + target.radius - 0.03, STRIP_X[1]), ARM_Y[self.arm], top, placed)
            if t is None:
                continue
            self._set_pose(target, *t, top)
            place_pt = self._place_point(t[0], top)
            if place_pt is None or self.ik[self.arm].plan_grasp(place_pt, q0, tcp_local=pick.tcp_local) is None:
                continue
            self.place_point = np.asarray(place_pt, dtype=np.float64)
            placed.append((t[0], target.radius))
            placed.append((np.asarray(place_pt[:2]), pick.radius + 0.02))  # keep the drop spot free
            pk = self._try_place(pick, rng, STRIP_X, ARM_Y[self.arm], top, placed, self._pick_yaw_fn(pick, self.arm))
            if pk is None:
                continue
            gp = [*pk[0], self.grasp_height(pick, top)]
            if self.ik[self.arm].plan_grasp(gp, q0, tcp_local=pick.tcp_local) is None:
                continue
            self._set_pose(pick, *pk, top)
            if self._on_target():  # e.g. mug already beside the plate: not a valid start
                continue
            placed.append((pk[0], pick.radius))
            ok = True
            for name, o in self.task_objs.items():
                if name.startswith("distractor"):
                    d = self._try_place(o, rng, STRIP_X, (-STRIP_Y, STRIP_Y), top, placed)
                    if d is None:
                        ok = False
                        break
                    self._set_pose(o, *d, top)
                    placed.append((d[0], o.radius))
            if ok:
                self._task_init(t[0], pk[0], top)
                return True
        self._park_all()
        return False

    # ------------------------------------------------------------------ task hooks
    RIM_CLEARANCE = 0.012  # object bottom above the container rim at release

    def _place_point(self, target_wxy, top):
        """TCP position for releasing the pick object (world): above the target centre, low
        enough to stay reachable (the arm has little vertical room above a 0.92 m counter)."""
        t, pick = self.task_objs["target"], self.task_objs["pick"]
        grasp_offset = self.grasp_height(pick, top) - top  # TCP above the object's bottom
        return [target_wxy[0], target_wxy[1], top + t.height + self.RIM_CLEARANCE + grasp_offset]

    def _task_init(self, target_wxy, pick_wxy, top):
        pass

    def _make_instruction(self) -> str:
        tpl = self._episode_rng.choice(self.TEMPLATES)
        return tpl.format(obj=PRETTY.get(self.task_objs["pick"].category, self.task_objs["pick"].category),
                          target=PRETTY.get(self.task_objs["target"].category, self.task_objs["target"].category),
                          **self._extra_slots())

    def _extra_slots(self) -> dict:
        return {}

    def _on_target(self) -> bool:
        raise NotImplementedError

    # ------------------------------------------------------------------ evaluation
    def evaluate(self):
        pick = self.task_objs["pick"]
        top = self.scene_builder.counter_top_z[0]
        p = pick.actor.pose.p[0].cpu().numpy()
        grasped = self.grasped_by(pick.actor, "right") or self.grasped_by(pick.actor, "left")
        static = float(torch.linalg.norm(pick.actor.linear_velocity[0])) < 0.05
        fell = p[2] < top - 0.05
        on_target = self._on_target()
        success = on_target and not grasped and static
        dev = self.device
        return dict(
            success=torch.tensor([success], device=dev),
            fail=torch.tensor([fell], device=dev),
            on_target=torch.tensor([on_target], device=dev),
            is_grasped=torch.tensor([grasped], device=dev),
        )

    def _get_obs_extra(self, info: dict):
        if "state" not in self.obs_mode:
            return dict()
        out = dict(tcp_pose_right=self.agent.tcp_pose.raw_pose, tcp_pose_left=self.agent.tcp_pose_2.raw_pose)
        for k in ("pick", "target"):
            out[f"{k}_pose"] = self.task_objs[k].actor.pose.raw_pose
        return out

    def episode_metadata(self) -> dict:
        b = self.scene_builder
        return dict(
            instruction=self.instruction, arm=self.arm,
            ref_fixture=b.robot_ref_fixtures[0].name, counter_top_z=b.counter_top_z[0],
            objects={k: dict(category=o.category, model=o.model) for k, o in self.task_objs.items()},
        )
