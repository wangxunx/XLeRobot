"""M1 acceptance: XLeRobot parked at RoboCasa counters (CPU backend).

For N random kitchens:
  * robot is placed and holds still; arms do not touch fixtures at the start pose
  * counter top in front of the robot is probed by raycast; every flat counter cell is
    tested with the steepest feasible in-plane grasp (TCP 3 cm above the top, plus a
    pre-grasp 6 cm back along the approach axis) for the nearer arm
Prints reachability per forward distance x (robot frame) and saves head-camera images.

  python check_scene.py --n 20 --out /tmp/xle_m1
"""

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import xlerobot_kitchen  # noqa: E402,F401
from xlerobot_kitchen.geometry import raycast, yaw_of  # noqa: E402
from xlerobot_kitchen.ik import ArmIK  # noqa: E402

XS = np.round(np.arange(0.18, 0.425, 0.02), 3)
YS = np.round(np.arange(-0.36, 0.365, 0.04), 3)


def probe(env, p, yaw, x, y):
    c, s = np.cos(yaw), np.sin(yaw)
    w = p[:2] + np.array([c * x - s * y, s * x + c * y])
    hit = raycast(env, [w[0], w[1], 1.6], [0, 0, -1], 1.5)
    if hit is None:
        return None
    return np.array([w[0], w[1], 1.6 - hit[0]]), hit[1]


def arm_fixture_contacts(env):
    names = []
    for c in env.unwrapped.scene.px.get_contacts():
        b0, b1 = c.bodies[0].entity.name, c.bodies[1].entity.name
        robot_side = [n for n in (b0, b1) if n in ROBOT_LINKS]
        if len(robot_side) == 1 and robot_side[0] not in ("base_link", "top_base_link"):
            imp = sum(np.linalg.norm(pt.impulse) for pt in c.points)
            if imp > 1e-4:
                names.append((b0, b1))
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="/tmp/xle_m1")
    ap.add_argument("--head-tilt", type=float, default=0.6)
    ap.add_argument("--robot", default="xlerobot_front", choices=["xlerobot_front", "xlerobot"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env = gym.make("XLeKitchen-Empty-v1", sim_backend="cpu", obs_mode="rgb", robot_uids=args.robot,
                   control_mode="pd_joint_pos_dual_arm", head_tilt=args.head_tilt)
    u = env.unwrapped
    global ROBOT_LINKS
    ROBOT_LINKS = {l.entity.name for l in u.agent.robot._objs[0].get_links()}  # names are stable

    reach = np.zeros((len(XS), 2))  # [reachable, valid counter cells]
    pitch_hist = [[] for _ in XS]
    tops, contacts_bad, hit_names = [], 0, {}
    t0 = time.time()
    for seed in range(args.n):
        obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
        a = u.hold_action()
        for _ in range(15):
            obs, *_ = env.step(a)
        ik = {a: ArmIK(env, a) for a in ("right", "left")}  # reconfigure rebuilds the robot
        bad = arm_fixture_contacts(env)
        contacts_bad += bool(bad)
        p = u.agent.robot.pose.p[0].numpy().astype(np.float64)
        yaw = yaw_of(u.agent.robot.pose.q[0].numpy())
        q = u.agent.robot.get_qpos()[0].numpy().astype(np.float64)
        ref = u.scene_builder.robot_ref_fixtures[0].name

        # counter height = mode of probed heights in the front strip
        cells = {}
        for i, x in enumerate(XS):
            for y in YS:
                r = probe(env, p, yaw, x, y)
                if r is not None:
                    cells[(i, y)] = r
                    hit_names[r[1].split("_")[0]] = hit_names.get(r[1].split("_")[0], 0) + 1
        zs = np.array([v[0][2] for v in cells.values()])
        top = float(np.median(zs[(zs > 0.7) & (zs < 1.1)])) if len(zs) else np.nan
        tops.append(top)
        for (i, y), (w, name) in cells.items():
            if abs(w[2] - top) > 0.005 or not ("counter" in name or "island" in name):
                continue  # sink, stove, accessory or off-counter
            reach[i, 1] += 1
            arm = "right" if y < 0 else "left"
            g = [w[0], w[1], top + 0.03]
            plan = ik[arm].plan_grasp(g, q, back=0.06)  # pre-grasp 6 cm up the approach line
            if plan is not None:
                reach[i, 0] += 1
                pitch_hist[i].append(plan["pitch"])
        Image.fromarray(obs["sensor_data"]["fetch_head"]["rgb"][0].numpy()).save(out / f"head_{seed:02d}.png")
        print(f"seed {seed:2d} ref={ref:28s} top={top:.3f} arm-fixture contacts={len(bad)} "
              f"robot=({p[0]:.2f},{p[1]:.2f},{np.rad2deg(yaw):.0f}deg)")
    print(f"\n{args.n} kitchens in {time.time() - t0:.0f}s; arm/fixture contact at start: {contacts_bad}")
    print(f"counter top z: min {np.nanmin(tops):.3f} median {np.nanmedian(tops):.3f} max {np.nanmax(tops):.3f}")
    print("hit entity prefixes:", dict(sorted(hit_names.items(), key=lambda kv: -kv[1])[:8]))
    print("x(m)  reachable/valid  rate   grasp pitch deg (median)")
    for i, x in enumerate(XS):
        n_ok, n = reach[i]
        med = f"{np.median(pitch_hist[i]):.0f}" if pitch_hist[i] else "-"
        print(f"{x:.2f}  {int(n_ok):4d}/{int(n):4d}   {n_ok / max(n, 1):.2f}   {med}")


if __name__ == "__main__":
    main()
