"""Automatic checks on a pilot collection (raw h5 + converted LeRobot dataset) before scaling up.

  python validate_pilot.py --raw RAW_DIRS... --dataset LEROBOT_ROOT [--out report.json]

Raw (recorded env states): R1 objects at rest on the counter at the start, R2 no explosions, R3 nothing falls
below the counter, R4 containers never tip / distractors not knocked over, R5 final placement matches the
instruction (in/on target; robot-frame left/right), R6 instruction names the spawned categories, R7 only the
assigned arm moves, R8 head tilt within the jitter range, R9 robot lifted to the work height.
Dataset: D1 rows == video frames, D2 no NaN / gripper 0..100, D3 actions track the state, D4 image brightness,
D5 the moving arm's wrist video changes more than the idle one (camera <-> arm mapping).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def quat_tilt_deg(q):
    w, x, y, z = q
    r22 = 1 - 2 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(abs(r22), 0, 1))))


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def check_raw(h5path, meta, ready_tol_deg=5.0, head_jitter_deg=5.0, work_height=0.74):
    import h5py

    from xlerobot_kitchen.kitchen_env import ARM1, ARM2, QPOS_NAMES

    out = {}
    with h5py.File(h5path, "r") as f:
        acts = {k.rsplit("_", 1)[0]: f["env_states/actors"][k][()] for k in f["env_states/actors"]}
        rob = f["env_states/articulations/xlerobot_front"][()]
    top = meta["counter_top_z"]
    root_p, root_q = rob[0, 0:3], rob[0, 3:7]
    qpos = rob[:, 13:13 + len(QPOS_NAMES)]
    yaw = yaw_of(root_q)
    Rz = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])  # world xy -> robot xy

    def to_robot(p):
        return Rz @ (np.asarray(p[:2]) - root_p[:2])

    # R1 at rest at the start (first 10 frames)
    r1 = all(np.linalg.norm(a[:10, 7:10], axis=1).max() < 0.05 and (a[0, 2] > top) for a in acts.values())
    out["R1_start_at_rest"] = bool(r1)
    # R2 no explosions
    vmax = {k: float(np.linalg.norm(a[:, 7:10], axis=1).max()) for k, a in acts.items()}
    wmax = {k: float(np.linalg.norm(a[:, 10:13], axis=1).max()) for k, a in acts.items()}
    out["R2_no_explosion"] = bool(all(v < (1.5 if k == "pick" else 0.5) for k, v in vmax.items()) and max(wmax.values()) < 60)
    out["_wmax"] = {k: round(v, 1) for k, v in wmax.items()}
    out["_vmax"] = {k: round(v, 3) for k, v in vmax.items()}
    # R3 nothing below the counter
    out["R3_nothing_falls"] = bool(all(a[:, 2].min() > top - 0.02 for a in acts.values()))
    # R4 containers stay flat, distractors not knocked over
    t_tilt = max(quat_tilt_deg(q) for q in acts["target"][:, 3:7])
    d_tilt = max([max(quat_tilt_deg(q) for q in a[:, 3:7]) - quat_tilt_deg(a[0, 3:7]) for k, a in acts.items() if k.startswith("distractor")] or [0])
    d_move = max([float(np.linalg.norm(a[:, :2] - a[0, :2], axis=1).max()) for k, a in acts.items() if k.startswith("distractor")] or [0])
    out["R4_target_flat"] = bool(t_tilt < 15)
    out["R4_distractors_undisturbed"] = bool(d_move < 0.05)  # round fruit may roll in place; flag real knocks
    out["_tilts"] = dict(target_max=round(t_tilt, 1), distractor_max_change=round(d_tilt, 1), distractor_max_move=round(d_move, 3))
    # R5 final placement vs instruction
    rel = to_robot(acts["pick"][-1]) - to_robot(acts["target"][-1])
    if "side" in meta:  # mug task: robot's left = +y
        sgn = 1 if meta["side"] == "left" else -1
        out["R5_placement_matches"] = bool(sgn * rel[1] > 0.03 and abs(rel[0]) < 0.12)
    else:
        out["R5_placement_matches"] = bool(np.linalg.norm(rel) < 0.12)
    out["_final_rel_robot_xy"] = np.round(rel, 3).tolist()
    # R6 instruction names the categories
    ins = meta["instruction"].lower()
    objs = meta["objects"]
    out["R6_instruction_matches"] = bool(objs["pick"]["category"].replace("_", " ") in ins and objs["target"]["category"].replace("_", " ") in ins)
    # R7 only the assigned arm moves
    idle = ARM2 if meta["arm"] == "right" else ARM1
    act = ARM1 if meta["arm"] == "right" else ARM2
    ii = [QPOS_NAMES.index(n) for n in idle]
    ia = [QPOS_NAMES.index(n) for n in act]
    idle_dev = float(np.degrees(np.abs(qpos[:, ii] - qpos[0, ii]).max()))
    act_dev = float(np.degrees(np.abs(qpos[:, ia] - qpos[0, ia]).max()))
    out["R7_only_assigned_arm_moves"] = bool(idle_dev < ready_tol_deg and act_dev > 10)
    out["_arm_dev_deg"] = dict(active=round(act_dev, 1), idle=round(idle_dev, 1))
    # R8 head tilt
    ht = float(qpos[0, QPOS_NAMES.index("head_tilt_joint")])
    out["R8_head_tilt_in_range"] = bool(abs(np.degrees(ht) - np.degrees(0.8)) <= head_jitter_deg + 0.1)
    # R9 robot lifted to the work height
    out["R9_work_height"] = bool(abs((top - root_p[2]) - work_height) < 0.005)
    return out


def check_dataset(root, sources):
    import av
    import pyarrow.parquet as pq

    info = json.loads((Path(root) / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    gi = [names.index("left_arm_gripper.pos"), names.index("right_arm_gripper.pos")]
    res = []
    for src in sources:
        e = src["episode_index"]
        chunk = e // info["chunks_size"]
        t = pq.read_table(Path(root) / f"data/chunk-{chunk:03d}/episode_{e:06d}.parquet").to_pydict()
        st = np.array(t["observation.state"], dtype=float)
        ac = np.array(t["action"], dtype=float)
        r = {"episode_index": e}
        frames, motion, bright = {}, {}, {}
        for cam in ("head", "left_wrist", "right_wrist"):
            p = Path(root) / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{e:06d}.mp4"
            imgs = [fr.to_ndarray(format="gray").astype(np.float32) for fr in av.open(str(p)).decode(video=0)]
            frames[cam] = len(imgs)
            bright[cam] = float(np.mean([im.mean() for im in imgs[:: max(1, len(imgs) // 10)]]))
            motion[cam] = float(np.mean([np.abs(imgs[i + 1] - imgs[i]).mean() for i in range(0, len(imgs) - 1, 3)]))
        r["D1_rows_eq_frames"] = bool(all(n == len(st) for n in frames.values()))
        r["D2_finite_and_gripper_range"] = bool(np.isfinite(st).all() and np.isfinite(ac).all() and st[:, gi].min() >= -0.5 and st[:, gi].max() <= 100.5)
        arm = src["arm"]
        cols = [i for i, n in enumerate(names) if n.startswith(f"{arm}_arm_") and not n.endswith("gripper.pos")]
        k = 3
        c = [np.corrcoef(ac[:-k, j], st[k:, j])[0, 1] for j in cols if st[:, j].std() > 0.5]
        r["D3_actions_track_state"] = bool(len(c) > 0 and min(c) > 0.9)
        r["D4_brightness_ok"] = bool(all(20 < b < 235 for b in bright.values()))
        mov, idl = (motion["left_wrist"], motion["right_wrist"]) if arm == "left" else (motion["right_wrist"], motion["left_wrist"])
        r["D5_moving_arm_camera_mapping"] = bool(mov > idl)
        r["_video"] = dict(frames=frames, brightness={k: round(v, 1) for k, v in bright.items()}, motion={k: round(v, 2) for k, v in motion.items()})
        res.append(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--work-height", type=float, default=0.74)
    ap.add_argument("--out", default="/tmp/xle_pilot_validation.json")
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args()
    sources = [json.loads(l) for l in open(Path(args.dataset) / "meta/sim_sources.jsonl")][: args.max_episodes]
    h5 = {}
    for d in args.raw:
        for p in glob.glob(f"{d}/w*/ep_*.h5"):
            h5[(Path(d).name, int(Path(p).stem.split("_")[1]))] = p
    report = []
    for src in sources:
        key = next(k for k in h5 if k[1] == src["seed"] and src["task"].lower().endswith(f"pnp{k[0]}-v1"))
        r = dict(episode_index=src["episode_index"], task=src["task"][11:-3], arm=src["arm"], seed=src["seed"], instruction=src["instruction"])
        r.update(check_raw(h5[key], src, work_height=args.work_height))
        report.append(r)
    ds = {r["episode_index"]: r for r in check_dataset(args.dataset, sources)}
    for r in report:
        r.update({k: v for k, v in ds[r["episode_index"]].items() if k != "episode_index"})
    json.dump(report, open(args.out, "w"), indent=1)
    checks = sorted({k for r in report for k in r if k[:1] in "RD" and k[1].isdigit()})
    print(f"{len(report)} episodes")
    for c in checks:
        bad = [r for r in report if not r[c]]
        print(f"  {c:32s} {len(report) - len(bad):3d}/{len(report)} pass" + (f"   FAIL: {[(b['task'], b['arm'], b['seed']) for b in bad[:6]]}" if bad else ""))


if __name__ == "__main__":
    main()
