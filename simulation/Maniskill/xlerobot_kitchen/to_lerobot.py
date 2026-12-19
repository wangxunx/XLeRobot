"""Render collected kitchen episodes and write a LeRobot v2.1 dataset.

openpi (the pi0.5 training code used here) pins lerobot @ 0cf8648, whose dataset format is
v2.1 and which requires gymnasium 0.29 (ManiSkill needs gymnasium >= 1.0), so this script
writes the v2.1 layout directly; ``scripts/validate_lerobot.py`` then loads the result with
the pinned lerobot in its own venv.

For every saved episode (collect.py output) the kitchen is rebuilt from its seed, each
recorded env state is restored and the three robot cameras are rendered. State / action are
mapped to the real XLeRobot keys and units with joint_map.yaml (degrees, gripper 0..100).

  <out>/meta/info.json, episodes.jsonl, tasks.jsonl, episodes_stats.jsonl
  <out>/data/chunk-000/episode_000000.parquet
  <out>/videos/chunk-000/observation.images.head/episode_000000.mp4  (AV1, as lerobot)

  python to_lerobot.py --raw /data/raw/fruit /data/raw/bread --out /data/lerobot/xle_kitchen --workers 16
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
FPS = 30
CHUNK = 1000
CODEBASE_VERSION = "v2.1"
ROBOT_TYPE = "xlerobot"


def _robot_mod():
    from xlerobot_kitchen import robot

    return robot


# ------------------------------------------------------------------ joint mapping
def default_joint_map() -> Path:
    """joint_map_xle040.yaml (real XLeRobot 0.4.0 calibration, option A) for XLE_HW=xle040 -
    joint_map_xle040_planb.yaml with XLE_CALIB=planb - else the identity placeholder.
    XLE_CALIB=none (no real-robot calibration) has no default: pass --joint-map explicitly."""
    if os.environ.get("XLE_CALIB") == "none":
        raise SystemExit("XLE_CALIB=none: no calibrated joint map - pass --joint-map")
    if os.environ.get("XLE_HW") != "xle040":
        return HERE / "joint_map.yaml"
    return HERE / ("joint_map_xle040_planb.yaml" if os.environ.get("XLE_CALIB") == "planb" else "joint_map_xle040.yaml")


class JointMap:
    def __init__(self, path=None):
        path = path or default_joint_map()
        self.path = str(path)
        cfg = yaml.safe_load(Path(path).read_text())
        self.keys = cfg["keys"]
        self.names = [k["key"] for k in self.keys]
        self.cameras = cfg["cameras"]
        self.jaw_open = float(cfg["jaw_open_rad"])

    def gripper_value(self, spec, rad):
        q0, q100 = spec.get("q0_rad", 0.0), spec.get("q100_rad", self.jaw_open)
        return 100.0 * (rad - q0) / (q100 - q0)

    def gripper_rad(self, spec, value):
        q0, q100 = spec.get("q0_rad", 0.0), spec.get("q100_rad", self.jaw_open)
        return q0 + value / 100.0 * (q100 - q0)

    def _joint(self, spec, rad):
        return spec["sign"] * (np.degrees(rad) - spec["offset_deg"])

    def state(self, qpos, qvel, qidx) -> np.ndarray:
        yaw = qpos[qidx["root_z_rotation_joint"]]
        vx, vy = qvel[qidx["root_x_axis_joint"]], qvel[qidx["root_y_axis_joint"]]
        base = dict(base_forward=np.cos(yaw) * vx + np.sin(yaw) * vy,
                    base_lateral=-np.sin(yaw) * vx + np.cos(yaw) * vy,
                    base_yaw=np.degrees(qvel[qidx["root_z_rotation_joint"]]))
        return self._vector(lambda s: qpos[qidx[s]], base)

    def action(self, a, qpos, qidx) -> np.ndarray:
        """Controller action (pd_joint_pos_dual_arm, 16) -> real action layout (17)."""
        from xlerobot_kitchen.kitchen_env import ARM1, ARM2, GRIPPER_ACTION_SCALE, JAW_RANGE

        target = {n: a[i] for i, n in enumerate(ARM1)}
        target.update({n: a[5 + i] for i, n in enumerate(ARM2)})
        # the fin-ray agent closes below 0 (jaw_lower -0.26): clipping at the stock 0 recorded every
        # "close" as ~12 % open on the real gripper
        lo = getattr(self, "jaw_lower", JAW_RANGE[0])
        target["Jaw"] = np.clip(a[10] * GRIPPER_ACTION_SCALE, lo, JAW_RANGE[1])
        target["Jaw_2"] = np.clip(a[11] * GRIPPER_ACTION_SCALE, lo, JAW_RANGE[1])
        # head: normalised delta controller ([-1, 1] -> +-0.1 rad) around the current position
        target["head_pan_joint"] = qpos[qidx["head_pan_joint"]] + 0.1 * a[12]
        target["head_tilt_joint"] = qpos[qidx["head_tilt_joint"]] + 0.1 * a[13]
        base = dict(base_forward=a[14], base_lateral=0.0, base_yaw=np.degrees(a[15]))
        return self._vector(lambda s: target[s], base)

    def _vector(self, get, base) -> np.ndarray:
        out = np.zeros(len(self.keys), dtype=np.float32)
        for i, spec in enumerate(self.keys):
            if spec["kind"] == "joint":
                out[i] = self._joint(spec, get(spec["sim"]))
            elif spec["kind"] == "gripper":
                out[i] = np.clip(self.gripper_value(spec, get(spec["sim"])), 0.0, 100.0)
            else:
                out[i] = base[spec["sim"]]
        return out


# ------------------------------------------------------------------ helpers
def pick_render_devices(k: int = 1) -> list[str]:
    """Up to ``k`` idle AMD GPUs by PCI bus (VRAM < 5 %, use < 10 %); the machine is shared."""
    try:
        out = subprocess.run(["rocm-smi", "--showbus", "--showuse", "--showmemuse"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ["cpu"]
    import re

    bus = dict(re.findall(r"GPU\[(\d+)\]\s*:\s*PCI Bus:\s*([0-9A-Fa-f:.]+)", out))
    use = dict(re.findall(r"GPU\[(\d+)\]\s*:\s*GPU use \(%\):\s*(\d+)", out))
    vram = dict(re.findall(r"GPU\[(\d+)\]\s*:\s*GPU Memory Allocated \(VRAM%\):\s*(\d+)", out))
    idle = [f"pci:{bus[g].split(':')[1].lower()}" for g in sorted(bus, key=int)  # SAPIEN short form
            if int(use.get(g, 100)) < 10 and int(vram.get(g, 100)) < 5]
    return idle[:k] or ["cpu"]


def h5_group_to_dict(g):
    import h5py

    return {k: (h5_group_to_dict(v) if isinstance(v, h5py.Group) else v[()]) for k, v in g.items()}


def index_state(d, t):
    return {k: (index_state(v, t) if isinstance(v, dict) else v[t][None]) for k, v in d.items()}


def vec_stats(x: np.ndarray) -> dict:
    x = x.reshape(len(x), -1).astype(np.float64)
    return dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0).tolist(),
                std=x.std(0).tolist(), count=[int(len(x))])


def image_stats(frames: list[np.ndarray]) -> dict:
    """Per-channel stats of frames scaled to [0, 1], shaped (3, 1, 1) like lerobot."""
    x = np.stack(frames[:: max(1, len(frames) // 100)]).astype(np.float64) / 255.0  # (n, H, W, 3)
    c = lambda v: [[[float(e)]] for e in v]  # noqa: E731
    return dict(min=c(x.min((0, 1, 2))), max=c(x.max((0, 1, 2))), mean=c(x.mean((0, 1, 2))),
                std=c(x.std((0, 1, 2))), count=[int(len(frames))])


GOP = 10  # lerobot uses 2 (fastest seeking); 10 cuts the size ~3x and still seeks quickly


def encode_video(frames: list[np.ndarray], path: Path, fps: int = FPS):
    """AV1 / yuv420p / CRF 30 like lerobot v2.1, with a longer GOP to save disk."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as c:
        s = c.add_stream("libsvtav1", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"crf": "30", "g": str(GOP), "preset": "10"}
        for f in frames:
            for pkt in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


# ------------------------------------------------------------------ episodes
def list_episodes(raw_dirs):
    """Episodes written by collect.py: <raw>/w*/ep_<seed>.h5 + meta.jsonl (keyed by seed)."""
    eps = []
    for raw in raw_dirs:
        for wdir in sorted(Path(raw).glob("w*")):
            meta = {}
            if (wdir / "meta.jsonl").exists():
                for line in (wdir / "meta.jsonl").read_text().splitlines():
                    if line.strip():
                        m = json.loads(line)
                        meta[int(m["seed"])] = m
            for h5 in sorted(wdir.glob("ep_*.h5")):
                seed = int(h5.stem.split("_")[1])
                m = meta.get(seed, {})
                eps.append(dict(env_id=m.get("task"), h5=str(h5), seed=seed, meta=m))
    return eps


def worker(args, jobs, task_index, queue, render_device):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(HERE.parent))
    import gymnasium as gym
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    torch.set_num_threads(1)
    import xlerobot_kitchen  # noqa: F401
    from xlerobot_kitchen.kitchen_env import QPOS_NAMES

    office = any(ep["env_id"].startswith("XLeOffice-") for _, ep in jobs)
    if office:
        import xlerobot_office  # noqa: F401

    jm = JointMap(args.joint_map)
    qidx = {n: i for i, n in enumerate(QPOS_NAMES)}
    sizes = {cam: (args.wrist_height, args.wrist_width) if "arm" in cam else (args.height, args.width)
             for cam in jm.cameras}
    envs = {}
    out = Path(args.out)
    for ep_index, ep in jobs:
        # office episodes collected with collect.py --objects were built from that pick group: rebuild the
        # same one (else the rendered object can differ from the simulated one, e.g. a marker drawn where
        # the eraser was handed over). Old metas lack "pick_groups": use the recorded pick category.
        groups = None
        if ep["env_id"].startswith("XLeOffice-"):
            groups = ep["meta"].get("pick_groups") or [ep["meta"]["objects"]["pick"]["category"]]
        key = (ep["env_id"], tuple(groups or ()))
        if key not in envs:
            # office: sim robot / objects composited over the 3DGS office (needs depth + segmentation and
            # the gs/server.py render server); background="none" renders the plain sim
            is_office = ep["env_id"].startswith("XLeOffice-")
            extra = dict(background=None if args.background == "none" else "gs") if is_office else {}
            if groups:
                extra["pick_groups"] = list(groups)
            envs[key] = gym.make(
                ep["env_id"], sim_backend="cpu", control_mode="pd_joint_pos_dual_arm",
                obs_mode="rgb+depth+segmentation" if extra.get("background") == "gs" else "rgb",
                reconfiguration_freq=1, render_backend=render_device,
                sensor_configs=_robot_mod().sensor_overrides({cam: (w, h) for cam, (h, w) in sizes.items()}), **extra)
        env = envs[key]
        u = env.unwrapped
        jm.jaw_lower = float(getattr(u.agent, "jaw_lower", 0.0))
        with h5py.File(ep["h5"], "r") as f:
            actions = f["actions"][()]
            states = h5_group_to_dict(f["env_states"])
        forced = ep["meta"].get("forced_arm")
        opts = ep["meta"].get("reset_options") or (dict(arm=forced) if forced else None)
        env.reset(seed=ep["seed"], options=opts)
        if groups:  # the rebuilt pick object must be the simulated one
            got, want = u.task_objs["pick"].model, ep["meta"]["objects"]["pick"]["model"]
            assert got == want, f"seed {ep['seed']}: rebuilt pick {got} != collected {want}"
        composite = getattr(u, "background", None) == "gs"
        T = len(actions)
        frames = {cam: [] for cam in jm.cameras}
        st, ac = np.zeros((T, len(jm.names)), np.float32), np.zeros((T, len(jm.names)), np.float32)
        for t in range(T):
            u.set_state_dict(index_state(states, t))
            obs = u.get_obs()
            qpos = obs["agent"]["qpos"][0].cpu().numpy().astype(np.float64)
            qvel = obs["agent"]["qvel"][0].cpu().numpy().astype(np.float64)
            imgs = u.composite_sensor_images(obs) if composite else None
            for cam in jm.cameras:
                frames[cam].append(imgs[cam] if composite else obs["sensor_data"][cam]["rgb"][0].cpu().numpy())
            st[t] = jm.state(qpos, qvel, qidx)
            ac[t] = jm.action(actions[t].astype(np.float64), qpos, qidx)
        chunk = ep_index // CHUNK
        stats = {}
        for cam, key in jm.cameras.items():
            vk = f"observation.images.{key}"
            encode_video(frames[cam], out / f"videos/chunk-{chunk:03d}/{vk}/episode_{ep_index:06d}.mp4")
            stats[vk] = image_stats(frames[cam])
        task = ep["meta"]["instruction"]
        ti = task_index[task]
        n = len(jm.names)
        cols = {
            "observation.state": pa.array(list(st), type=pa.list_(pa.float32(), n)),
            "action": pa.array(list(ac), type=pa.list_(pa.float32(), n)),
            "timestamp": pa.array(np.arange(T, dtype=np.float32) / FPS),
            "frame_index": pa.array(np.arange(T, dtype=np.int64)),
            "episode_index": pa.array(np.full(T, ep_index, dtype=np.int64)),
            "index": pa.array(np.zeros(T, dtype=np.int64)),  # global index, filled in by main()
            "task_index": pa.array(np.full(T, ti, dtype=np.int64)),
        }
        p = out / f"data/chunk-{chunk:03d}/episode_{ep_index:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols), p)
        stats["observation.state"] = vec_stats(st)
        stats["action"] = vec_stats(ac)
        stats["timestamp"] = vec_stats(np.arange(T, dtype=np.float32)[:, None] / FPS)
        stats["frame_index"] = vec_stats(np.arange(T)[:, None])
        stats["episode_index"] = vec_stats(np.full((T, 1), ep_index))
        stats["task_index"] = vec_stats(np.full((T, 1), ti))
        res = dict(episode_index=ep_index, length=T, task=task, stats=stats,
                   source=dict(ep["meta"], env_id=ep["env_id"], seed=ep["seed"]))
        # per-episode result on disk (atomic) so an interrupted conversion can resume
        prog = out / ".progress" / f"ep_{ep_index:06d}.json"
        prog.parent.mkdir(parents=True, exist_ok=True)
        tmp = prog.with_name(f".{prog.name}.tmp")
        tmp.write_text(json.dumps(res))
        os.replace(tmp, prog)
        queue.put(res)
    queue.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True, help="collect.py output dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--wrist-width", type=int, default=320)
    ap.add_argument("--wrist-height", type=int, default=240)
    ap.add_argument("--render-device", default="auto", help="auto | cpu | comma list of pci:<bus hex>, e.g. pci:43,pci:63")
    ap.add_argument("--render-gpus", type=int, default=2, help="with auto: number of idle GPUs to spread rendering over")
    ap.add_argument("--joint-map", default=None, help="default: joint_map_xle040.yaml for XLE_HW=xle040, else joint_map.yaml")
    ap.add_argument("--background", default="gs", choices=["gs", "none"],
                    help="office tasks: composite the 3DGS office (gs/server.py must run) or plain sim")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--episodes-per-worker", type=int, default=8, help="worker processes are recycled after this")
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "meta/info.json").exists():
        raise SystemExit(f"{out} already contains a dataset")
    devices = pick_render_devices(args.render_gpus) if args.render_device == "auto" else args.render_device.split(",")
    print(f"[to_lerobot] render devices: {devices}", flush=True)

    eps = list_episodes(args.raw)[: args.max_episodes]
    eps = [e for e in eps if e["meta"].get("instruction") and e["env_id"]]
    tasks = sorted({e["meta"]["instruction"] for e in eps})
    task_index = {t: i for i, t in enumerate(tasks)}
    jobs = list(enumerate(eps))
    # Each kitchen rebuild leaks memory (~0.2 GB per reset), so every worker process converts at
    # most --episodes-per-worker episodes and is then replaced by a fresh one.
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    results = {}
    # rendering profile: hardware look (XLE_HW, see robot.py) + camera sizes. Never resume a
    # conversion that was started with a different profile (mixed looks in one dataset).
    sys.path.insert(0, str(HERE.parent))
    from xlerobot_kitchen import robot as _robot

    from xlerobot_kitchen.kitchen_env import WORK_HEIGHT

    # physics setup must match the collection: the robot is lifted for XLE_WORK_HEIGHT
    bad = {e["meta"].get("work_height") for e in eps} - {WORK_HEIGHT}
    if bad:
        raise SystemExit(f"episodes were collected with work_height {bad}, this process has {WORK_HEIGHT} "
                         "(set XLE_WORK_HEIGHT like for collect.py)")
    render = dict(hw_profile=_robot.HW, arms=_robot.ARMS, work_height=WORK_HEIGHT,
                  joint_map=Path(args.joint_map or default_joint_map()).name,
                  calibration=_robot.CALIBRATION_FILE if _robot.USE_CALIBRATION else None, head=[args.width, args.height], wrist=[args.wrist_width, args.wrist_height],
                  wrist_fovy_deg=((round(float(np.degrees(_robot.calibrated_fovy("fetch_left_arm_camera"))), 2),
                                   round(float(np.degrees(_robot.calibrated_fovy("fetch_right_arm_camera"))), 2))
                                  if _robot.USE_CALIBRATION else (_robot.XlerobotFront.WRIST_FOVY_DEG if _robot.V040_LOOK else None)),
                  head_fovy_deg=(round(float(np.degrees(_robot.calibrated_fovy("fetch_head"))), 2) if _robot.USE_CALIBRATION
                                 else (_robot.XlerobotFront.HEAD_FOVY_DEG if _robot.V040_LOOK else 91.67)),
                  wrist_optical_centre_m=_robot.WRIST_LENS_FRONT if _robot.V040_LOOK else None)
    (out / ".progress").mkdir(parents=True, exist_ok=True)
    prof = out / ".progress" / "render.json"
    if prof.exists() and json.loads(prof.read_text()) != render:
        raise SystemExit(f"{out} has a partial conversion with render profile {prof.read_text()}, now {render}: "
                         "delete it or use the same XLE_HW / sizes")
    prof.write_text(json.dumps(render))
    for f in (out / ".progress").glob("ep_*.json"):  # resume an interrupted conversion
        r = json.loads(f.read_text())
        results[r["episode_index"]] = r
    todo = [j for j in jobs if j[0] not in results]
    if results:
        print(f"[to_lerobot] resuming: {len(results)} episodes already converted, {len(todo)} to go", flush=True)
    E = max(1, args.episodes_per_worker)
    chunks = [todo[i:i + E] for i in range(0, len(todo), E)]
    n_workers = max(1, min(args.workers, len(chunks)))
    t0 = time.time()
    procs, launched = [], 0

    def launch():
        nonlocal launched
        p = ctx.Process(target=worker, args=(args, chunks[launched], task_index, queue, devices[launched % len(devices)]))
        p.start()
        procs.append(p)
        launched += 1

    for _ in range(min(n_workers, len(chunks))):
        launch()
    finished = 0
    import queue as _q

    def abort(msg):
        # A crashed renderer (e.g. Vulkan DeviceLost on a shared GPU) can leave its siblings hung on
        # the same device: kill them all so the caller can resume from .progress/.
        for p in procs:
            if p.is_alive():
                p.kill()
        raise SystemExit(msg)

    while finished < len(chunks):
        try:
            r = queue.get(timeout=60)
        except _q.Empty:
            dead = [p for p in procs if not p.is_alive() and p.exitcode not in (0, None)]
            if dead:
                abort(f"{len(dead)} worker(s) crashed (exit codes {[p.exitcode for p in dead]})")
            continue
        if r is None:
            finished += 1
            # reap finished workers: every Process keeps pipe/sentinel fds open until closed
            # (the first v2 run died with "Too many open files" after ~480 workers)
            for p in [p for p in procs if not p.is_alive()]:
                p.join()
                if p.exitcode not in (0, None):
                    abort(f"worker crashed (exit code {p.exitcode})")
                p.close()
                procs.remove(p)
            if launched < len(chunks):
                launch()
            continue
        results[r["episode_index"]] = r
        if len(results) % 50 == 0:
            print(f"[to_lerobot] {len(results)}/{len(jobs)} episodes, {time.time() - t0:.0f}s", flush=True)
    for p in procs:
        p.join()
    assert len(results) == len(jobs), f"only {len(results)}/{len(jobs)} episodes converted"
    results = {int(k): v for k, v in results.items()}

    # global frame index (needs all episode lengths)
    import pyarrow.parquet as pq
    import pyarrow as pa

    offset = 0
    for i in range(len(jobs)):
        T = results[i]["length"]
        p = out / f"data/chunk-{i // CHUNK:03d}/episode_{i:06d}.parquet"
        tbl = pq.read_table(p)
        tbl = tbl.set_column(tbl.schema.get_field_index("index"), "index", pa.array(np.arange(offset, offset + T, dtype=np.int64)))
        pq.write_table(tbl, p)
        results[i]["stats"]["index"] = vec_stats(np.arange(offset, offset + T)[:, None])
        offset += T

    jm = JointMap(args.joint_map)
    n = len(jm.names)
    vid = lambda h, w: dict(dtype="video", shape=[h, w, 3], names=["height", "width", "channels"],  # noqa: E731
                            info={"video.height": h, "video.width": w, "video.codec": "av1",
                                  "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                                  "video.fps": FPS, "video.channels": 3, "has_audio": False})
    features = {
        "observation.state": dict(dtype="float32", shape=[n], names=jm.names),
        "action": dict(dtype="float32", shape=[n], names=jm.names),
    }
    for cam, key in jm.cameras.items():
        h, w = (args.wrist_height, args.wrist_width) if "arm" in cam else (args.height, args.width)
        features[f"observation.images.{key}"] = vid(h, w)
    for k, dt in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                  ("index", "int64"), ("task_index", "int64")):
        features[k] = dict(dtype=dt, shape=[1], names=None)
    info = dict(
        codebase_version=CODEBASE_VERSION, robot_type=ROBOT_TYPE, total_episodes=len(jobs), total_frames=offset,
        total_tasks=len(tasks), total_videos=len(jobs) * len(jm.cameras), total_chunks=(len(jobs) - 1) // CHUNK + 1,
        chunks_size=CHUNK, fps=FPS, splits={"train": f"0:{len(jobs)}"},
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        features=features,
    )
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta/info.json").write_text(json.dumps(info, indent=4))
    (out / "meta/sim_render.json").write_text(json.dumps(render, indent=1))
    with open(out / "meta/tasks.jsonl", "w") as f:
        for t, i in task_index.items():
            f.write(json.dumps(dict(task_index=i, task=t)) + "\n")
    with open(out / "meta/episodes.jsonl", "w") as f, open(out / "meta/episodes_stats.jsonl", "w") as fs, \
            open(out / "meta/sim_sources.jsonl", "w") as fsrc:
        for i in range(len(jobs)):
            r = results[i]
            f.write(json.dumps(dict(episode_index=i, tasks=[r["task"]], length=r["length"])) + "\n")
            fs.write(json.dumps(dict(episode_index=i, stats=r["stats"])) + "\n")
            fsrc.write(json.dumps(dict(episode_index=i, **r["source"])) + "\n")
    import shutil

    shutil.rmtree(out / ".progress", ignore_errors=True)
    print(f"[to_lerobot] wrote {len(jobs)} episodes / {offset} frames / {len(tasks)} tasks to {out} "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
