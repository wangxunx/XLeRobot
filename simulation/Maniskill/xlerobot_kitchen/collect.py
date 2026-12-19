"""Parallel demonstration collection with the scripted expert (CPU sim backend, no rendering).

Each worker process runs one env (num_envs=1, sim_backend="cpu", obs_mode="none"). Every
successful episode is written to its own file, atomically (tmp + rename), so killing the run
never corrupts data that is already on disk, and the run can simply be restarted:

  <out>/w000/ep_0100005.h5   actions [T, 16] + env_states (nested, [T+1, ...]); attrs: env_id,
                             seed, control_mode, steps
  <out>/w000/meta.jsonl      one line per saved episode: seed, instruction, arm, objects...
  <out>/summary.json         attempts / successes / failure reasons / throughput (this run)

Restarting with the same --out collects only the missing episodes and continues with seeds
above the largest one already used. The kitchen is rebuilt on every reset
(reconfiguration_freq=1), so every episode is reproducible from its seed; images are rendered
later by replaying the env states (to_lerobot.py).

  python collect.py --task XLeKitchen-PnPFruit-v1 --episodes 500 --workers 64 --out /data/raw/fruit
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

CONTROL_MODE = "pd_joint_pos_dual_arm"


def _to_np(d):
    import numpy as np

    return {k: (_to_np(v) if isinstance(v, dict) else np.asarray(v.cpu() if hasattr(v, "cpu") else v)[0]) for k, v in d.items()}


def _stack(states):
    import numpy as np

    first = states[0]
    return {k: (_stack([s[k] for s in states]) if isinstance(first[k], dict) else np.stack([s[k] for s in states]))
            for k in first}


def _write_group(g, d):
    for k, v in d.items():
        if isinstance(v, dict):
            _write_group(g.create_group(k), v)
        else:
            g.create_dataset(k, data=v, compression="gzip", compression_opts=4)


def save_episode(path: Path, env_id: str, seed: int, actions, states, arm: str):
    import h5py
    import numpy as np

    tmp = path.with_name(f".{path.name}.tmp")
    with h5py.File(tmp, "w") as f:
        # replay must reset with the same seed AND forced arm to rebuild the same scene
        f.attrs.update(env_id=env_id, seed=seed, arm=arm, control_mode=CONTROL_MODE, steps=len(actions))
        f.create_dataset("actions", data=np.asarray(actions, dtype=np.float32))
        _write_group(f.create_group("env_states"), _stack(states))
    os.replace(tmp, path)


# Physics sanity of a successful episode (pilot validation 2026-12-16): a release can flick the object off
# the rigid SO-101 jaw collision (croissant thrown at 2.6 m/s / 105 rad/s, then landing on the plate - still
# a "success"), and round fruit can still be rolling when the episode starts. Such episodes are dropped.
# Also dropped: an arm joint pushed far off its (stiff) drive target - only possible when a contact blows up
# (a cup wedged between the fingers and a plate twisted the wrist roll by 64 deg) - and a container tipped by
# the demo (an apple dropped into a bowl rocked it by 27 deg; a cup set down against a bowl tilted it 22 deg).
MAX_PICK_SPEED, MAX_OTHER_SPEED, MAX_ANG_SPEED, MAX_START_SPEED = 1.5, 0.5, 60.0, 0.05  # m/s, m/s, rad/s, m/s
MAX_JOINT_TRACK_DEG, MAX_TARGET_TILT_DEG = 20.0, 15.0


def physics_glitch(states, actions=None) -> str | None:
    import numpy as np

    st = _stack(states)
    actors = st["actors"]
    tq = actors[[k for k in actors if k.startswith("target")][0]][:, 3:7]
    tilt = np.degrees(np.arccos(np.clip(np.abs(1 - 2 * (tq[:, 1] ** 2 + tq[:, 2] ** 2)), 0, 1)))
    if tilt.max() > MAX_TARGET_TILT_DEG:
        return "glitch: target tipped"
    if actions is not None and len(actions) > 3:
        from xlerobot_kitchen.kitchen_env import ARM1, ARM2, QPOS_NAMES

        rob = next(v for k, v in st["articulations"].items() if k.startswith("xlerobot"))
        qi = [QPOS_NAMES.index(n) for n in ARM1 + ARM2]
        q = rob[:, 13:13 + len(QPOS_NAMES)][:, qi]
        a = np.asarray(actions)[:, :10]  # pd_joint_pos_dual_arm: absolute arm targets (rad), arm1 then arm2
        err = np.degrees(np.abs(a[:-3] - q[4:len(a) + 1]))
        if err.max() > MAX_JOINT_TRACK_DEG:
            return "glitch: arm joint pushed off target"
    for name, a in actors.items():
        v = np.linalg.norm(a[:, 7:10], axis=1)
        w = np.linalg.norm(a[:, 10:13], axis=1)
        role = name.rsplit("_", 1)[0]
        if v[:10].max() > MAX_START_SPEED:
            return f"glitch: {role} moving at start"
        if v.max() > (MAX_PICK_SPEED if role == "pick" else MAX_OTHER_SPEED) or w.max() > MAX_ANG_SPEED:
            return f"glitch: {role} too fast"
    return None


class EpisodeRecorder:
    """Thin wrapper that records actions and env states of the current episode."""

    def __init__(self, env):
        self.env, self.u = env, env.unwrapped
        self.actions, self.states = [], []

    def reset(self, **kw):
        out = self.env.reset(**kw)
        self.actions, self.states = [], [_to_np(self.u.get_state_dict())]
        return out

    def step(self, action):
        out = self.env.step(action)
        self.actions.append(action)
        self.states.append(_to_np(self.u.get_state_dict()))
        return out

    @property
    def unwrapped(self):
        return self.u


def task_plugin(task: str) -> dict:
    """Expert, env kwargs and per-episode side option for a task id (kitchen PnP or office handover)."""
    if task.startswith("XLeOffice-"):
        import xlerobot_office  # noqa: F401
        from xlerobot_office.expert import ScriptedHandover

        # side option: the giver arm (alternated / forced like the kitchen arm); no background while collecting
        return dict(make_expert=lambda env, rng: ScriptedHandover(env, rng), side_key="giver", max_steps=1200,
                    make_kwargs=dict(background=None))
    import xlerobot_kitchen  # noqa: F401
    from xlerobot_kitchen.experts import ExpertConfig, ScriptedPnP

    cfg = ExpertConfig()
    return dict(make_expert=lambda env, rng: ScriptedPnP(env, rng, cfg), side_key="arm", max_steps=600, make_kwargs={})


def existing_episodes(out: Path):
    """(count, max seed) of episodes already saved under ``out``."""
    seeds = [int(p.stem.split("_")[1]) for p in out.glob("w*/ep_*.h5")]
    return len(seeds), (max(seeds) if seeds else -1)


def worker(args, wid: int, quota: int, seed_start: int, n_workers: int, queue):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import gymnasium as gym
    import numpy as np
    import torch

    torch.set_num_threads(1)
    plugin = task_plugin(args.task)
    max_steps = args.max_steps or plugin["max_steps"]

    out = Path(args.out) / f"w{wid:03d}"
    out.mkdir(parents=True, exist_ok=True)
    env = gym.make(args.task, sim_backend="cpu", obs_mode="none", control_mode=CONTROL_MODE,
                   max_episode_steps=max_steps, reconfiguration_freq=1, num_envs=1,
                   render_backend=args.render_backend, **plugin["make_kwargs"],
                   **(dict(pick_groups=args.objects.split(",")) if args.objects else {}))
    rec = EpisodeRecorder(env)
    u = env.unwrapped
    saved, attempts, reasons = 0, 0, Counter()
    seed = seed_start + wid
    t0 = time.time()
    while saved < quota and attempts < args.attempts_per_worker:
        attempts += 1
        try:
            # alternate the arm by seed: exactly balanced left/right attempts; the forced arm
            # survives kitchen rebuilds inside reset (options are passed along)
            arm = args.arm if args.arm in ("left", "right") else ("left", "right")[(seed // n_workers) % 2]
            rec.reset(seed=seed, options={plugin["side_key"]: arm})
            ok, steps, why = plugin["make_expert"](rec, np.random.RandomState(seed)).run(max_steps=max_steps)
        except Exception as e:  # keep the worker alive; a bad scene must not kill the run
            ok, steps, why = False, 0, f"error: {type(e).__name__}"
        if ok:
            glitch = physics_glitch(rec.states, rec.actions)
            if glitch:
                ok, why = False, glitch
        reasons["ok" if ok else why.split(" (")[0]] += 1
        if ok:
            save_episode(out / f"ep_{seed:07d}.h5", args.task, seed, rec.actions, rec.states, arm)
            meta = dict(seed=int(seed), task=args.task, steps=int(steps), forced_arm=arm,
                        reset_options={plugin["side_key"]: arm}, **u.episode_metadata())
            if args.objects:  # to_lerobot rebuilds the scene with the same pick group
                meta["pick_groups"] = args.objects.split(",")
            with open(out / "meta.jsonl", "a") as f:
                f.write(json.dumps(meta) + "\n")
            saved += 1
        seed += n_workers
        queue.put(("progress", wid, ok))
    env.close()
    queue.put(("done", wid, dict(saved=saved, attempts=attempts, reasons=dict(reasons), secs=time.time() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", type=int, default=100, help="total successful episodes wanted in --out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None, help="default: 600 kitchen, 900 office")
    ap.add_argument("--max-attempts-factor", type=int, default=5, help="stop after episodes * factor attempts")
    ap.add_argument("--attempts-per-worker", type=int, default=8, help="worker processes are recycled after this")
    ap.add_argument("--render-backend", default="none", help="no rendering needed while collecting (saves ~1.5 GB/worker)")
    ap.add_argument("--objects", default=None, help="office tasks: comma list of pick categories (balance a dataset)")
    ap.add_argument("--arm", default="alternate", choices=["alternate", "left", "right"],
                    help="alternate by seed (balanced attempts) or force one arm, e.g. to top up the weaker one")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    have, max_seed = existing_episodes(out)
    todo = args.episodes - have
    if todo <= 0:
        print(f"[collect] {out} already has {have} episodes")
        return
    next_seed = max(args.seed_start, max_seed + 1)
    print(f"[collect] {have} episodes present, collecting {todo} more from seed {next_seed}", flush=True)

    # Rounds of short-lived workers: each process makes at most --attempts-per-worker attempts,
    # because every kitchen rebuild leaks memory (~0.2 GB per reset on top of ~2.4 GB) and 64
    # long-lived workers were OOM-killed at 173 GB.
    ctx = mp.get_context("spawn")
    t0 = time.time()
    reasons, n_ok, n_all = Counter(), 0, 0
    while True:
        have, _ = existing_episodes(out)
        todo = args.episodes - have
        if todo <= 0 or n_all >= args.episodes * args.max_attempts_factor:
            break
        n_workers = min(args.workers, todo)
        quotas = [todo // n_workers + (1 if i < todo % n_workers else 0) for i in range(n_workers)]
        queue = ctx.Queue()
        procs = [ctx.Process(target=worker, args=(args, i, q, next_seed, n_workers, queue)) for i, q in enumerate(quotas)]
        next_seed += n_workers * args.attempts_per_worker
        for p in procs:
            p.start()
        done = 0
        while done < len(procs):
            kind, wid, payload = queue.get()
            if kind == "progress":
                n_all += 1
                n_ok += bool(payload)
            else:
                reasons.update(payload["reasons"])
                done += 1
        for p in procs:
            p.join()
        el = time.time() - t0
        print(f"[collect] {existing_episodes(out)[0]}/{args.episodes} saved, "
              f"{n_all} attempts this run, success {n_ok / max(n_all, 1):.0%}, {3600 * n_ok / el:.0f} eps/h", flush=True)
    secs = time.time() - t0
    total, _ = existing_episodes(out)
    summary = dict(task=args.task, saved_this_run=n_ok, total=total, attempts=n_all, reasons=dict(reasons),
                   workers=args.workers, attempts_per_worker=args.attempts_per_worker, wall_secs=secs,
                   eps_per_hour=3600 * n_ok / secs)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
