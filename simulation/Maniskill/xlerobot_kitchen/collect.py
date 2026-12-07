"""Parallel demonstration collection with the scripted expert (CPU sim backend, no rendering).

Each worker process runs one env (num_envs=1, sim_backend="cpu", obs_mode="none") wrapped in
ManiSkill's RecordEpisode. Only successful episodes are flushed to disk:

  <out>/w000/traj.h5, traj.json   actions + env states per episode (ManiSkill format)
  <out>/w000/meta.jsonl           one line per saved episode: seed, instruction, arm, objects...
  <out>/summary.json              attempts / successes / failure reasons / throughput

Images are rendered later by replaying the env states (see to_lerobot.py), so camera
settings can change without re-collecting. The kitchen is rebuilt on every reset
(reconfiguration_freq=1), which makes every episode reproducible from its seed alone.

  python collect.py --task XLeKitchen-PnPFruit-v1 --episodes 200 --workers 32 --out /path/raw/fruit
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


def worker(args, wid: int, quota: int, queue):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import gymnasium as gym
    import numpy as np
    import torch

    torch.set_num_threads(1)
    import xlerobot_kitchen  # noqa: F401
    from mani_skill.utils.wrappers import RecordEpisode
    from xlerobot_kitchen.experts import ExpertConfig, ScriptedPnP

    out = Path(args.out) / f"w{wid:03d}"
    out.mkdir(parents=True, exist_ok=True)
    env = gym.make(args.task, sim_backend="cpu", obs_mode="none", control_mode="pd_joint_pos_dual_arm",
                   max_episode_steps=args.max_steps, reconfiguration_freq=1, num_envs=1)
    env = RecordEpisode(env, output_dir=str(out), trajectory_name="traj", save_trajectory=True,
                        save_video=False, save_on_reset=False, record_reward=False, record_env_state=True,
                        source_type="motionplanning", source_desc="xlerobot_kitchen scripted expert")
    u = env.unwrapped
    cfg = ExpertConfig()
    saved, attempts, reasons = 0, 0, Counter()
    seed = args.seed_start + wid
    t0 = time.time()
    with open(out / "meta.jsonl", "a") as meta_f:
        while saved < quota and attempts < quota * args.max_attempts_factor:
            attempts += 1
            try:
                env.reset(seed=seed)
                ok, steps, why = ScriptedPnP(env, np.random.RandomState(seed), cfg).run(max_steps=args.max_steps)
            except Exception as e:  # keep the worker alive; a bad scene must not kill the run
                ok, steps, why = False, 0, f"error: {type(e).__name__}: {e}"
            reasons["ok" if ok else why.split(" (")[0]] += 1
            if ok:
                env.flush_trajectory()
                meta = dict(episode_id=int(env._episode_id), seed=int(seed), task=args.task, steps=int(steps),
                            **u.episode_metadata())
                meta_f.write(json.dumps(meta) + "\n")
                meta_f.flush()
                saved += 1
            else:
                env.flush_trajectory(save=False)
            seed += args.workers
            queue.put(("progress", wid, ok))
    env.close()
    queue.put(("done", wid, dict(saved=saved, attempts=attempts, reasons=dict(reasons), secs=time.time() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", type=int, default=100, help="successful episodes to collect")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--max-attempts-factor", type=int, default=5)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    quotas = [args.episodes // args.workers + (1 if i < args.episodes % args.workers else 0) for i in range(args.workers)]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(args, i, q, queue), daemon=False) for i, q in enumerate(quotas) if q > 0]
    t0 = time.time()
    for p in procs:
        p.start()
    done, results, n_ok, n_all = 0, {}, 0, 0
    while done < len(procs):
        kind, wid, payload = queue.get()
        if kind == "progress":
            n_all += 1
            n_ok += bool(payload)
            if n_all % max(1, args.workers) == 0:
                el = time.time() - t0
                print(f"[collect] {n_ok}/{args.episodes} saved, {n_all} attempts, "
                      f"success {n_ok / n_all:.0%}, {3600 * n_ok / el:.0f} eps/h", flush=True)
        else:
            results[wid] = payload
            done += 1
    for p in procs:
        p.join()
    reasons = Counter()
    for r in results.values():
        reasons.update(r["reasons"])
    secs = time.time() - t0
    summary = dict(task=args.task, saved=sum(r["saved"] for r in results.values()),
                   attempts=sum(r["attempts"] for r in results.values()), reasons=dict(reasons),
                   workers=args.workers, wall_secs=secs,
                   eps_per_hour=3600 * sum(r["saved"] for r in results.values()) / secs)
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
