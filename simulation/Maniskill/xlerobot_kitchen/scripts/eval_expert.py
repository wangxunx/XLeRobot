"""Evaluate the scripted expert: success rate, failure reasons and per-episode diagnostics.

  python eval_expert.py --tasks XLeKitchen-PnPMug-v1 --seeds 40 --workers 40 --out /tmp/xle_eval.jsonl
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

TASKS = ["XLeKitchen-PnPBread-v1", "XLeKitchen-PnPFruit-v1", "XLeKitchen-PnPMug-v1"]


def run(job):
    task, seeds, seed_offset, cfg_over, env_kwargs = job
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import gymnasium as gym
    import numpy as np
    import torch

    torch.set_num_threads(1)
    import xlerobot_kitchen  # noqa: F401
    from xlerobot_kitchen.experts import ExpertConfig, ScriptedPnP

    cfg = ExpertConfig(**cfg_over)

    env = gym.make(task, sim_backend="cpu", obs_mode="none", control_mode="pd_joint_pos_dual_arm",
                   max_episode_steps=600, reconfiguration_freq=1, **env_kwargs)
    out = []
    for seed in seeds:
        seed = seed + seed_offset
        try:
            env.reset(seed=seed)
            ex = ScriptedPnP(env, np.random.RandomState(seed), cfg)
            ok, steps, why = ex.run()
            out.append(dict(task=task, seed=seed, ok=ok, steps=steps, why=why.split(" (")[0], **ex.diag))
        except Exception as e:
            out.append(dict(task=task, seed=seed, ok=False, steps=0, why=f"error {type(e).__name__}: {e}"))
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--seed-offset", type=int, default=1000, help="keep eval seeds apart from collection seeds")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--out", default="/tmp/xle_eval.jsonl")
    ap.add_argument("--cfg", default="{}", help='ExpertConfig overrides as JSON, e.g. {"tcp_depth": 0.08}')
    ap.add_argument("--env-kwargs", default="{}", help='gym.make overrides as JSON, e.g. {"sim_config": {"sim_freq": 240}}')
    args = ap.parse_args()
    per = max(1, args.seeds * len(args.tasks) // args.workers)
    cfg_over = json.loads(args.cfg)
    env_kwargs = json.loads(args.env_kwargs)
    jobs = [(t, list(range(i, min(i + per, args.seeds))), args.seed_offset, cfg_over, env_kwargs)
            for t in args.tasks for i in range(0, args.seeds, per)]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        rows = [r for rs in pool.map(run, jobs) for r in rs]
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    for t, rs in by.items():
        n_ok = sum(r["ok"] for r in rs)
        print(f"{t}: {n_ok}/{len(rs)} = {n_ok / len(rs):.0%}  reasons {dict(Counter(r['why'] for r in rs))}")
    print(f"ALL: {sum(r['ok'] for r in rows)}/{len(rows)} = {sum(r['ok'] for r in rows) / len(rows):.0%}  -> {args.out}")


if __name__ == "__main__":
    main()
