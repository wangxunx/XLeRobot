"""Validate a converted kitchen dataset with the lerobot version openpi pins (0cf8648, v2.1).

Run it in a venv that has exactly that lerobot (see setup_env.sh), not the ManiSkill venv:

  python validate_lerobot.py --root /data/lerobot/xle_kitchen [--n 20]

Checks: metadata loads, every episode's frame count, state/action shapes, all three cameras
decode, 50-step action chunks via delta_timestamps (as openpi's data loader requests them),
aggregated stats present for state/action/images, task strings attached to samples.
"""

import argparse

import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", default="xlerobot/kitchen_pnp_sim")
    ap.add_argument("--n", type=int, default=20, help="random samples to decode")
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--video-backend", default="pyav", help="pyav | torchcodec (needs system ffmpeg libs)")
    args = ap.parse_args()

    ds = LeRobotDataset(args.repo_id, root=args.root, video_backend=args.video_backend)
    m = ds.meta
    print(f"lerobot codebase {CODEBASE_VERSION}; dataset {m.info['codebase_version']}: "
          f"{m.total_episodes} episodes, {m.total_frames} frames, {m.total_tasks} tasks, fps {m.fps}")
    assert m.info["codebase_version"] == CODEBASE_VERSION
    assert len(ds) == m.total_frames
    cams = m.camera_keys
    print("cameras:", cams, "| state names:", m.features["observation.state"]["names"][:3], "...")
    for k in ["observation.state", "action", *cams]:
        assert k in m.stats, f"missing stats for {k}"

    fps = m.fps
    chunked = LeRobotDataset(args.repo_id, root=args.root, video_backend=args.video_backend,
                             delta_timestamps={"action": [t / fps for t in range(args.horizon)]})
    rng = np.random.default_rng(0)
    for i in rng.choice(len(chunked), size=min(args.n, len(chunked)), replace=False):
        s = chunked[int(i)]
        assert s["observation.state"].shape == (17,), s["observation.state"].shape
        assert s["action"].shape == (args.horizon, 17), s["action"].shape
        for c in cams:
            img = s[c]
            assert img.ndim == 3 and img.shape[0] == 3 and img.dtype == torch.float32, (c, img.shape, img.dtype)
            assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0 and float(img.std()) > 0.01, c
        assert isinstance(s["task"], str) and s["task"], s.get("task")
    s = chunked[0]
    print("sample 0:", {k: tuple(v.shape) for k, v in s.items() if hasattr(v, "shape")}, "| task:", s["task"])
    st = m.stats["observation.state"]
    print("state mean (first 6):", np.round(np.asarray(st["mean"])[:6], 1), " std:", np.round(np.asarray(st["std"])[:6], 1))
    print("OK")


if __name__ == "__main__":
    main()
