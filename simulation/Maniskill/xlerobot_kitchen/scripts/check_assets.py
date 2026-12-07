"""M0: verify RoboCasa assets are usable for the XLeRobot kitchen pipeline (CPU backend).

Checks
  1. object instance counts for every category the pick-and-place tasks use
  2. RoboCasaKitchen-v1 (with the stock fetch robot) builds on the CPU sim backend and renders one frame

Usage
  python check_assets.py [--out /tmp/m0_kitchen.png] [--layouts 0 1 2]
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from mani_skill import ASSET_DIR

OBJECT_ROOT = Path(ASSET_DIR) / "scene_datasets/robocasa_dataset/assets/objects"
CATEGORIES = {
    "bread": ["bread", "croissant", "baguette"],
    "mug": ["mug", "coffee_cup", "cup", "milk"],
    "fruit": ["apple", "orange", "banana", "lemon", "lime", "peach", "pear", "kiwi"],
    "container": ["plate", "bowl", "tray"],
}


def count_instances() -> bool:
    ok = True
    for role, cats in CATEGORIES.items():
        row = []
        for c in cats:
            n = sum(
                len(list((OBJECT_ROOT / reg / c).glob("*/model.xml")))
                for reg in ("objaverse", "aigen_objs")
                if (OBJECT_ROOT / reg / c).exists()
            )
            ok &= n > 0
            row.append(f"{c}={n}")
        print(f"[objects] {role:9s} " + "  ".join(row))
    return ok


def render_kitchen(out: str, layouts: list[int]) -> None:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  (registers envs)
    from PIL import Image

    for layout in layouts:
        t0 = time.time()
        env = gym.make(
            "RoboCasaKitchen-v1",
            # robot_uids="none" is broken in mani_skill 3.0.1 (get_state_dict needs an agent);
            # fetch is the officially supported robot, so it is used for this scene-only check.
            robot_uids="fetch",
            obs_mode="none",
            sim_backend="cpu",
            render_mode="rgb_array",
            num_envs=1,
        )
        env.reset(seed=layout, options=dict(reconfigure=True))
        t_build = time.time() - t0
        frame = env.render()
        frame = frame[0].cpu().numpy() if hasattr(frame, "cpu") else np.asarray(frame)[0]
        path = out.replace(".png", f"_{layout}.png")
        Image.fromarray(frame.astype(np.uint8)).save(path)
        print(f"[kitchen] seed-build {layout}: {t_build:.1f}s, frame {frame.shape} -> {path}")
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/m0_kitchen.png")
    p.add_argument("--layouts", type=int, nargs="*", default=[0])
    args = p.parse_args()
    assert OBJECT_ROOT.exists(), f"missing {OBJECT_ROOT}; run: python -m mani_skill.utils.download_asset RoboCasa"
    if not count_instances():
        raise SystemExit("some object categories have no instances")
    render_kitchen(args.out, args.layouts)
    print("M0 OK")


if __name__ == "__main__":
    os.environ.setdefault("SAPIEN_NO_DISPLAY", "1")
    main()
