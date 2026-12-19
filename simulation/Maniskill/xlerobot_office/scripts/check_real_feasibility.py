"""Check a converted LeRobot dataset against what the real robots can execute.

For every arm / head motor: the range of the actions (and states) against the robot's calibrated range
(LeRobot writes range_min / range_max to the servo position limits; use_degrees reading
(ticks - mid) * 360 / 4095), and the peak / 99th-percentile joint speed. The dataset is in the joint
frame of the robot its joint map was made for (robot 1); for another robot pass its own calibration and
the two joint maps, the actions are converted through the sim angles first.

  python check_real_feasibility.py <dataset> --calib ../realcheck/data/robot1/calibration.json
  python check_real_feasibility.py <dataset> --calib <robot2 calibration.json> \\
      --map-from ../joint_map_office_robot1.yaml --map-to ../joint_map_office_robot2.yaml
Exit status 1 if any frame is outside a range.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def real_range(cal: dict, motor: str):
    if motor.endswith("gripper"):
        return 0.0, 100.0
    v = cal[motor]
    mid = (v["range_min"] + v["range_max"]) / 2
    return tuple((x - mid) * 360 / 4095 for x in (v["range_min"], v["range_max"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--map-from", default=None, help="joint map the dataset was converted with")
    ap.add_argument("--map-to", default=None, help="joint map of the robot of --calib")
    a = ap.parse_args()
    root = Path(a.dataset)
    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["action"]["names"]
    fps = info["fps"]
    cal = json.loads(Path(a.calib).read_text())
    conv = None
    if a.map_from and a.map_to:  # real(robot A) -> sim -> real(robot B), per joint
        fa = {k["key"]: k for k in yaml.safe_load(Path(a.map_from).read_text())["keys"] if k["kind"] == "joint"}
        fb = {k["key"]: k for k in yaml.safe_load(Path(a.map_to).read_text())["keys"] if k["kind"] == "joint"}
        conv = {n: (fa[n], fb[n]) for n in names if n in fa and n in fb}
    bad = 0
    for kind in ("action", "observation.state"):
        eps = [np.stack(pd.read_parquet(f)[kind].values) for f in sorted(root.glob("data/chunk-*/*.parquet"))]
        if conv:
            for e in eps:
                for i, n in enumerate(names):
                    if n in conv:
                        ka, kb = conv[n]
                        sim = ka["sign"] * e[:, i] + ka["offset_deg"]
                        e[:, i] = kb["sign"] * (sim - kb["offset_deg"])
        X = np.concatenate(eps)
        V = np.concatenate([np.abs(np.diff(e, axis=0)) * fps for e in eps])
        print(f"== {kind}: {len(eps)} episodes, {len(X)} frames")
        print(f"{'motor':26s} {'real range':>17s} {'data range':>17s} {'outside':>8s} {'eps':>5s} {'max deg/s':>9s} {'p99':>6s}")
        for i, n in enumerate(names):
            motor = n.removesuffix(".pos")
            if motor not in cal:
                continue
            lo, hi = real_range(cal, motor)
            out = (X[:, i] < lo - 1e-6) | (X[:, i] > hi + 1e-6)
            n_eps = sum(bool(((e[:, i] < lo - 1e-6) | (e[:, i] > hi + 1e-6)).any()) for e in eps)
            bad += int(out.any())
            flag = "  <-- OUT OF RANGE" if out.any() else ""
            print(f"{motor:26s} {lo:7.1f}..{hi:7.1f}  {X[:, i].min():7.1f}..{X[:, i].max():7.1f} {100 * out.mean():7.1f}% {n_eps:5d} "
                  f"{V[:, i].max():9.0f} {np.percentile(V[:, i], 99):6.0f}{flag}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
