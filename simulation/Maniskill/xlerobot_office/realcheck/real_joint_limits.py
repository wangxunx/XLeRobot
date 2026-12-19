"""Sim joint limits from the real robots' LeRobot calibration ranges (what their servos can actually reach).

LeRobot writes each motor's calibrated range_min / range_max to the servo's position-limit registers, so a
target outside it is clipped on the real robot. In use_degrees units a joint reads
(ticks - (range_min + range_max) / 2) * 360 / 4095; the office joint maps give sim = sign * real + offset (deg).
The sim limit of a joint is the intersection over the given robots of that range in sim degrees, shrunk by
--margin, and never wider than the URDF limit. Grippers and the head are left to the URDF / joint maps.

  python real_joint_limits.py --robot data/robot1/calibration.json ../joint_map_office_robot1.yaml \\
      [--robot <robot2 calibration> ../joint_map_office_robot2.yaml] --out ../real_joint_limits.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

URDF_DEG = {  # stock SO-101 limits in the generated xlerobot_front URDF (deg)
    "Rotation": (-110.0, 110.0), "Pitch": (-100.0, 100.0), "Elbow": (-96.83, 96.83),
    "Wrist_Pitch": (-95.0, 95.0), "Wrist_Roll": (-157.21, 162.79),
}


def real_range_deg(cal: dict) -> tuple[float, float]:
    mid = (cal["range_min"] + cal["range_max"]) / 2
    return tuple((x - mid) * 360 / 4095 for x in (cal["range_min"], cal["range_max"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", nargs=2, action="append", required=True, metavar=("CALIBRATION_JSON", "JOINT_MAP_YAML"))
    ap.add_argument("--margin", type=float, default=5.0, help="deg kept clear of each real limit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    limits, source = {}, []
    for cal_path, map_path in a.robot:
        cal = json.loads(Path(cal_path).read_text())
        jm = yaml.safe_load(Path(map_path).read_text())
        source.append(f"{cal_path} + {map_path}")
        for k in jm["keys"]:
            if k["kind"] != "joint" or k["sim"].startswith("head"):
                continue
            motor = k["key"].replace(".pos", "")
            lo, hi = real_range_deg(cal[motor])
            s_lo, s_hi = sorted(k["sign"] * np.array([lo, hi]) + k["offset_deg"])
            base = k["sim"].removesuffix("_2")
            u_lo, u_hi = URDF_DEG[base]
            lo_, hi_ = limits.get(k["sim"], (u_lo, u_hi))
            limits[k["sim"]] = (max(lo_, s_lo + a.margin), min(hi_, s_hi - a.margin))
    out = {"source": source, "margin_deg": a.margin,
           "joints_deg": {j: [round(float(lo), 2), round(float(hi), 2)] for j, (lo, hi) in sorted(limits.items())}}
    Path(a.out).write_text(yaml.safe_dump(out, sort_keys=False))
    for j, (lo, hi) in sorted(limits.items()):
        u = URDF_DEG[j.removesuffix("_2")]
        print(f"{j:14s} sim {lo:8.1f} .. {hi:7.1f} deg   (URDF {u[0]:7.1f} .. {u[1]:6.1f})")


if __name__ == "__main__":
    main()
