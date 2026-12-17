"""Fit the office reconstruction (3DGS, SPZ) to the simulation world frame.

The reconstruction is not gravity aligned (floor / desk tilted 3-6 deg) and its metric scale is
uncertain. The sim world is defined by the work desk:

  origin  on the floor, below the middle of the desk front edge
  +z      up (normal of the desk top)
  +x      horizontal, perpendicular to the front edge, pointing into the desk
  +y      along the front edge (left when facing the desk)

so the desk top is the plane z = desk_height, x in [0, depth]. Output: a similarity transform
world = s * R @ p_gltf + t (p_gltf: SPZ / office_mesh.glb coordinates), the desk box and the
region where the robot stands (the "clearance" box of office_clearance.spz).

The desk top is the reference for gravity and height (the head camera looks at it, so it must line
up best): the reconstructed desk-top plane is put at z = --desk-height. The reconstruction is not
metrically consistent (real desk 1.40 x 0.70 x 0.75 m; reconstructed 1.31 x 0.53 x 0.66 with the
floor 4-5 cm uncertain, i.e. scales 1.07 / 1.31 / 1.14), so the scale comes from the most reliable
measure, the desk length (--desk-length), else from the height, or --scale. The physics desk uses the
real dimensions (--desk-length, --desk-depth); only its front part (the reachable strip) is seen
closely, and the front edge is aligned exactly.

  gs_venv/bin/python fit_office_frame.py --spz office_clearance.spz --out ../assets/office_frame.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gs"))
from spz import load_spz  # noqa: E402

GLTF_TO_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # (x, y, z)_gltf -> (x, -z, y)
# Rough room frame (z-up, from the P0 analysis): the densely captured room is rotated ~34.5 deg about z,
# the clearance box (robot zone) is centred at (0.45, 0.12). Only used to select regions.
ROOM_YAW = np.deg2rad(34.5)
ROOM_C = np.array([0.45, 0.12, 0.0])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_between(a, b):
    """Rotation taking unit vector a to unit vector b."""
    v, c = np.cross(a, b), float(a @ b)
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V / (1 + c)


def ransac_plane(X, rng, thr=0.006, iters=3000, min_nz=0.95):
    best = None
    for _ in range(iters):
        p = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        L = np.linalg.norm(n)
        if L < 1e-9 or abs(n[2]) / L < min_nz:
            continue
        n /= L
        inl = np.abs((X - p[0]) @ n) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    c = X[best].mean(0)
    n = np.linalg.svd(X[best] - c)[2][2]
    return n * np.sign(n[2]), c, best


def ransac_line(P, rng, thr=0.006, iters=2000):
    """2D line through points P (N,2): returns (point, unit direction, inliers)."""
    best = None
    for _ in range(iters):
        a, b = P[rng.choice(len(P), 2, replace=False)]
        d = b - a
        L = np.linalg.norm(d)
        if L < 0.2:
            continue
        d /= L
        r = np.abs((P - a) @ np.array([-d[1], d[0]]))
        inl = r < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    c = P[best].mean(0)
    d = np.linalg.svd(P[best] - c)[2][0]
    return c, d, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spz", required=True, help="office_clearance.spz (chair removed: clean desk front edge)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--desk-height", type=float, default=0.75, help="real desk top above the floor (m)")
    ap.add_argument("--desk-length", type=float, default=1.40, help="real desk length (m); sets the scale")
    ap.add_argument("--desk-depth", type=float, default=0.70, help="real desk depth (m)")
    ap.add_argument("--scale", type=float, default=None, help="metric scale of the reconstruction (overrides --desk-length)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    g = load_spz(args.spz)
    keep = (g["opacities"] > 0.5) & (g["scales"].max(1) < 0.03)
    P = g["means"][keep] @ GLTF_TO_ZUP.T  # z-up reconstruction frame
    Rroom = rot_z(ROOM_YAW)
    A = (P - ROOM_C) @ Rroom  # rough room frame: desk along +x, behind the robot zone at +y

    # 1) desk top plane -> gravity
    desk = (A[:, 0] > -0.6) & (A[:, 0] < 0.4) & (A[:, 1] > 0.62) & (A[:, 1] < 1.0) & (A[:, 2] > 0.8) & (A[:, 2] < 1.1)
    n_desk, c_desk, _ = ransac_plane(P[desk], rng)
    R_up = rot_between(n_desk, np.array([0, 0, 1.0]))
    Pu = P @ R_up.T  # gravity-aligned (desk top horizontal)
    z_desk = float((c_desk @ R_up.T)[2])

    # 2) floor: several patches in the robot zone and in front of it, outside furniture
    Au = (Pu - ROOM_C) @ Rroom
    floors = {}
    for name, (x0, x1, y0, y1) in {"front": (-0.45, 0.6, -1.3, -0.6), "zone_left": (-0.45, -0.1, -0.5, 0.0),
                                    "zone_right": (0.1, 0.45, -0.5, 0.0), "under_desk": (-0.5, 0.3, 0.65, 0.95)}.items():
        sel = (Au[:, 0] > x0) & (Au[:, 0] < x1) & (Au[:, 1] > y0) & (Au[:, 1] < y1) & (Au[:, 2] > z_desk - 0.95) & (Au[:, 2] < z_desk - 0.45)
        if sel.sum() < 500:
            continue
        n_f, c_f, inl = ransac_plane(Pu[sel], rng, thr=0.008)
        floors[name] = dict(z=float(c_f[2]), tilt_deg=float(np.degrees(np.arccos(n_f[2]))), n=int(sel.sum()), inliers=int(inl.sum()))
    z_floor = float(np.median([f["z"] for f in floors.values()]))
    height_recon = z_desk - z_floor

    # 3) desk front edge (gravity-aligned): front-most desk-top points per bin along the desk
    near = np.abs(Pu[:, 2] - z_desk) < 0.012
    D = Au[near & (Au[:, 0] > -0.75) & (Au[:, 0] < 0.6) & (Au[:, 1] > 0.3) & (Au[:, 1] < 1.2)]
    edge = []
    for x0 in np.arange(-0.75, 0.6, 0.01):
        s = D[(D[:, 0] >= x0) & (D[:, 0] < x0 + 0.01)]
        if len(s) > 100:
            edge.append([x0 + 0.005, np.percentile(s[:, 1], 2)])
    edge = np.array(edge)
    c_e, d_e, inl_e = ransac_line(edge, rng, thr=0.008)
    if d_e[0] < 0:
        d_e = -d_e
    # desk extent along / across the edge
    u = (D[:, :2] - c_e) @ d_e  # along the edge (room +x direction)
    v = (D[:, :2] - c_e) @ np.array([-d_e[1], d_e[0]])  # into the desk (room +y)
    on = (v > -0.01) & (v < 0.8)
    u_lo, u_hi = np.percentile(u[on], [0.5, 99.5])
    depth = float(np.percentile(v[on & (u > u_lo + 0.1) & (u < u_hi - 0.1)], 99.5))
    length_recon = float(u_hi - u_lo)
    scale = args.scale or (args.desk_length / length_recon if args.desk_length else args.desk_height / height_recon)

    # 4) world frame: x into the desk, y along the edge (left when facing the desk), origin on the floor
    into = Rroom[:2, :2] @ np.array([-d_e[1], d_e[0]])  # room -> reconstruction (gravity-aligned) xy
    along = Rroom[:2, :2] @ d_e
    mid_room = c_e + d_e * 0.5 * (u_lo + u_hi)
    mid = Rroom[:2, :2] @ mid_room + ROOM_C[:2]
    yaw = np.arctan2(into[1], into[0])
    R_yaw = rot_z(-yaw)  # 'into' -> +x; then +y = left of +x = 'along' reversed? keep right-handed frame
    R = R_yaw @ R_up @ GLTF_TO_ZUP
    t = -scale * (R_yaw @ np.array([mid[0], mid[1], z_desk])) + np.array([0, 0, args.desk_height])
    y_dir = (R_yaw @ np.r_[along, 0])[1]
    half = 0.5 * (args.desk_length or length_recon * scale)

    # 5) robot zone: the gaussians office_clearance.spz made transparent (chair + floor in front of the desk)
    Z = g["means"][g["opacities"] == 0]
    Zw = scale * Z @ R.T + t
    zc = 0.5 * (np.percentile(Zw[:, :2], 1, 0) + np.percentile(Zw[:, :2], 99, 0))
    zone = dict(x=[round(float(v), 3) for v in np.percentile(Zw[:, 0], [1, 99])],
                y=[round(float(v), 3) for v in np.percentile(Zw[:, 1], [1, 99])],
                z_max=round(float(np.percentile(Zw[:, 2], 99)), 3), n=int(len(Z)))

    out = dict(
        note="world = scale * R @ p_gltf + t  (p_gltf: office_*.spz / office_mesh.glb coordinates)",
        scale=float(scale), R=R.round(8).tolist(), t=t.round(6).tolist(),
        desk=dict(height=args.desk_height, depth=args.desk_depth or round(depth * scale, 4), y_min=round(-half, 4), y_max=round(half, 4)),
        robot_zone=zone,
        diagnostics=dict(
            desk_tilt_deg=round(float(np.degrees(np.arccos(n_desk[2]))), 3), desk_height_recon=round(height_recon, 4),
            floor_patches=floors, edge_inliers=f"{int(inl_e.sum())}/{len(edge)}",
            edge_yaw_vs_room_deg=round(float(np.degrees(np.arctan2(d_e[1], d_e[0]))), 3),
            along_axis_world_y_sign=float(np.sign(y_dir)), desk_length_recon=round(float(u_hi - u_lo), 4),
            desk_depth_recon=round(depth, 4), floor_z_world=round(float(args.desk_height - scale * height_recon), 4),
            scale_from=dict(length=round(args.desk_length / length_recon, 4) if args.desk_length else None,
                            height=round(args.desk_height / height_recon, 4),
                            depth=round(args.desk_depth / depth, 4) if args.desk_depth else None)),
    )
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
