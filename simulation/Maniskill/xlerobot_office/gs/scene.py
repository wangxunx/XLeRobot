"""The office 3DGS reconstruction in the simulation world frame, rendered with gsplat (runs in the ROCm
venv, see server.py).

Background = office_full.spz, transformed with assets/office_frame.json (world = s R p + t), minus the
office chair: office_clearance.spz is office_full with the chair *and the floor* below it made
transparent; only the gaussians it removed above the floor are dropped here, so the carpet stays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

try:
    from .spz import load_spz
except ImportError:  # run as a script by server.py (no package: the gs venv has no ManiSkill)
    from spz import load_spz

HERE = Path(__file__).resolve().parents[1]
FLOOR_KEEP = 0.04  # m above the reconstructed floor: removed-in-clearance gaussians below this are kept


def quat_mul(a, b):  # wxyz, broadcast
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def mat2quat(R):
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


class OfficeGS:
    def __init__(self, full_spz: str, clearance_spz: str | None, frame_json: str | None = None, device="cuda"):
        frame = json.loads(Path(frame_json or HERE / "assets/office_frame.json").read_text())
        R, t, s = np.array(frame["R"]), np.array(frame["t"]), float(frame["scale"])
        g = load_spz(full_spz)
        opac = g["opacities"].copy()
        means_w = s * g["means"] @ R.T + t
        if clearance_spz:
            removed = load_spz(clearance_spz)["opacities"] == 0
            floor_z = frame["diagnostics"].get("floor_z_world", 0.0)
            drop = removed & (means_w[:, 2] > floor_z + FLOOR_KEEP)
            opac[drop] = 0.0
            self.n_dropped = int(drop.sum())
        keep = opac > 0.0
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a[keep])).float().to(device)  # noqa: E731
        self.device = device
        self.means = T(means_w)
        self.scales = T(g["scales"] * s)
        q = torch.nn.functional.normalize(T(g["quats"]), dim=-1)
        self.quats = quat_mul(torch.tensor(mat2quat(R), dtype=torch.float32, device=device).expand_as(q), q)
        self.opacities = T(opac)
        self.sh = T(g["sh"])  # degree 0 in this reconstruction: rotation-invariant
        self.sh_degree = int(g["sh_degree"])
        assert self.sh_degree == 0, "rotate the SH coefficients for degree > 0"

    @torch.no_grad()
    def render(self, viewmats: np.ndarray, Ks: np.ndarray, width: int, height: int, near=0.01, far=30.0):
        """viewmats (N,4,4) world->camera (OpenCV: x right, y down, z forward); Ks (N,3,3).
        Returns rgb uint8 (N,H,W,3), depth float32 (N,H,W) (expected z, m), alpha float32 (N,H,W)."""
        from gsplat import rasterization

        vm = torch.as_tensor(viewmats, dtype=torch.float32, device=self.device)
        K = torch.as_tensor(Ks, dtype=torch.float32, device=self.device)
        img, alpha, _ = rasterization(self.means, self.quats, self.scales, self.opacities, self.sh, vm, K, width, height,
                                      sh_degree=self.sh_degree, render_mode="RGB+ED", near_plane=near, far_plane=far,
                                      rasterize_mode="classic", packed=False)
        rgb = (img[..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        return rgb, img[..., 3].float().cpu().numpy(), alpha[..., 0].float().cpu().numpy()
