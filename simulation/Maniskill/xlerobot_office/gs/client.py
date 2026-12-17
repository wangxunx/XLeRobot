"""Client of the GS background render server (gs/server.py), used from the simulation venv.

``GSClient()`` connects to a running server; ``start_server()`` launches one on an idle GPU (HIP index
chosen by microduck-quest-demo/tools/gpu_pick.py; HIP order != rocm-smi order on this machine).
"""

from __future__ import annotations

import os
import subprocess
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

DEFAULT_ADDRESS = f"/tmp/xle_office_gs_{os.getuid()}.sock"
AUTHKEY = b"xle-office-gs"
GS_PYTHON = Path(os.environ.get("XLE_OFFICE_GS_PYTHON", "~/project/xle_office_env/gs_venv/bin/python")).expanduser()
GPU_PICK = Path("~/project/microduck-quest-demo/tools/gpu_pick.py").expanduser()
GPU_PICK_PYTHON = Path("~/project/microduck-rl-genesis/.venv/bin/python").expanduser()


class GSClient:
    def __init__(self, address: str = DEFAULT_ADDRESS, timeout: float = 0.0):
        t0 = time.time()
        while True:
            try:
                self.conn = Client(address, family="AF_UNIX", authkey=AUTHKEY)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.time() - t0 > timeout:
                    raise RuntimeError(f"no GS render server at {address} (start: gs_venv python xlerobot_office/gs/server.py)")
                time.sleep(1.0)
        self.conn.send({"cmd": "ping"})
        self.info = self.conn.recv()

    def render(self, viewmats: np.ndarray, Ks: np.ndarray, width: int, height: int):
        """viewmats (N,4,4) world->camera, OpenCV axes; Ks (N,3,3). -> rgb (N,H,W,3) u8, depth (N,H,W), alpha."""
        self.conn.send({"cmd": "render", "viewmats": np.asarray(viewmats, np.float32), "Ks": np.asarray(Ks, np.float32),
                        "width": int(width), "height": int(height)})
        r = self.conn.recv()
        return r["rgb"], r["depth"], r["alpha"]


def pick_gpu() -> str:
    out = subprocess.run([str(GPU_PICK_PYTHON), str(GPU_PICK), "--first"], capture_output=True, text=True)
    gpu = out.stdout.strip()
    if not gpu:
        raise RuntimeError(f"no idle GPU: {out.stderr.strip()}")
    return gpu


def start_server(address: str = DEFAULT_ADDRESS, gpu: str | None = None, log: str | None = None, wait: float = 120.0):
    """Launch the server (detached, own session) and wait until it answers. Returns the Popen."""
    env = dict(os.environ, HIP_VISIBLE_DEVICES=gpu or pick_gpu())
    logf = open(log or f"/tmp/xle_office_gs_{os.getuid()}.log", "a")
    p = subprocess.Popen([str(GS_PYTHON), str(Path(__file__).with_name("server.py")), "--address", address], env=env,
                         stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    GSClient(address, timeout=wait)
    return p
