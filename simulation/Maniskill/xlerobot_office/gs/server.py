"""GS background render server (ROCm venv with gsplat; the simulation venv is CPU-only torch).

Clients (gs/client.py, any number of processes) send camera batches over a unix socket and get the
office background (rgb, depth, alpha) back. One GPU, renders serialised by a lock (~2 ms / 640x480).

  HIP_VISIBLE_DEVICES=<idle gpu> ~/project/xle_office_env/gs_venv/bin/python xlerobot_office/gs/server.py

(run as a script: importing the xlerobot_office package would pull in ManiSkill, absent from the gs venv)
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from multiprocessing.connection import Listener
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_ADDRESS = f"/tmp/xle_office_gs_{os.getuid()}.sock"
AUTHKEY = b"xle-office-gs"
ASSETS = Path(os.environ.get("XLE_OFFICE_ASSETS", "~/project/xle_office_assets/hf")).expanduser()


def serve(conn, scene, lock):
    try:
        while True:
            msg = conn.recv()
            if msg.get("cmd") == "ping":
                conn.send({"ok": True, "n_gaussians": int(scene.means.shape[0])})
                continue
            with lock:
                rgb, depth, alpha = scene.render(msg["viewmats"], msg["Ks"], msg["width"], msg["height"])
            conn.send({"rgb": rgb, "depth": depth, "alpha": alpha})
    except (EOFError, ConnectionResetError, BrokenPipeError):
        pass
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--address", default=DEFAULT_ADDRESS)
    ap.add_argument("--full", default=str(ASSETS / "office_full.spz"))
    ap.add_argument("--clearance", default=str(ASSETS / "office_clearance.spz"))
    args = ap.parse_args()
    from scene import OfficeGS

    t0 = time.time()
    scene = OfficeGS(args.full, args.clearance)
    print(f"loaded {scene.means.shape[0]} gaussians ({getattr(scene, 'n_dropped', 0)} chair gaussians dropped) "
          f"in {time.time() - t0:.1f}s; HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')}", flush=True)
    if os.path.exists(args.address):
        os.unlink(args.address)
    lock = threading.Lock()
    with Listener(args.address, family="AF_UNIX", authkey=AUTHKEY) as listener:
        print("listening on", args.address, flush=True)
        while True:
            conn = listener.accept()
            threading.Thread(target=serve, args=(conn, scene, lock), daemon=True).start()


if __name__ == "__main__":
    main()
