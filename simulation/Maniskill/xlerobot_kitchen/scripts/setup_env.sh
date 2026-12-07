#!/usr/bin/env bash
# Clean environment for the XLeRobot kitchen pipeline: stock PyPI ManiSkill/SAPIEN
# (no PR174 / PhysX-HIP build), CPU-only torch. Simulation runs on sim_backend="cpu".
#
#   VENV=/path/to/venv bash setup_env.sh
set -euo pipefail
VENV=${VENV:-$HOME/project/xle_kitchen_env/venv}

uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python "$VENV/bin/python" 'mani-skill==3.0.1' 'gymnasium==1.3.0' mplib h5py pyyaml tyro

# Assets: RoboCasa kitchens + objects (~3.7 GB download, 8.2 GB on disk); xlerobot robot description.
"$VENV/bin/python" -m mani_skill.utils.download_asset RoboCasa -y
"$VENV/bin/python" -m mani_skill.utils.download_asset xlerobot -y

"$VENV/bin/python" "$(dirname "$0")/check_assets.py"
