#!/usr/bin/env bash
# Clean environment for the XLeRobot kitchen pipeline: stock PyPI ManiSkill/SAPIEN
# (no PR174 / PhysX-HIP build), CPU-only torch. Simulation runs on sim_backend="cpu".
#
#   VENV=/path/to/venv bash setup_env.sh
set -euo pipefail
VENV=${VENV:-$HOME/project/xle_kitchen_env/venv}

uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python "$VENV/bin/python" 'mani-skill==3.0.1' 'gymnasium==1.3.0' mplib h5py pyyaml tyro av pyarrow
# openpi websocket client for closed-loop eval (no-deps: its numpy<2 pin would break scipy)
uv pip install --python "$VENV/bin/python" --no-deps -e ~/project/xle_pi05/openpi/packages/openpi-client
uv pip install --python "$VENV/bin/python" msgpack websockets dm-tree

# Assets: RoboCasa kitchens + objects (~3.7 GB download, 8.2 GB on disk); xlerobot robot description.
"$VENV/bin/python" -m mani_skill.utils.download_asset RoboCasa -y
"$VENV/bin/python" -m mani_skill.utils.download_asset xlerobot -y

"$VENV/bin/python" "$(dirname "$0")/check_assets.py"

# Second venv, only for validating datasets with the lerobot that openpi pins (v2.1 format,
# gymnasium 0.29 -> cannot share the ManiSkill venv). Versions follow openpi's uv.lock.
LEVENV=${LEVENV:-$(dirname "$VENV")/lerobot_v21}
uv venv --python 3.12 "$LEVENV"
uv pip install --python "$LEVENV/bin/python" "lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
uv pip install --python "$LEVENV/bin/python" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
    'torch==2.7.1' 'torchvision==0.22.1' 'numpy==1.26.4' 'huggingface-hub==0.32.3' 'datasets==3.6.0' 'av==17.0.0' 'pyarrow==20.0.0'
