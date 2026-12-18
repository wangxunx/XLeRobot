#!/usr/bin/env bash
# Robot-side client env for deploy_real.py / park.py / probe_robot.py on a PC without a LeRobot env:
# LeRobot (Feetech motor bus) + OpenCV + msgpack + websockets in $W/client_venv (CPU torch, nothing else touched).
#   W=~/xunwang2/xle_openpi bash setup_client_env.sh
set -euxo pipefail
W=${W:-$HOME/project/xle_openpi}
export PATH=$HOME/.local/bin:$PATH
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 $W/client_venv
uv pip install --python $W/client_venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python $W/client_venv/bin/python "lerobot[feetech]" opencv-python msgpack websockets
$W/client_venv/bin/python -c "import cv2, msgpack, websockets, lerobot; from lerobot.motors.feetech import FeetechMotorsBus; print('client env ok', lerobot.__version__ if hasattr(lerobot, '__version__') else '')"
echo CLIENT_ENV_DONE
