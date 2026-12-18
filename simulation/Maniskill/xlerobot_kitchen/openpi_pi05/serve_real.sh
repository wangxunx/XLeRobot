#!/usr/bin/env bash
# openpi policy server on the robot PC (venv from setup_env.sh, W=~/project/xle_openpi).
#   CKPT=<dir with model.safetensors + assets/> [CONFIG=pi05_xlerobot_kitchen_v6] [PORT=8000] ./serve_real.sh
# Default checkpoint: the Hugging Face download of wangxun1010/pi05_xlerobot_kitchen_v6.
set -eu
W=${W:-$HOME/project/xle_openpi}
CKPT=${CKPT:-$(ls -d $HOME/.cache/huggingface/hub/models--wangxun1010--pi05_xlerobot_kitchen_v6/snapshots/*/ | head -1)}
cd $W/openpi
export OPENPI_DATA_HOME=$W/cache TOKENIZERS_PARALLELISM=false
echo "serving $CKPT (${CONFIG:-pi05_xlerobot_kitchen_v6}) on port ${PORT:-8000}"
exec $W/venv/bin/python scripts/serve_policy.py --port ${PORT:-8000} policy:checkpoint \
  --policy.config ${CONFIG:-pi05_xlerobot_kitchen_v6} --policy.dir $CKPT
