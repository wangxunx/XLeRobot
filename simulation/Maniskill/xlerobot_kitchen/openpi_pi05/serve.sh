#!/usr/bin/env bash
# openpi policy server for a pi05_xlerobot_kitchen* checkpoint on one GPU (NUMA-bound).
#   CKPT=<checkpoint dir with model.safetensors + assets/> GPU=<HIP index> PORT=8000 [CONFIG=pi05_xlerobot_kitchen_v6] ./serve.sh
W=/home/xunwang2/project/xle_pi05
cd $W/openpi
declare -A NODE=([0]=1 [1]=0 [2]=3 [3]=2 [4]=5 [5]=4 [6]=7 [7]=6)
export HIP_VISIBLE_DEVICES=${GPU:?} OPENPI_DATA_HOME=$W/cache
exec numactl --cpunodebind=${NODE[$GPU]} --preferred=${NODE[$GPU]} $W/venv/bin/python scripts/serve_policy.py \
  --port ${PORT:-8000} policy:checkpoint --policy.config ${CONFIG:-pi05_xlerobot_kitchen_v6} --policy.dir ${CKPT:?}
