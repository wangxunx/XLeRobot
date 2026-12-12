#!/usr/bin/env bash
# pi0.5 fine-tuning on XLeRobot kitchen data with DDP on reserved R9700s.
#   GPUS=<HIP indices, e.g. 0,4,5,6> EXP=<run name> [STEPS=30000] [BATCH=16] ./run_train.sh
# Launch with systemd-run (see README); restart the same command to resume.
set -u
: "${GPUS:?set GPUS to HIP indices of the reserved cards (tools/gpu_pick.py maps rocm-smi -> HIP)}"
: "${EXP:?set EXP}"
STEPS=${STEPS:-30000}; BATCH=${BATCH:-16}; NW=${NW:-8}
W=/home/xunwang2/project/xle_pi05
cd $W/openpi
export HF_LEROBOT_HOME=/home/xunwang2/project/xle_kitchen_data/lerobot OPENPI_DATA_HOME=$W/cache TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo   # RCCL vs docker veth interfaces on this host
N=$(echo $GPUS | tr ',' '\n' | grep -c .)
CK=$W/checkpoints/train/pi05_xlerobot_kitchen/$EXP
RESUME=""; [ -d "$CK" ] && ls $CK | grep -qE '^[0-9]+$' && RESUME="--resume"
echo "=== $(date) GPUs(HIP)=$GPUS nproc=$N batch=$BATCH steps=$STEPS exp=$EXP $RESUME"
HIP_VISIBLE_DEVICES=$GPUS $W/venv/bin/torchrun --standalone --nnodes=1 --nproc_per_node=$N --no-python \
  $W/numa_wrap.sh $W/venv/bin/python scripts/train_pytorch.py \
  pi05_xlerobot_kitchen --exp_name $EXP $RESUME --no-wandb-enabled --batch-size $BATCH --num-train-steps $STEPS \
  --log-interval 50 --save-interval ${SAVE:-2000} --keep-period ${KEEP:-10000} --num-workers $NW \
  --checkpoint-base-dir $W/checkpoints/train
echo "=== $(date) exit $?"
