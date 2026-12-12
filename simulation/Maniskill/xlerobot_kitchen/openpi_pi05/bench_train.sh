#!/usr/bin/env bash
# pi0.5 PyTorch training benchmark on Radeon AI PRO R9700: step time + memory for several GPU counts.
set -u
cd /home/xunwang2/project/xle_pi05/openpi
export HF_LEROBOT_HOME=/home/xunwang2/project/xle_kitchen_data/lerobot
export OPENPI_DATA_HOME=/home/xunwang2/project/xle_pi05/cache
export TOKENIZERS_PARALLELISM=false
# RCCL: many docker veth interfaces -> "tried to create too many nodes of type 5" with 8 GPUs
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
PY=/home/xunwang2/project/xle_pi05/venv/bin/python
TR=/home/xunwang2/project/xle_pi05/venv/bin/torchrun
run() {  # name gpus(HIP list) batch
  local name=$1 gpus=$2 bs=$3 n; n=$(echo $gpus | tr ',' '\n' | wc -l)
  echo "=== $name: HIP_VISIBLE_DEVICES=$gpus nproc=$n batch=$bs $(date)"
  HIP_VISIBLE_DEVICES=$gpus timeout 3600 $TR --standalone --nnodes=1 --nproc_per_node=$n scripts/train_pytorch.py \
    pi05_xlerobot_kitchen --exp_name bench_$name --overwrite --no-wandb-enabled --batch-size $bs \
    --num-train-steps 61 --log-interval 10 --save-interval 100000 --num-workers 12 \
    --checkpoint-base-dir /home/xunwang2/project/xle_pi05/bench_ckpt 2>&1 \
    | grep -aoE --line-buffered "step=[0-9]+ loss=.*compute=[0-9.]+s/step|Trainable.*|after_backward.*peak_allocated: [0-9.]+GB|OutOfMemory.*|Error.*" | head -40
  rm -rf /home/xunwang2/project/xle_pi05/bench_ckpt
}
run E_3gpu_b12_nofu 0,1,7 12
echo "=== done $(date)"
