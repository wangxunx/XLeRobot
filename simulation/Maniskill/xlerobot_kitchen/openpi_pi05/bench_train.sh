#!/usr/bin/env bash
# pi0.5 PyTorch training benchmark on Radeon AI PRO R9700: step time + memory for several GPU counts.
set -u
cd /home/xunwang2/project/xle_pi05/openpi
export HF_LEROBOT_HOME=/home/xunwang2/project/xle_kitchen_data/lerobot
export OPENPI_DATA_HOME=/home/xunwang2/project/xle_pi05/cache
export TOKENIZERS_PARALLELISM=false
PY=/home/xunwang2/project/xle_pi05/venv/bin/python
TR=/home/xunwang2/project/xle_pi05/venv/bin/torchrun
run() {  # name gpus(HIP list) batch
  local name=$1 gpus=$2 bs=$3 n; n=$(echo $gpus | tr ',' '\n' | wc -l)
  echo "=== $name: HIP_VISIBLE_DEVICES=$gpus nproc=$n batch=$bs $(date)"
  HIP_VISIBLE_DEVICES=$gpus timeout 3600 $TR --standalone --nnodes=1 --nproc_per_node=$n scripts/train_pytorch.py \
    pi05_xlerobot_kitchen --exp_name bench_$name --overwrite --no-wandb-enabled --batch-size $bs \
    --num-train-steps 41 --log-interval 10 --save-interval 100000 --num-workers 12 \
    --checkpoint-base-dir /home/xunwang2/project/xle_pi05/bench_ckpt 2>&1 \
    | grep -E --line-buffered "step=|memory|Memory|OutOfMemory|out of memory|Error|error:" | grep -v Warning | head -40
  rm -rf /home/xunwang2/project/xle_pi05/bench_ckpt
}
run A_1gpu_b4 0 4
run B_4gpu_b16 0,1,2,3 16
run C_8gpu_b32 0,1,2,3,4,5,6,7 32
run D_8gpu_b64 0,1,2,3,4,5,6,7 64
echo "=== done $(date)"
