#!/usr/bin/env bash
cd /home/xunwang2/project/xle_pi05/openpi
export HF_LEROBOT_HOME=/home/xunwang2/project/xle_kitchen_data/lerobot OPENPI_DATA_HOME=/home/xunwang2/project/xle_pi05/cache TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo OPENPI_PHASE_TIMING=1
HIP_VISIBLE_DEVICES=${G:-0,1,2,3} timeout 900 /home/xunwang2/project/xle_pi05/venv/bin/torchrun --standalone --nproc_per_node=$(echo ${G:-0,1,2,3} | tr ',' '\n' | wc -l) \
  --no-python /home/xunwang2/project/xle_pi05/numa_wrap.sh /home/xunwang2/project/xle_pi05/venv/bin/python scripts/train_pytorch.py pi05_xlerobot_kitchen --exp_name phase --overwrite --no-wandb-enabled --batch-size ${B:-16} \
  --num-train-steps 31 --log-interval 10 --save-interval 100000 --num-workers ${NW:-8} \
  --checkpoint-base-dir /home/xunwang2/project/xle_pi05/bench_ckpt 2>&1 | grep -aoE --line-buffered "phase step=.*|step=[0-9]+ loss=.*compute=[0-9.]+s/step|Error.*"
rm -rf /home/xunwang2/project/xle_pi05/bench_ckpt
