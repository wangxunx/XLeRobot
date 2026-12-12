#!/usr/bin/env bash
cd /home/xunwang2/project/xle_pi05/openpi
export HF_LEROBOT_HOME=/home/xunwang2/project/xle_kitchen_data/lerobot OPENPI_DATA_HOME=/home/xunwang2/project/xle_pi05/cache TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
TR=/home/xunwang2/project/xle_pi05/venv/bin/torchrun
G=${G:-0,4,5,6}  # idle GPUs (HIP indices) at launch time; the machine is shared
for cfg in "1 0 0" "4 1 0" "4 0 0" "4 0 8"; do
  set -- $cfg; n=$1; fu=$2; th=$3
  g=$(echo $G | cut -d, -f1-$n)
  echo "=== nproc=$n find_unused=$fu omp_threads=${th:-default} $(date +%T)"
  if [ "$th" = "0" ]; then unset OMP_NUM_THREADS; else export OMP_NUM_THREADS=$th; fi
  HIP_VISIBLE_DEVICES=$g timeout 1500 $TR --standalone --nproc_per_node=$n ../bench_ddp.py $fu 15 2>&1 | grep -aE "RESULT|Error" | head -3
done
