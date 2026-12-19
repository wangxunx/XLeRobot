#!/usr/bin/env bash
# pi0.5 fine-tuning on XLeRobot sim data (kitchen v6, office marker v4) on a datacenter node (NVIDIA CUDA or AMD Instinct ROCm).
#   W=<work dir holding openpi/ venv/ checkpoints/> GPUS=0,1,2,3,4,5,6,7 EXP=<run name> ./run_train_dc.sh
# Optional: CONFIG (pi05_xlerobot_kitchen_v6 | pi05_xlerobot_office_marker_v4) STEPS (30000) BATCH (global, 32) NW (data workers/rank, 8)
#           SAVE (2000) KEEP (10000) FOREACH=1 (AdamW foreach: faster, needs ~64+ GB/GPU) WANDB=1
#           PY (python of the openpi env, default $W/venv/bin/python; uv users: $W/openpi/.venv/bin/python)
# Re-run the same command to resume from the latest checkpoint.
set -u
: "${W:?set W to the work dir (contains openpi/)}"
: "${GPUS:?set GPUS, e.g. 0,1,2,3}"
: "${EXP:?set EXP}"
CONFIG=${CONFIG:-pi05_xlerobot_kitchen_v6}
STEPS=${STEPS:-30000}; BATCH=${BATCH:-32}; NW=${NW:-8}
PY=${PY:-$W/venv/bin/python}
cd $W/openpi
export HF_LEROBOT_HOME=${HF_LEROBOT_HOME:-$W/lerobot} OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$W/cache}
export XLE_PI05_BASE_PYTORCH=${XLE_PI05_BASE_PYTORCH:-$W/checkpoints/pi05_base_pytorch_bf16}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
# set exactly one visibility variable: the HIP runtime honours both, and setting both filters twice
if command -v nvidia-smi >/dev/null; then export CUDA_VISIBLE_DEVICES=$GPUS; unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
else export HIP_VISIBLE_DEVICES=$GPUS; unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES; fi
NS=$(ls assets/$CONFIG/*/*/norm_stats.json 2>/dev/null | head -1)  # assets/<config>/<hf user>/<dataset>/
[ -n "$NS" ] || { echo "missing assets/$CONFIG/<repo_id>/norm_stats.json (copy openpi_pi05/norm_stats/$CONFIG or run compute_norm_stats.py)"; exit 1; }
[ -f "$XLE_PI05_BASE_PYTORCH/model.safetensors" ] || { echo "missing $XLE_PI05_BASE_PYTORCH/model.safetensors"; exit 1; }
N=$(echo $GPUS | tr ',' '\n' | grep -c .)
CK=$W/checkpoints/train/$CONFIG/$EXP
RESUME=""; [ -d "$CK" ] && ls $CK | grep -qE '^[0-9]+$' && RESUME="--resume"
EXTRA=""; [ "${FOREACH:-0}" = 1 ] && EXTRA="$EXTRA --pytorch-optimizer-foreach True"
[ "${WANDB:-0}" = 1 ] && EXTRA="$EXTRA --wandb-enabled" || EXTRA="$EXTRA --no-wandb-enabled"
echo "=== $(date) GPUs=$GPUS nproc=$N batch=$BATCH steps=$STEPS config=$CONFIG exp=$EXP $RESUME$EXTRA"
$PY -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$N scripts/train_pytorch.py \
  $CONFIG --exp_name $EXP $RESUME --batch-size $BATCH --num-train-steps $STEPS \
  --log-interval 50 --save-interval ${SAVE:-2000} --keep-period ${KEEP:-10000} --num-workers $NW \
  --checkpoint-base-dir $W/checkpoints/train $EXTRA
echo "=== $(date) exit $?"
