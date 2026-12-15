#!/usr/bin/env bash
# Wait for a training checkpoint, serve it on one GPU, run the closed-loop kitchen eval, stop.
#   STEP=10000 EXP=kitchen_v2_4gpu_b16 GPU=4 EPISODES=20 ./eval_ckpt.sh
set -u
W=/home/xunwang2/project/xle_pi05
CK=$W/checkpoints/train/pi05_xlerobot_kitchen/${EXP:?}/${STEP:?}
until [ -f $CK/model.safetensors ] && [ -d $CK/assets ]; do sleep 120; done
sleep 60  # let the save finish
GPU=${GPU:-4}; PORT=${PORT:-8010}
echo "=== $(date) evaluating $CK on HIP $GPU"
CKPT=$CK GPU=$GPU PORT=$PORT $W/serve.sh > $W/serve_$STEP.log 2>&1 &
SERVER=$!
until grep -q "server listening" $W/serve_$STEP.log; do sleep 5; done
/home/xunwang2/project/xle_kitchen_env/venv/bin/python -u \
  /home/xunwang2/project/XLeRobot/simulation/Maniskill/xlerobot_kitchen/eval_policy.py \
  --episodes ${EPISODES:-20} --port $PORT --out $W/eval_${EXP}_$STEP.jsonl \
  --video-dir $W/eval_videos_$STEP --videos 2 2>&1 | grep -E --line-buffered "^\[eval\]"
kill $SERVER
echo "=== $(date) done"
