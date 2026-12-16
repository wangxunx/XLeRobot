#!/usr/bin/env bash
# Wait for a training checkpoint, serve it on one GPU, run the closed-loop kitchen eval, stop.
#   STEP=10000 EXP=v6_run1 GPU=4 EPISODES=20 [CONFIG=pi05_xlerobot_kitchen_v6] ./eval_ckpt.sh
set -u
W=/home/xunwang2/project/xle_pi05
CONFIG=${CONFIG:-pi05_xlerobot_kitchen_v6}
CK=$W/checkpoints/train/$CONFIG/${EXP:?}/${STEP:?}
# the sim must match the data the checkpoint was trained on (v6: run_v6.sh profile)
if [ "$CONFIG" = pi05_xlerobot_kitchen_v6 ]; then
  export XLE_HW=${XLE_HW:-xle040} XLE_WORK_HEIGHT=${XLE_WORK_HEIGHT:-0.74} XLE_HEAD_TILT_JITTER_DEG=${XLE_HEAD_TILT_JITTER_DEG:-5}
fi
until [ -f $CK/model.safetensors ] && [ -d $CK/assets ]; do sleep 120; done
sleep 60  # let the save finish
GPU=${GPU:-4}; PORT=${PORT:-8010}
echo "=== $(date) evaluating $CK on HIP $GPU"
CONFIG=$CONFIG CKPT=$CK GPU=$GPU PORT=$PORT $W/serve.sh > $W/serve_$STEP.log 2>&1 &
SERVER=$!
until grep -q "server listening" $W/serve_$STEP.log; do sleep 5; done
/home/xunwang2/project/xle_kitchen_env/venv/bin/python -u \
  /home/xunwang2/project/XLeRobot/simulation/Maniskill/xlerobot_kitchen/eval_policy.py \
  --episodes ${EPISODES:-20} --port $PORT --out $W/eval_${EXP}_$STEP.jsonl \
  --video-dir $W/eval_videos_$STEP --videos 2 2>&1 | grep -E --line-buffered "^\[eval\]"
kill $SERVER
echo "=== $(date) done"
