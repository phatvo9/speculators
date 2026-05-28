#!/bin/bash
# V2-1 Training: 4-layer P-EAGLE, 168k merged data, resume from v2 epoch 4
# Usage: ./run_train.sh <ROCR_NODE_ID>
set -e

DOCKER_IMAGE="rocm/vllm-dev:vllm-0.19.0-2a69949bd-py3.12-nightlies-gfx950-dcgpu-rocm7.13.0a20260403-20260409-030442"
GPU_ID=${1:?Usage: $0 <ROCR_NODE_ID>}
BASE=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2-1

docker rm -f peagle-train-v2-1 2>/dev/null || true
sleep 3

docker run -d \
  --name peagle-train-v2-1 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --shm-size=64g \
  -v /root/phat:/root/phat \
  -v /data3:/data3 \
  -e HF_HOME=/data3/phat/.cache \
  -e ROCR_VISIBLE_DEVICES=$GPU_ID \
  -e TORCH_COMPILE_DISABLE=1 \
  -w /root/phat/speculators \
  $DOCKER_IMAGE \
  bash -c '
pip install --no-deps -e /root/phat/speculators 2>&1 | tail -1
pip install pydantic pydantic-settings loguru tensorboard 2>&1 | tail -1

python3 /root/phat/speculators/scripts/train.py \
  --verifier-name-or-path MiniMaxAI/MiniMax-M2.7 \
  --speculator-type peagle \
  --from-pretrained /data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/checkpoints/4 \
  --data-path '"$BASE"'/gen_merged \
  --save-path '"$BASE"'/checkpoints \
  --log-dir '"$BASE"'/logs \
  --run-name peagle-minimax-m2.7-v2-1 \
  --lr 6e-4 \
  --epochs 10 \
  --total-seq-len 4096 \
  --noise-std 0.05 \
  --hidden-states-dtype bfloat16 \
  --checkpoint-freq 1 \
  --save-best \
  --scheduler-type cosine \
  --scheduler-warmup-steps 3000 \
  --scheduler-total-steps 500000 \
  --eval-interval-steps 1000 \
  --train-ratio 0.99 \
  --logger tensorboard \
  --legacy-data \
  --num-workers 4 \
  --prefetch-factor 2
'

echo "Started: docker logs -f peagle-train-v2-1"
