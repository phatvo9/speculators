#!/bin/bash
# V2 Pretrain: 4-layer P-EAGLE drafter for MiniMax-M2.7
# Data: 50k ultrachat + 18k synthesis (symlinked in gen/)
# GPU: single MI355X (ROCR node 1)

set -e

DOCKER_IMAGE="rocm/vllm-dev:vllm-0.19.0-2a69949bd-py3.12-nightlies-gfx950-dcgpu-rocm7.13.0a20260403-20260409-030442"
GPU_ID=${1:-1}  # Default ROCR node 1

docker rm -f peagle-train-v2 2>/dev/null || true

docker run -d \
  --name peagle-train-v2 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --shm-size=64g \
  -v /root/phat:/root/phat \
  -v /data3:/data3 \
  -e HF_HOME=/data3/phat/.cache \
  -e ROCR_VISIBLE_DEVICES=$GPU_ID \
  -w /root/phat/speculators \
  $DOCKER_IMAGE \
  bash -c '
pip install --no-deps -e /root/phat/speculators 2>&1 | tail -1
pip install pydantic pydantic-settings loguru tensorboard 2>&1 | tail -1

python3 /root/phat/speculators/scripts/train.py \
  --verifier-name-or-path MiniMaxAI/MiniMax-M2.7 \
  --speculator-type peagle \
  --data-path /data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/gen \
  --save-path /data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/checkpoints \
  --log-dir /data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/logs \
  --run-name peagle-minimax-m2.7-v2-4layer \
  --draft-intermediate-size 8192 \
  --draft-num-attention-heads 24 \
  --num-layers 4 \
  --lr 6e-4 \
  --epochs 12 \
  --total-seq-len 12288 \
  --para-depths 8 \
  --down-sample-ratio 0.7 \
  --down-sample-ratio-min 0.2 \
  --ptd-token-id 200063 \
  --max-seq-len 12288 \
  --no-norm-before-residual \
  --noise-std 0.05 \
  --hidden-states-dtype bfloat16 \
  --target-layer-ids 2 31 59 \
  --checkpoint-freq 1 \
  --save-best \
  --scheduler-type cosine \
  --scheduler-warmup-steps 1500 \
  --scheduler-total-steps 75000 \
  --logger tensorboard \
  --legacy-data \
  --num-workers 4 \
  --prefetch-factor 2
'

echo "Started: docker logs -f peagle-train-v2"
