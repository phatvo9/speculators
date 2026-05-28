#!/bin/bash
# V2 Finetune: 4-layer P-EAGLE on 18k synthesis data
# Requires: pretrain checkpoint from run_pretrain.sh
set -e

DOCKER_IMAGE="rocm/vllm-dev:vllm-0.19.0-2a69949bd-py3.12-nightlies-gfx950-dcgpu-rocm7.13.0a20260403-20260409-030442"
GPU_ID=${1:-0}
BASE_CKPT=${2:-"/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/checkpoints/checkpoint_best"}

docker rm -f peagle-finetune-v2 2>/dev/null || true

docker run -d \
  --name peagle-finetune-v2 \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --shm-size=64g \
  -v /root/phat:/root/phat \
  -v /data3:/data3 \
  -e HF_HOME=/data3/phat/.cache \
  -e ROCR_VISIBLE_DEVICES=$GPU_ID \
  -w /root/phat/speculators \
  $DOCKER_IMAGE \
  bash -c "
pip install --no-deps -e /root/phat/speculators 2>&1 | tail -1
pip install pydantic pydantic-settings loguru tensorboard 2>&1 | tail -1

python3 /root/phat/speculators/scripts/train.py \
  --verifier-name-or-path MiniMaxAI/MiniMax-M2.7 \
  --speculator-type peagle \
  --from-pretrained $BASE_CKPT \
  --data-path /data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v1/gen \
  --save-path /data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v2/checkpoints \
  --log-dir /data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v2/logs \
  --run-name peagle-minimax-m2.7-finetune-v2 \
  --lr 1e-5 \
  --epochs 15 \
  --total-seq-len 12288 \
  --noise-std 0.05 \
  --hidden-states-dtype bfloat16 \
  --checkpoint-freq 1 \
  --save-best \
  --scheduler-type cosine \
  --scheduler-warmup-steps 500 \
  --scheduler-total-steps 25000 \
  --logger tensorboard \
  --legacy-data \
  --num-workers 4 \
  --prefetch-factor 2
"

echo "Started: docker logs -f peagle-finetune-v2"
