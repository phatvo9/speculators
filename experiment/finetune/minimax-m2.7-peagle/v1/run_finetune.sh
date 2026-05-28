#!/bin/bash
set -e

DATA_JSONL=/data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v1/merged_18k.jsonl
GEN_DIR=/data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v1/gen
SAVE_DIR=/data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v1/checkpoints
LOG_DIR=/data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v1/logs
BASE_CKPT=$1  # Pass the base checkpoint path as argument

if [ -z "$BASE_CKPT" ]; then
    echo "Usage: $0 <base_checkpoint_path>"
    exit 1
fi

echo "=== Step 1: Generate hidden states from synthesis data ==="
echo "Using 4 GPUs for data gen (TP=4)..."

ROCR_VISIBLE_DEVICES=0,1,5,6 python3 /root/phat/speculators/scripts/data_generation_offline.py \
  --target-model-path MiniMaxAI/MiniMax-M2.7 \
  --train-data-path "$DATA_JSONL" \
  --output-dir "$GEN_DIR" \
  --seq-length 4096 \
  --max-samples 18200 \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.85 \
  --batch-size 32 \
  --layer-ids 2 31 59 61 \
  --token-freq-path "$GEN_DIR/token_freq.pt"

echo "=== Step 2: Finetune from base checkpoint ==="
echo "Using 2 GPUs for training..."

ROCR_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  /root/phat/speculators/scripts/train.py \
  --verifier-name-or-path MiniMaxAI/MiniMax-M2.7 \
  --speculator-type peagle \
  --from-pretrained "$BASE_CKPT" \
  --data-path "$GEN_DIR" \
  --save-path "$SAVE_DIR" \
  --log-dir "$LOG_DIR" \
  --run-name peagle-minimax-m2.7-finetune-v1 \
  --lr 1e-5 \
  --epochs 8 \
  --total-seq-len 4096 \
  --noise-std 0.05 \
  --hidden-states-dtype bfloat16 \
  --checkpoint-freq 1 \
  --save-best \
  --scheduler-type cosine \
  --scheduler-warmup-steps 500 \
  --scheduler-total-steps 12000 \
  --logger tensorboard \
  --legacy-data \
  --num-workers 4 \
  --prefetch-factor 2

echo "=== Finetune complete ==="
