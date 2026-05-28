#!/bin/bash
# Auto-start training after data gen completes
# Run inside the peagle-datagen container

DATA_DIR=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v1/gen/ultrachat
SAVE_DIR=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v1/checkpoints-50k
LOG_DIR=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v1/logs-50k

echo "Waiting for data generation to complete..."
while true; do
    COUNT=$(ls ${DATA_DIR}/*.pt 2>/dev/null | wc -l)
    # Check if data_generation_offline is still running
    if ! pgrep -f data_generation_offline > /dev/null 2>&1; then
        echo "Data gen process finished. Sample count: $COUNT"
        break
    fi
    echo "$(date): $COUNT samples generated..."
    sleep 300
done

echo ""
echo "=== Starting training with $COUNT samples ==="
echo "LR=6e-4, cosine scheduler, warmup=2000 steps, total=60000 steps"
echo ""

# Use 2 GPUs (ROCR 0,1)
ROCR_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  /root/phat/speculators/scripts/train.py \
  --verifier-name-or-path MiniMaxAI/MiniMax-M2.7 \
  --speculator-type peagle \
  --data-path ${DATA_DIR} \
  --save-path ${SAVE_DIR} \
  --log-dir ${LOG_DIR} \
  --run-name peagle-minimax-m2.7-50k-v1 \
  --draft-intermediate-size 8192 \
  --draft-num-attention-heads 24 \
  --num-layers 1 \
  --lr 6e-4 \
  --epochs 8 \
  --total-seq-len 4096 \
  --para-depths 4 \
  --down-sample-ratio 0.7 \
  --down-sample-ratio-min 0.2 \
  --ptd-token-id 200063 \
  --max-seq-len 4096 \
  --no-norm-before-residual \
  --noise-std 0.05 \
  --hidden-states-dtype bfloat16 \
  --target-layer-ids 2 31 59 \
  --checkpoint-freq 1 \
  --save-best \
  --scheduler-type cosine \
  --scheduler-warmup-steps 2000 \
  --scheduler-total-steps 60000 \
  --logger tensorboard \
  --legacy-data \
  --num-workers 4 \
  --prefetch-factor 2
