#!/bin/bash
set -e

BASE=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2-1
GEN=$BASE/gen
MERGED=$BASE/gen_merged

echo "Waiting for ultrachat_new to finish..."
while true; do
    count=$(find $GEN/ultrachat_new -name "data_*.pt" 2>/dev/null | wc -l)
    echo "$(date): ultrachat_new: $count/50000"
    if [ "$count" -ge 50000 ]; then
        echo "ultrachat_new done!"
        break
    fi
    sleep 120
done

echo "=== Creating merged data directory ==="
mkdir -p $MERGED

python3 -c "
import os
from pathlib import Path

merged = Path('$MERGED')
idx = 0

sources = {
    'ultrachat_v1': Path('/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v1/gen/ultrachat'),
    'synthesis': Path('/data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v1/gen'),
    'perfectblend': Path('$GEN/perfectblend'),
    'ultrachat_new': Path('$GEN/ultrachat_new'),
}

# Also add magpie/sharegpt/codealapca if they exist
for extra in ['magpie', 'sharegpt_gpt4', 'codealapca']:
    p = Path('$GEN') / extra
    if p.exists() and len(list(p.glob('data_*.pt'))) > 0:
        sources[extra] = p

for name, src_dir in sources.items():
    count = 0
    for pt in sorted(src_dir.glob('data_*.pt')):
        dst = merged / f'data_{idx}.pt'
        if not dst.exists():
            os.symlink(pt, dst)
        idx += 1
        count += 1
    print(f'{name}: {count} samples')

print(f'Total merged: {idx} samples')
"

echo "=== Starting training ==="
ROCR_VISIBLE_DEVICES=1 python3 /root/phat/speculators/scripts/train.py \
  --verifier-name-or-path MiniMaxAI/MiniMax-M2.7 \
  --speculator-type peagle \
  --from-pretrained /data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/checkpoints/4 \
  --data-path $MERGED \
  --save-path $BASE/checkpoints \
  --log-dir $BASE/logs \
  --run-name peagle-minimax-m2.7-v2-1 \
  --lr 6e-4 \
  --epochs 10 \
  --total-seq-len 12288 \
  --noise-std 0.05 \
  --hidden-states-dtype bfloat16 \
  --checkpoint-freq 1 \
  --save-best \
  --scheduler-type cosine \
  --scheduler-warmup-steps 2000 \
  --scheduler-total-steps 150000 \
  --eval-interval-steps 1000 \
  --logger tensorboard \
  --train-ratio 0.99 \
  --legacy-data \
  --num-workers 4 \
  --prefetch-factor 2
