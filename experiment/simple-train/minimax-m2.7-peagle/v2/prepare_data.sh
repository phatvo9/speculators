#!/bin/bash
# Prepare merged training data for v2
# Symlinks 50k ultrachat + 18k synthesis into one directory
set -e

DOCKER_IMAGE="rocm/vllm-dev:vllm-0.19.0-2a69949bd-py3.12-nightlies-gfx950-dcgpu-rocm7.13.0a20260403-20260409-030442"
OUT_DIR=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/gen
ULTRACHAT_DIR=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v1/gen/ultrachat
SYNTH_DIR=/data3/phat/experiment/p-eagle/finetune/minimax-m2.7-peagle/v1/gen

echo "=== Step 1: Generate ultrachat data (if not exists) ==="
ULTRACHAT_COUNT=$(find $ULTRACHAT_DIR -name "data_*.pt" 2>/dev/null | wc -l)
if [ "$ULTRACHAT_COUNT" -lt 50000 ]; then
  echo "Need to generate ultrachat data. Run with 4 GPUs:"
  echo "  ROCR_VISIBLE_DEVICES=0,1,5,6 docker run ... data_generation_offline.py"
  echo "  --target-model-path MiniMaxAI/MiniMax-M2.7"
  echo "  --train-data-path ultrachat"
  echo "  --output-dir $ULTRACHAT_DIR"
  echo "  --seq-length 4096 --max-samples 50000 --tensor-parallel-size 4"
  echo "  --batch-size 32 --layer-ids 2 31 59 61"
  exit 1
fi
echo "Found $ULTRACHAT_COUNT ultrachat samples"

echo "=== Step 2: Generate synthesis data (if not exists) ==="
SYNTH_COUNT=$(find $SYNTH_DIR -name "data_*.pt" 2>/dev/null | wc -l)
if [ "$SYNTH_COUNT" -lt 18000 ]; then
  echo "Need to generate synthesis data first."
  echo "1. Download and merge: python3 -c \"..."
  echo "2. Run data_generation_offline.py on merged JSONL"
  exit 1
fi
echo "Found $SYNTH_COUNT synthesis samples"

echo "=== Step 3: Create symlinks ==="
mkdir -p $OUT_DIR

python3 -c "
import os
from pathlib import Path

out_dir = Path('$OUT_DIR')
ultrachat_dir = Path('$ULTRACHAT_DIR')
synth_dir = Path('$SYNTH_DIR')

count = 0
for i in range(50000):
    src = ultrachat_dir / f'data_{i}.pt'
    dst = out_dir / f'data_{i}.pt'
    if src.exists() and not dst.exists():
        os.symlink(src, dst)
    if src.exists():
        count += 1

offset = 50000
synth_count = 0
for i in range(18200):
    src = synth_dir / f'data_{i}.pt'
    dst = out_dir / f'data_{offset + i}.pt'
    if src.exists() and not dst.exists():
        os.symlink(src, dst)
    if src.exists():
        synth_count += 1

print(f'Linked {count} ultrachat + {synth_count} synthesis = {count + synth_count} total')
"

echo "=== Done ==="
