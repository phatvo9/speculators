#!/bin/bash
# Generate hidden states for all v2-1 datasets
# Run inside docker container with GPU access
set -e

BASE=/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2-1
MODEL=MiniMaxAI/MiniMax-M2.7

gen_hidden_states() {
    local name=$1
    local jsonl=$2
    local max_samples=$3
    local out_dir=$BASE/gen/$name

    if [ -d "$out_dir" ]; then
        existing=$(find $out_dir -name "data_*.pt" 2>/dev/null | wc -l)
        if [ "$existing" -ge "$max_samples" ]; then
            echo "=== $name: already have $existing samples, skipping ==="
            return
        fi
        echo "=== $name: resuming from $existing samples ==="
    fi

    echo "=== Generating $name ($max_samples samples) ==="
    python3 /root/phat/speculators/scripts/data_generation_offline.py \
      --target-model-path $MODEL \
      --train-data-path $jsonl \
      --output-dir $out_dir \
      --seq-length 4096 \
      --max-samples $max_samples \
      --tensor-parallel-size 1 \
      --gpu-memory-utilization 0.7 \
      --batch-size 8 \
      --layer-ids 2 31 59 61 \
      --token-freq-path $out_dir/token_freq.pt
}

# perfectblend already generating separately, skip if done
gen_hidden_states "perfectblend" "$BASE/perfectblend_50k.jsonl" 50000
gen_hidden_states "ultrachat_new" "$BASE/ultrachat_50k_new.jsonl" 50000
gen_hidden_states "magpie" "$BASE/magpie_50k.jsonl" 50000
gen_hidden_states "sharegpt_gpt4" "$BASE/sharegpt_gpt4_50k.jsonl" 50000
gen_hidden_states "codealapca" "$BASE/codealapca_10k.jsonl" 10000

echo "=== All data generation complete ==="
echo "Summary:"
for d in perfectblend ultrachat_new magpie sharegpt_gpt4 codealapca; do
    count=$(find $BASE/gen/$d -name "data_*.pt" 2>/dev/null | wc -l)
    echo "  $d: $count samples"
done
