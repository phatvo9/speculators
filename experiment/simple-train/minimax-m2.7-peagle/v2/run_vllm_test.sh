#!/bin/bash
# Test P-EAGLE drafter in vLLM inference
# Requires: checkpoint with flat LlamaConfig + ptd_token_id
set -e

DOCKER_IMAGE="rocm/vllm-dev:vllm-0.19.0-2a69949bd-py3.12-nightlies-gfx950-dcgpu-rocm7.13.0a20260403-20260409-030442"
CKPT=${1:-"/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v2/checkpoints/checkpoint_best"}
TP=${2:-4}

# Patch vLLM for MiniMax eagle3 support (needed for container's older vLLM)
# Copy speculative.py and minimax_m2.py from local vLLM
PATCH_CMD='
cp /root/phat/vllm/vllm/config/speculative.py /opt/python/lib/python3.12/site-packages/vllm/config/speculative.py
cp /root/phat/vllm/vllm/model_executor/models/minimax_m2.py /opt/python/lib/python3.12/site-packages/vllm/model_executor/models/minimax_m2.py
cp /root/phat/vllm/vllm/model_executor/models/interfaces.py /opt/python/lib/python3.12/site-packages/vllm/model_executor/models/interfaces.py
'

docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --shm-size=64g \
  -v /root/phat:/root/phat \
  -v /data3:/data3 \
  -e HF_HOME=/data3/phat/.cache \
  -e ROCR_VISIBLE_DEVICES=0,1,5,6 \
  -w /root/phat/speculators \
  $DOCKER_IMAGE \
  bash -c "
$PATCH_CMD

python3 -c \"
from vllm import LLM, SamplingParams

llm = LLM(
    model='MiniMaxAI/MiniMax-M2.7',
    tensor_parallel_size=$TP,
    max_model_len=2048,
    speculative_config={
        'method': 'eagle3',
        'model': '$CKPT',
        'num_speculative_tokens': 8,
        'parallel_drafting': True,
    },
    enforce_eager=True,
    trust_remote_code=True,
    gpu_memory_utilization=0.85,
)

print('=== vLLM loaded ===')
outputs = llm.generate(
    ['What is the capital of France?',
     'Explain quantum computing in simple terms.',
     'Write a haiku about the ocean.'],
    SamplingParams(max_tokens=100, temperature=0),
)
for o in outputs:
    print(f'Prompt: {o.prompt[:50]}...')
    print(f'Output: {o.outputs[0].text[:200]}')
    print()
\"
"
