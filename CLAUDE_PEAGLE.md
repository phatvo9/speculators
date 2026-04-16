# Project: Finish & Test P-EAGLE Training Implementation in Speculators

## Context

- P-EAGLE (paper: <https://arxiv.org/pdf/2602.01469>) is a parallel speculative decoding method that drafts tokens in parallel rather than autoregressively.
- The training framework is partially implemented in PR #393: <https://github.com/vllm-project/speculators/pull/393/changes#diff-16235e8a620838f296643d296bb73d55cf6b4fe0aa9ca5f08d7e01f43ec19a41>
- Codebase: `/root/phat/speculators`, branch `peagle-development`
- vLLM (already has P-EAGLE inference support): `/root/phat/vllm`

## Reference Artifacts

- Working P-EAGLE drafters on HuggingFace: `amazon/Qwen3-Coder-30B-A3B-Instruct-P-EAGLE`, `amazon/gpt-oss-120b-p-eagle` — use these as reference for expected checkpoint structure, config format, and architecture.
- Paper describes the training objective (parallel draft head training with tree attention).

## Environment

- Docker image: `rocm/vllm-dev` (AMD GPUs / ROCm) 
- **GPUs**: 0,3,4,6 available (ROCR nodes 1,0,5,6) (AMD Instinct MI355X GPUs)
- HF/model cache dir: `/data3/phat/.cache/`
- Checkpoint output dir: `/data3/phat/experiment/p-eagle/`

## Tasks (in order)

### 1. Understand the current state

Read the PR diff and the existing code on `peagle-development` branch. Identify what's implemented, what's stubbed out, and what's broken or missing. Summarize findings before making changes.

### 2. Complete the implementation

Fill in any missing pieces (data pipeline, loss function, training loop, config handling, checkpoint saving) following the paper's methodology. Match the checkpoint format of the reference Amazon drafters so the output is directly compatible with vLLM.

### 3. Test training end-to-end

Run a small-scale training job to verify the pipeline works:

- Base model: `Qwen/Qwen3-Coder-30B-A3B-Instruct`
- Use a small dataset / few steps — goal is correctness, not convergence.
- Save checkpoint to `/data3/phat/experiment/p-eagle/`

### 4. Validate with vLLM inference

Confirm the trained drafter loads and runs in vLLM:

```bash
vllm serve \
  --model Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --speculative-config '{"method": "eagle3", "model": "/data3/phat/experiment/p-eagle/<checkpoint>", "num_speculative_tokens": 10, "parallel_drafting": true}' \
  --no-enable-prefix-caching \
  --async-scheduling
```

Send a test request and verify speculative decoding is active (check logs for acceptance rate / draft token stats).

### 5. Report results

Summarize: what was missing/fixed, training logs, and whether the drafter successfully accelerates inference in vLLM.

## Guidelines

- Before editing any file, read it fully first. The codebase may have conventions from the existing EAGLE/EAGLE-2/EAGLE-3 trainers — follow them.
- If you hit ambiguity in the PR or paper, check how the reference Amazon checkpoints are structured (`config.json`, model weights, etc.) for guidance.
- Commit logical units of work with clear messages on the `peagle-development` branch.
- If a step fails, diagnose and fix before moving on — don't skip.