# P-EAGLE: Parallel EAGLE Speculative Decoding

Paper: <https://arxiv.org/pdf/2602.01469>

## Overview

P-EAGLE is a **parallel** speculative decoding method. It trains a lightweight drafter model that predicts multiple future tokens in a **single forward pass**, unlike EAGLE-3 which predicts them sequentially (one forward pass per token).

The drafter uses a small Llama-based transformer (typically 1 layer) that takes hidden states from the base (verifier) model and outputs draft token predictions at multiple lookahead distances simultaneously.

## Key Concepts

### Depth

Depth = how many tokens ahead you're predicting.

- **Depth 0**: Predict the next token (1 ahead)
- **Depth 1**: Predict 2 tokens ahead
- **Depth 2**: Predict 3 tokens ahead
- **Depth k**: Predict k+1 tokens ahead

Example with input `"The cat sat on"`:

```
Depth 0: predict "the"    (next token)
Depth 1: predict "mat"    (2 ahead)
Depth 2: predict "."      (3 ahead)
```

All depths are computed in **one** forward pass. EAGLE-3 would need 3 sequential passes for the same result.

### COD Sampling (Conditional-On-Distribution)

Not all positions need predictions at every depth. Deeper depths are harder and less accurate, so P-EAGLE uses geometric subsampling to save memory:

- Depth 0: 100% of positions (all)
- Depth 1: ~r of positions (e.g., 70%)
- Depth 2: ~r² of positions (e.g., 49%)
- Depth k: max(r^k, r_min) of positions

Parameters:
- `down_sample_ratio` (r): decay rate per depth (default 0.7)
- `down_sample_ratio_min` (r_min): floor to prevent total dropout (default 0.2)
- `para_depths`: max number of depths (default 4-10)

The sampling is **random each training step** (acts as regularization), and positions are **chained**: depth k+1 candidates are `depth_k_positions + 1`, creating parent-child relationships between depths.

Implementation: `src/speculators/models/peagle/data.py`

### Hierarchical Attention Mask

The attention mask controls what each depth can see. It is **not** a simple causal mask — it's a sparse hierarchical pattern.

Three rules:

1. **Depth 0, same depth**: Standard **causal** mask (token can see all previous tokens)
2. **Depth > 0, same depth**: **Diagonal only** (each token can only see itself)
3. **Cross-depth** (deeper looking at shallower):
   - Can see **depth 0** causally, but shifted back by depth (depth k at position p sees depth 0 positions ≤ p-k)
   - Can see **intermediate parent** at exactly the parent position (depth k at position p sees depth k-1 at position p-1)

#### Visual Example

Sequence `[A, B, C, D]`, `para_depth=3`. After COD sampling, depth 1 keeps positions B,D and depth 2 keeps position C:

Sampled tokens: `A₀ B₀ C₀ D₀ B₁ D₁ C₂` (subscript = depth)

```
         K:  A₀  B₀  C₀  D₀  B₁  D₁  C₂
      Q:
      A₀     ✓   .   .   .   .   .   .     causal d0
      B₀     ✓   ✓   .   .   .   .   .     causal d0
      C₀     ✓   ✓   ✓   .   .   .   .     causal d0
      D₀     ✓   ✓   ✓   ✓   .   .   .     causal d0
      B₁     ✓   .   .   .   ✓   .   .     d0≤pos0, self
      D₁     ✓   ✓   ✓   .   .   ✓   .     d0≤pos2, self
      C₂     ✓   .   .   .   ✓   .   ✓     d0≤pos0, parent B₁, self
```

This prevents information leakage while letting deeper depths condition on shallower predictions.

Implementation: `src/speculators/models/peagle/attention.py`

## Architecture

### Model Structure

P-EAGLE inherits from EAGLE-3. The drafter model consists of:

```
embed_tokens    Embedding(verifier_vocab, hidden_size)     [from verifier, trainable]
fc              Linear(3 * hidden_size, hidden_size)       [projects concatenated hidden states]
mask_hidden     Parameter(1, 1, 3 * hidden_size)           [learnable padding for unsampled positions]
layers[0]       Eagle3FirstLayer(2*hidden → hidden)        [first layer takes cat(embed, hidden)]
layers[1..N]    LlamaDecoderLayer(hidden → hidden)         [standard transformer layers]
norm            RMSNorm(hidden_size)                       [final normalization]
lm_head         Linear(hidden_size, draft_vocab_size)      [prediction head, frozen from verifier]
verifier_norm   RMSNorm(hidden_size)                       [for computing targets, frozen]
verifier_lm_head Linear(hidden_size, draft_vocab_size)     [for computing targets, frozen]
rotary_emb      LlamaRotaryEmbedding                       [uses 2x hidden_size config]
```

The drafter always uses **Llama architecture** regardless of the base model (for vLLM compatibility).

### Input Format

The drafter receives from vLLM data generation:
- `hidden_states`: `[batch, seq_len, 3 * hidden_size]` — concatenation of 3 auxiliary hidden states from verifier layers (e.g., layers 1, 30, 58 for a 62-layer model)
- `input_ids`: `[batch, seq_len]` — token IDs in verifier vocabulary
- `verifier_last_hidden_states`: `[batch, seq_len, hidden_size]` — final layer hidden states (for computing targets)
- `loss_mask`: `[batch, seq_len]` — which positions to compute loss on

### Forward Pass (Training)

```
1. COD Sampling
   sample_indices = generate_cod_sample_indices(seq_length, loss_mask, ...)
   → list of K tensors with position indices per depth

2. Expand to parallel depths
   hidden_states: [batch, seq, 3*H] → pad to [batch, seq*K, 3*H] using mask_hidden
   input_ids:     [batch, seq]       → pad to [batch, seq*K] using ptd_token_id

3. Project and embed
   hidden = fc(hidden_states)            → [batch, seq*K, H]
   embeds = embed_tokens(input_ids)      → [batch, seq*K, H]
   layer_input = cat([embeds, hidden])   → [batch, seq*K, 2*H]

4. Select sampled positions only
   all_indices = [d*seq + idx for d, indices in enumerate(sample_indices)]
   layer_input = layer_input[:, all_indices, :]   → [batch, total_sampled, 2*H]

5. Build attention mask
   mask_mod = create_peagle_mask_mod(all_indices, seq_length, para_depth, sample_ids)
   attention_mask = create_block_mask(mask_mod, ...)

6. Forward through transformer
   Layer 0 (Eagle3FirstLayer): splits [embeds | hidden], applies attention → [batch, S, H]
   Layer 1..N: standard decoder layers → [batch, S, H]

7. Compute logits and loss
   logits = lm_head(norm(output))                                    → [batch, S, vocab]
   targets = verifier_lm_head(verifier_norm(verifier_last_hidden_states))  → [batch, seq, vocab]
   targets = targets.repeat(K)[:, all_indices, :]                    → [batch, S, vocab]
   loss = KL_div(logits, targets), normalized per-depth, equal weight per depth

8. Return (draft_tokens, loss, metrics)
```

### Loss Function

- **KL divergence** between drafter logits and verifier logits (soft targets)
- Each depth contributes **equally** to the total loss (normalized independently per depth)
- Only `prediction_loss_weight * prediction_loss` — no distillation loss (unlike EAGLE-3)
- Per-depth accuracy tracked for debugging (`accuracy_depth_0`, `accuracy_depth_1`, etc.)

### Eagle3 First Layer

The first transformer layer is special (`Eagle3FirstLayerMixin`):
- Takes `[2 * hidden_size]` input (concatenated embeddings + projected hidden states)
- Splits into `embeds` and `hidden` halves
- Applies separate norms: `input_layernorm(embeds)` and `hidden_norm(hidden)`
- Recombines for Q/K/V projections (which are `2*hidden → attention_dim`)
- Residual connection uses the `hidden` half only
- After attention + residual + MLP, output is `[hidden_size]`

## P-EAGLE vs EAGLE-3

| | EAGLE-3 | P-EAGLE |
|---|---|---|
| **Drafting** | Sequential loop over `ttt_steps` | Parallel, single forward pass |
| **Forward passes per draft** | `ttt_steps` × layers | 1 × layers |
| **Attention** | Causal + diagonal extension per step | Hierarchical sparse mask |
| **KV cache** | DynamicCache across steps | None (single pass) |
| **Position sampling** | All positions | COD geometric subsampling |
| **Loss** | KL + optional distillation | KL only |
| **Embeddings** | Frozen (default) | Trainable |
| **Extra forward kwargs** | `ttt_steps`, `ttt_step_loss_decay`, `use_off_policy_tokens` | None (all in config) |

## Training Configuration

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `para_depths` | 8 | Number of parallel prediction depths (K) |
| `down_sample_ratio` | 0.7 | Geometric decay ratio for COD sampling |
| `down_sample_ratio_min` | 0.2 | Minimum retention ratio floor |
| `ptd_token_id` | 0 | Token ID for padding unsampled positions |
| `max_seq_len` | 2048 | Max sequence length for attention mask |
| `prediction_loss_weight` | 1.0 | Weight for prediction loss |
| `num_layers` | 1-4 | Number of drafter transformer layers |
| `draft_vocab_size` | full | Draft vocabulary size (can be reduced) |
| `embed_requires_grad` | True | Train embedding layer (True for P-EAGLE) |
| `norm_before_residual` | False | Apply norm before residual connection |

### MoE / Non-Standard Models

For MoE models (e.g., MiniMax M2.7) where the verifier's dimensions don't directly map to a dense Llama drafter:

| Parameter | Description |
|-----------|-------------|
| `--draft-intermediate-size` | Override FFN intermediate size (MoE per-expert size is too small) |
| `--draft-num-attention-heads` | Override attention heads (when `num_heads * head_dim != hidden_size`) |

Example: MiniMax M2.7 has `intermediate_size=1536` (per-expert) and `num_attention_heads=48` (48*128=6144 ≠ hidden_size 3072). The drafter needs `--draft-intermediate-size 8192 --draft-num-attention-heads 24`.

### Training Command

```bash
# Single GPU
python scripts/train.py \
  --verifier-name-or-path <model> \
  --speculator-type peagle \
  --data-path <data_dir> \
  --save-path <checkpoint_dir> \
  --para-depths 4 \
  --num-layers 1 \
  --lr 1e-4 \
  --epochs 4 \
  --total-seq-len 4096

# Multi-GPU (FSDP)
torchrun --standalone --nproc_per_node=<num_gpus> scripts/train.py \
  --verifier-name-or-path <model> \
  --speculator-type peagle \
  ...
```

### Checkpoint Format

```
save_path/
  0/                          # epoch 0
    config.json               # PEagleSpeculatorConfig
    model.safetensors         # model weights
    optimizer_state_dict.pt
    scheduler_state_dict.pt
  1/                          # epoch 1
    ...
  checkpoint_best/            # symlink to best epoch (if --save-best)
```

The saved checkpoint is directly loadable by vLLM for inference with `"method": "eagle3"` and `"parallel_drafting": true`.

## Code Organization

```
src/speculators/models/peagle/
  config.py       PEagleSpeculatorConfig (inherits Eagle3SpeculatorConfig)
  core.py         PEagleDraftModel (inherits Eagle3DraftModel) — forward pass
  attention.py    Hierarchical attention mask (create_peagle_mask_mod)
  data.py         COD sampling (generate_cod_sample_indices)
  __init__.py     Re-exports

src/speculators/models/eagle3/
  config.py       Eagle3SpeculatorConfig — base config
  core.py         Eagle3DraftModel — model init, weight loading, EAGLE-3 forward
  attention.py    EAGLE-3 attention masks
  model_definitions.py  Eagle3FirstLayerMixin, per-architecture first layers

src/speculators/models/base_components.py   Model component registry (Llama, Qwen3)
src/speculators/model.py                    SpeculatorModel base class + registry
src/speculators/train/trainer.py            Training loop
src/speculators/train/data.py               Dataset and collation
src/speculators/train/checkpointer.py       Checkpoint save/load

scripts/train.py                            CLI entry point for training
scripts/gen_and_train.py                    E2E pipeline wrapper
examples/data_generation_and_training/      Example configs per model
```
