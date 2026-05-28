#!/bin/bash
# Push a checkpoint to HuggingFace with flat LlamaConfig format
# Usage: ./push_checkpoint.sh <checkpoint_dir> [epoch_name]
set -e

CKPT_DIR=${1:?Usage: $0 <checkpoint_dir> [epoch_name]}
EPOCH_NAME=${2:-"latest"}
REPO_ID="phatv9/p-eagle-minimax-m2.7"

echo "Flattening config to LlamaConfig format..."
python3 -c "
import json

with open('$CKPT_DIR/config.json') as f:
    config = json.load(f)

tl = config.get('transformer_layer_config', {})
if not tl:
    print('Config already flat')
    exit(0)

flat = {
    'architectures': ['LlamaForCausalLM'],
    'model_type': tl.get('model_type', 'llama'),
    'hidden_size': tl.get('hidden_size'),
    'intermediate_size': tl.get('intermediate_size'),
    'num_hidden_layers': tl.get('num_hidden_layers'),
    'num_attention_heads': tl.get('num_attention_heads'),
    'num_key_value_heads': tl.get('num_key_value_heads'),
    'head_dim': tl.get('head_dim'),
    'hidden_act': tl.get('hidden_act', 'silu'),
    'max_position_embeddings': tl.get('max_position_embeddings'),
    'initializer_range': tl.get('initializer_range', 0.02),
    'rms_norm_eps': tl.get('rms_norm_eps'),
    'rope_scaling': tl.get('rope_scaling'),
    'rope_theta': tl.get('rope_theta', 10000.0),
    'vocab_size': tl.get('vocab_size'),
    'draft_vocab_size': config.get('draft_vocab_size'),
    'attention_bias': tl.get('attention_bias', False),
    'attention_dropout': tl.get('attention_dropout', 0.0),
    'mlp_bias': tl.get('mlp_bias', False),
    'tie_word_embeddings': False,
    'use_cache': True,
    'dtype': config.get('dtype', 'bfloat16'),
    'ptd_token_id': config.get('ptd_token_id'),
}
flat = {k: v for k, v in flat.items() if v is not None}

with open('$CKPT_DIR/config.json', 'w') as f:
    json.dump(flat, f, indent=2)
print('Flattened')
"

echo "Pushing $EPOCH_NAME to $REPO_ID..."
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path='$CKPT_DIR',
    repo_id='$REPO_ID',
    path_in_repo='$EPOCH_NAME',
    commit_message='$EPOCH_NAME checkpoint (v2, 4-layer)',
    ignore_patterns=['optimizer_state_dict.pt', 'scheduler_state_dict.pt', 'config.py'],
)
print('Pushed to $REPO_ID/$EPOCH_NAME')
"
