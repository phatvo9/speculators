"""Monitor checkpoint directory and push new epochs to HuggingFace Hub."""
import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi

CKPT_DIR = "/data3/phat/experiment/p-eagle/simple-train/minimax-m2.7-peagle/v1/checkpoints-50k-d8"
REPO_ID = "phatv9/p-eagle-minimax-m2.7"
POLL_INTERVAL = 60

api = HfApi()
pushed_epochs = set()


def flatten_config(config_path: str):
    """Convert speculators nested config to flat LlamaConfig (Amazon format)."""
    with open(config_path) as f:
        config = json.load(f)

    tl = config.get("transformer_layer_config", {})

    flat = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": tl.get("model_type", "llama"),
        "hidden_size": tl.get("hidden_size"),
        "intermediate_size": tl.get("intermediate_size"),
        "num_hidden_layers": tl.get("num_hidden_layers"),
        "num_attention_heads": tl.get("num_attention_heads"),
        "num_key_value_heads": tl.get("num_key_value_heads"),
        "head_dim": tl.get("head_dim"),
        "hidden_act": tl.get("hidden_act", "silu"),
        "max_position_embeddings": tl.get("max_position_embeddings"),
        "initializer_range": tl.get("initializer_range", 0.02),
        "rms_norm_eps": tl.get("rms_norm_eps"),
        "rope_scaling": tl.get("rope_scaling"),
        "rope_theta": tl.get("rope_theta", 10000.0),
        "vocab_size": tl.get("vocab_size"),
        "draft_vocab_size": config.get("draft_vocab_size"),
        "attention_bias": tl.get("attention_bias", False),
        "attention_dropout": tl.get("attention_dropout", 0.0),
        "mlp_bias": tl.get("mlp_bias", False),
        "tie_word_embeddings": False,
        "use_cache": True,
        "dtype": config.get("dtype", "bfloat16"),
        "ptd_token_id": config.get("ptd_token_id"),
    }

    # Remove None values
    flat = {k: v for k, v in flat.items() if v is not None}

    with open(config_path, "w") as f:
        json.dump(flat, f, indent=2)


def push_epoch(epoch_dir: Path, epoch: str):
    config_path = epoch_dir / "config.json"
    if not config_path.exists():
        return

    flatten_config(str(config_path))

    print(f"Pushing epoch {epoch} to {REPO_ID}...")
    api.upload_folder(
        folder_path=str(epoch_dir),
        repo_id=REPO_ID,
        path_in_repo=f"epoch-{epoch}",
        commit_message=f"Epoch {epoch} checkpoint (50k ultrachat, para_depths=8)",
        ignore_patterns=["optimizer_state_dict.pt", "scheduler_state_dict.pt"],
    )
    api.upload_folder(
        folder_path=str(epoch_dir),
        repo_id=REPO_ID,
        path_in_repo="latest",
        commit_message=f"Update latest to epoch {epoch}",
        ignore_patterns=["optimizer_state_dict.pt", "scheduler_state_dict.pt"],
    )
    print(f"Epoch {epoch} pushed")


def main():
    ckpt_path = Path(CKPT_DIR)
    print(f"Monitoring {ckpt_path} for new checkpoints...")

    while True:
        if ckpt_path.exists():
            for item in sorted(ckpt_path.iterdir()):
                if item.is_dir() and item.name.isdigit() and item.name not in pushed_epochs:
                    if (item / "model.safetensors").exists():
                        push_epoch(item, item.name)
                        pushed_epochs.add(item.name)
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
