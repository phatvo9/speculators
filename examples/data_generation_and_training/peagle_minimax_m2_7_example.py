import sys
from pathlib import Path

# Add scripts directory to path so we can import the run_e2e function.
scripts_path = Path(__file__).absolute().parent.parent.parent / "scripts"
sys.path.append(str(scripts_path))

from gen_and_train import (  # noqa: E402
    DataGenArgs,
    TrainArgs,
    run_e2e,
)

### Example E2E run for P-EAGLE on MiniMax M2.7 ###

# P-EAGLE (Parallel EAGLE) extends EAGLE-3 with parallel multi-token prediction using
# Conditional-On-Distribution (COD) sampling for memory-efficient training.
#
# MiniMax M2.7 is a Mixture-of-Experts model (256 experts, 8 active per token) with
# non-standard dimensions:
#   - hidden_size=3072, num_attention_heads=48, head_dim=128, intermediate_size=1536
#   - The drafter uses Llama architecture with overridden intermediate_size and
#     num_attention_heads to satisfy Llama constraints:
#     * intermediate_size=8192 (dense FFN, not per-expert)
#     * num_attention_heads=24 (so that 24 * head_dim(128) == hidden_size(3072))


if __name__ == "__main__":
    VERIFIER_NAME_OR_PATH = "MiniMaxAI/MiniMax-M2.7"
    OUTPUT_PATH = "/data3/phat/experiment/p-eagle/minimax-m2.7"
    TOTAL_SEQ_LEN = 4096

    # Data Generation
    data_gen_args = DataGenArgs(
        dataset_name="magpie",
        train_data_path="/path/to/your/training_data.jsonl",  # Update with actual path
        assistant_pattern=r"\]~b\]ai\s*([\s\S]*?)\[e~\[",
        seq_length=TOTAL_SEQ_LEN,
        max_samples=500000,
    )

    # Vocab Mapping - set to None to use full vocabulary (no reduction)
    vocab_mapping_args = None

    train_args = TrainArgs(
        logger="trackio",
        lr=1e-4,
        total_seq_len=TOTAL_SEQ_LEN,
        run_name="peagle_minimax_m2_7",
        epochs=4,
        num_layers=1,
        speculator_type="peagle",
        para_depths=4,
        down_sample_ratio=0.7,
        down_sample_ratio_min=0.2,
        max_seq_len=2048,
        ptd_token_id=200063,
        no_norm_before_residual=True,
        # MoE/non-standard attention overrides
        draft_intermediate_size=8192,
        draft_num_attention_heads=24,
    )

    run_e2e(
        verifier_name_or_path=VERIFIER_NAME_OR_PATH,
        output_path=OUTPUT_PATH,
        data_gen_args=data_gen_args,
        vocab_mapping_args=vocab_mapping_args,
        train_args=train_args,
    )
