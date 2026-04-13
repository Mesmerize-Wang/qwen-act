#!/bin/bash
# Quick training pipeline for validating end-to-end flow.
#
# Uses full dataset but drastically reduced epochs, and larger Stage 1
# batch size to exploit unused GPU memory. Target total runtime <= 30h.
#
# Does NOT modify run_all.sh or the training scripts. wandb runs are
# logged with distinct names (stage{1,2,3}-quick) so they do not mix
# with the full-training runs in the same `qwen-act` project.
#
# Usage:
#   bash scripts/run_quick.sh           # Run stages 1 -> 2 -> 3
#   bash scripts/run_quick.sh 1         # Only stage 1
#   bash scripts/run_quick.sh 2         # Only stage 2
#   bash scripts/run_quick.sh 3         # Only stage 3
#
# Note: Stage 0 (data conversion) is skipped. If you haven't run it,
#       run `bash scripts/run_all.sh 0` first.

set -e
cd "$(dirname "$0")/.."

STAGE=${1:-all}
SCRIPTS_DIR=scripts

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ============================================================
# Stage 1: Qwen3-VL QLoRA Fine-tuning (1 epoch)
# ============================================================
if [[ "$STAGE" == "all" || "$STAGE" == "1" ]]; then
    echo "============================================"
    echo "  Stage 1 (quick): Qwen3-VL QLoRA, 1 epoch"
    echo "============================================"
    python $SCRIPTS_DIR/train_stage1_qwen_lora.py \
        --model_path Qwen3-VL-4B-Instruct \
        --train_data dataset_tools/dataset_converted/qwen_sft_train.jsonl \
        --val_data dataset_tools/dataset_converted/qwen_sft_val.jsonl \
        --output_dir checkpoints/stage1_qwen_lora \
        --num_epochs 1 \
        --batch_size 4 \
        --gradient_accumulation_steps 4 \
        --lr 1e-4 \
        --lora_r 64 \
        --lora_alpha 16 \
        --lora_dropout 0.05 \
        --max_length 512 \
        --max_image_tokens 256 \
        --save_steps 500 \
        --seed 42 \
        --wandb_run_name stage1-quick
    echo "Stage 1 (quick) complete."
fi

# ============================================================
# Stage 2: DroneACT Training (500 epochs)
# ============================================================
if [[ "$STAGE" == "all" || "$STAGE" == "2" ]]; then
    echo "============================================"
    echo "  Stage 2 (quick): DroneACT, 500 epochs"
    echo "============================================"
    python $SCRIPTS_DIR/train_stage2_act.py \
        --train_data dataset_tools/dataset_converted/act_train_episodes.pkl \
        --val_data dataset_tools/dataset_converted/act_val_episodes.pkl \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --output_dir checkpoints/stage2_act \
        --num_epochs 500 \
        --batch_size 128 \
        --lr 1e-4 \
        --lr_backbone 1e-5 \
        --chunk_size 20 \
        --hidden_dim 256 \
        --dim_feedforward 2048 \
        --nheads 8 \
        --enc_layers 4 \
        --dec_layers 7 \
        --latent_dim 32 \
        --kl_weight 10 \
        --save_every 100 \
        --seed 42 \
        --wandb_run_name stage2-quick
    echo "Stage 2 (quick) complete."
fi

# ============================================================
# Stage 3: Bridge + Joint Fine-tuning (30 epochs)
# ============================================================
if [[ "$STAGE" == "all" || "$STAGE" == "3" ]]; then
    echo "============================================"
    echo "  Stage 3 (quick): Bridge, 30 epochs"
    echo "============================================"
    python $SCRIPTS_DIR/train_stage3_bridge.py \
        --qwen_model_path Qwen3-VL-4B-Instruct \
        --qwen_lora_path checkpoints/stage1_qwen_lora/best \
        --act_checkpoint checkpoints/stage2_act/best.pt \
        --train_data dataset_tools/dataset_converted/act_train_episodes.pkl \
        --val_data dataset_tools/dataset_converted/act_val_episodes.pkl \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --output_dir checkpoints/stage3_bridge \
        --num_epochs 30 \
        --batch_size 8 \
        --lr_bridge 1e-4 \
        --lr_act 1e-5 \
        --chunk_size 20 \
        --save_every 10 \
        --seed 42 \
        --wandb_run_name stage3-quick
    echo "Stage 3 (quick) complete."
fi

echo ""
echo "============================================"
echo "  Quick pipeline complete!"
echo "============================================"
