#!/bin/bash
# Master training pipeline for Drone VLA dual-system model.
#
# Architecture:
#   Qwen3-VL-4B-Instruct (low-freq high-level planner)
#       -> Bridge projection
#           -> DroneACT (high-freq low-level 4-DOF actor)
#
# Training stages:
#   Stage 0: Data conversion
#   Stage 1: Qwen3-VL QLoRA fine-tuning
#   Stage 2: DroneACT training
#   Stage 3: Bridge + joint fine-tuning
#
# All new models are saved to checkpoints/; original models are never modified.
# Converted data is saved to dataset_tools/dataset_converted/; original data is untouched.
#
# Usage:
#   bash scripts/run_all.sh [stage]
#   bash scripts/run_all.sh 0      # Run only stage 0
#   bash scripts/run_all.sh 1      # Run only stage 1
#   bash scripts/run_all.sh 2      # Run only stage 2
#   bash scripts/run_all.sh 3      # Run only stage 3
#   bash scripts/run_all.sh all    # Run all stages (default)

set -e
cd "$(dirname "$0")/.."

STAGE=${1:-all}
SCRIPTS_DIR=scripts

# ============================================================
# Stage 0: Data Conversion
# ============================================================
if [[ "$STAGE" == "all" || "$STAGE" == "0" ]]; then
    echo "============================================"
    echo "  Stage 0: Converting dataset"
    echo "============================================"
    python $SCRIPTS_DIR/convert_dataset.py \
        --src_dir dataset_tools/dataset_train \
        --dst_dir dataset_tools/dataset_converted \
        --val_ratio 0.1 \
        --qwen_plan_horizon 10 \
        --qwen_sample_stride 5 \
        --seed 42
    echo "Stage 0 complete."
fi

# ============================================================
# Stage 1: Qwen3-VL QLoRA Fine-tuning
# ============================================================
if [[ "$STAGE" == "all" || "$STAGE" == "1" ]]; then
    echo "============================================"
    echo "  Stage 1: Qwen3-VL QLoRA Fine-tuning"
    echo "============================================"
    python $SCRIPTS_DIR/train_stage1_qwen_lora.py \
        --model_path Qwen3-VL-4B-Instruct \
        --train_data dataset_tools/dataset_converted/qwen_sft_train.jsonl \
        --val_data dataset_tools/dataset_converted/qwen_sft_val.jsonl \
        --output_dir checkpoints/stage1_qwen_lora \
        --num_epochs 3 \
        --batch_size 1 \
        --gradient_accumulation_steps 16 \
        --lr 1e-4 \
        --lora_r 64 \
        --lora_alpha 16 \
        --lora_dropout 0.05 \
        --max_length 512 \
        --max_image_tokens 256 \
        --save_steps 500 \
        --seed 42
    echo "Stage 1 complete."
fi

# ============================================================
# Stage 2: DroneACT Training
# ============================================================
if [[ "$STAGE" == "all" || "$STAGE" == "2" ]]; then
    echo "============================================"
    echo "  Stage 2: DroneACT Training"
    echo "============================================"
    python $SCRIPTS_DIR/train_stage2_act.py \
        --train_data dataset_tools/dataset_converted/act_train_episodes.pkl \
        --val_data dataset_tools/dataset_converted/act_val_episodes.pkl \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --output_dir checkpoints/stage2_act \
        --num_epochs 2000 \
        --batch_size 64 \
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
        --seed 42
    echo "Stage 2 complete."
fi

# ============================================================
# Stage 3: Bridge + Joint Fine-tuning
# ============================================================
if [[ "$STAGE" == "all" || "$STAGE" == "3" ]]; then
    echo "============================================"
    echo "  Stage 3: Bridge + Joint Fine-tuning"
    echo "============================================"
    python $SCRIPTS_DIR/train_stage3_bridge.py \
        --qwen_model_path Qwen3-VL-4B-Instruct \
        --qwen_lora_path checkpoints/stage1_qwen_lora/best \
        --act_checkpoint checkpoints/stage2_act/best.pt \
        --train_data dataset_tools/dataset_converted/act_train_episodes.pkl \
        --val_data dataset_tools/dataset_converted/act_val_episodes.pkl \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --output_dir checkpoints/stage3_bridge \
        --num_epochs 200 \
        --batch_size 8 \
        --lr_bridge 1e-4 \
        --lr_act 1e-5 \
        --chunk_size 20 \
        --save_every 50 \
        --seed 42
    echo "Stage 3 complete."
fi

echo ""
echo "============================================"
echo "  Pipeline complete!"
echo "============================================"
echo ""
echo "Model outputs:"
echo "  Stage 1 (Qwen LoRA): checkpoints/stage1_qwen_lora/"
echo "  Stage 2 (ACT):       checkpoints/stage2_act/"
echo "  Stage 3 (Bridge):    checkpoints/stage3_bridge/"
echo ""
echo "Inference examples:"
echo "  # ACT-only:"
echo "  python scripts/inference_vla.py --mode act_only \\"
echo "    --act_checkpoint checkpoints/stage2_act/best.pt \\"
echo "    --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \\"
echo "    --image_path <your_image.jpg> \\"
echo "    --state '[0,0,300,0,-180,0]'"
echo ""
echo "  # Full VLA:"
echo "  python scripts/inference_vla.py --mode vla \\"
echo "    --qwen_model_path Qwen3-VL-4B-Instruct \\"
echo "    --qwen_lora_path checkpoints/stage1_qwen_lora/best \\"
echo "    --bridge_checkpoint checkpoints/stage3_bridge/best.pt \\"
echo "    --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \\"
echo "    --image_path <your_image.jpg> \\"
echo "    --instruction 'Move to the tree on the front side' \\"
echo "    --state '[-358.9,-267.8,300.0,-0.16,-179.7,0.51]'"
echo ""
echo "  # Evaluation:"
echo "  python scripts/inference_vla.py --mode eval \\"
echo "    --bridge_checkpoint checkpoints/stage3_bridge/best.pt \\"
echo "    --qwen_model_path Qwen3-VL-4B-Instruct \\"
echo "    --qwen_lora_path checkpoints/stage1_qwen_lora/best \\"
echo "    --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \\"
echo "    --eval_data dataset_tools/dataset_converted/act_val_episodes.pkl \\"
echo "    --vlm_interval 10 --temporal_agg"
