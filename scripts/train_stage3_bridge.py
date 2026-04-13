"""
Stage 3: Train the VLM-ACT bridge with joint fine-tuning.

Purpose: Connect Qwen3-VL's understanding to ACT's action generation.
         Qwen3-VL is frozen, bridge is fully trained, ACT is fine-tuned.

Input:
    - Stage 1 Qwen3-VL LoRA adapter
    - Stage 2 ACT checkpoint
    - Training data with images, states, instructions, and actions

Output: Bridge weights + fine-tuned ACT (does NOT modify Stage 1/2 checkpoints)

Usage:
    python scripts/train_stage3_bridge.py \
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
        --lr_act 1e-5
"""

import argparse
import json
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from drone_act_model import DroneACTPolicy
from drone_dataset import DroneBridgeDataset
from vla_model import VLMBridge


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen_model_path", type=str, default="Qwen3-VL-4B-Instruct")
    parser.add_argument("--qwen_lora_path", type=str, default="checkpoints/stage1_qwen_lora/best")
    parser.add_argument("--act_checkpoint", type=str, default="checkpoints/stage2_act/best.pt")
    parser.add_argument("--train_data", type=str,
                        default="dataset_tools/dataset_converted/act_train_episodes.pkl")
    parser.add_argument("--val_data", type=str,
                        default="dataset_tools/dataset_converted/act_val_episodes.pkl")
    parser.add_argument("--norm_stats", type=str,
                        default="dataset_tools/dataset_converted/act_norm_stats.pkl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/stage3_bridge")
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr_bridge", type=float, default=1e-4)
    parser.add_argument("--lr_act", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--max_image_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb_project", type=str, default="qwen-act")
    parser.add_argument("--wandb_run_name", type=str, default="stage3-bridge")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    return parser.parse_args()


def extract_vlm_features_batch(qwen_model, processor, images_pil, instructions, device):
    """
    Extract VLM features for a batch.
    images_pil: list of PIL.Image
    instructions: list of str
    Returns: (B, vlm_hidden_dim)
    """
    all_hidden = []
    for img, inst in zip(images_pil, instructions):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": inst},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text],
            images=[img],
            return_tensors="pt",
            padding=True,
        ).to(device)

        with torch.no_grad():
            outputs = qwen_model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden = outputs.hidden_states[-1]  # (1, seq, hidden)
            pooled = hidden.squeeze(0).mean(dim=0)  # (hidden,)
            all_hidden.append(pooled)

    return torch.stack(all_hidden, dim=0)  # (B, hidden)


def bridge_collate_fn(batch):
    """Custom collate that handles mixed tensor/string data."""
    images = torch.stack([b["image"] for b in batch])
    states = torch.stack([b["state"] for b in batch])
    actions = torch.stack([b["actions"] for b in batch])
    is_pad = torch.stack([b["is_pad"] for b in batch])
    instructions = [b["instruction"] for b in batch]
    return {
        "image": images,
        "state": states,
        "actions": actions,
        "is_pad": is_pad,
        "instruction": instructions,
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    use_wandb = not args.no_wandb
    if use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Stage 3: VLM-ACT Bridge Training ===")

    # ---- Load Qwen3-VL with LoRA (frozen) ----
    print("Loading Qwen3-VL with LoRA adapter...")
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    from peft import PeftModel

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    qwen_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.qwen_model_path,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load LoRA adapter
    qwen_model = PeftModel.from_pretrained(qwen_model, args.qwen_lora_path)
    qwen_model.eval()
    for param in qwen_model.parameters():
        param.requires_grad = False

    qwen_processor = AutoProcessor.from_pretrained(
        args.qwen_lora_path,
        trust_remote_code=True,
        max_pixels=args.max_image_tokens * 28 * 28,
        min_pixels=56 * 56,
    )

    vlm_hidden_dim = qwen_model.config.text_config.hidden_size  # 2560
    print(f"VLM hidden dim: {vlm_hidden_dim}")

    # ---- Load ACT from Stage 2 ----
    print("Loading ACT from Stage 2 checkpoint...")
    act_ckpt = torch.load(args.act_checkpoint, map_location="cpu")
    act_config = act_ckpt["config"]
    act_config["use_vlm_conditioning"] = True  # Enable VLM conditioning

    act_policy = DroneACTPolicy(act_config).to(device)

    # Load weights (skip missing vlm-conditioning keys which are new)
    missing, unexpected = act_policy.load_state_dict(act_ckpt["model_state_dict"], strict=False)
    print(f"ACT loaded. Missing keys (expected for new VLM conditioning): {len(missing)}")

    # ---- Bridge ----
    bridge = VLMBridge(
        vlm_hidden_dim=vlm_hidden_dim,
        act_hidden_dim=act_config["hidden_dim"],
    ).to(device)
    print(f"Bridge parameters: {sum(p.numel() for p in bridge.parameters()) / 1e3:.1f}K")

    # ---- Dataset ----
    train_dataset = DroneBridgeDataset(
        args.train_data, args.norm_stats, chunk_size=args.chunk_size
    )
    val_dataset = DroneBridgeDataset(
        args.val_data, args.norm_stats, chunk_size=args.chunk_size
    )
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=bridge_collate_fn, num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=bridge_collate_fn, num_workers=2, pin_memory=True,
    )

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW([
        {"params": bridge.parameters(), "lr": args.lr_bridge},
        {"params": act_policy.parameters(), "lr": args.lr_act},
    ], weight_decay=args.weight_decay)

    # ---- Training ----
    best_val_loss = float("inf")
    print(f"\nStarting training: {args.num_epochs} epochs")

    for epoch in range(args.num_epochs):
        bridge.train()
        act_policy.train()
        epoch_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
        for batch in pbar:
            image = batch["image"].to(device)
            state = batch["state"].to(device)
            actions = batch["actions"].to(device)
            is_pad = batch["is_pad"].to(device)
            instructions = batch["instruction"]

            # Extract VLM features (no grad through Qwen)
            images_pil = []
            for i in range(image.shape[0]):
                img_np = (image[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                images_pil.append(Image.fromarray(img_np))

            vlm_hidden = extract_vlm_features_batch(
                qwen_model, qwen_processor, images_pil, instructions, device
            )  # (B, vlm_hidden_dim)

            # Bridge: project to ACT conditioning space
            vlm_embedding = bridge(vlm_hidden.unsqueeze(1).to(device, dtype=torch.float32))

            # ACT forward
            loss_dict = act_policy(state, image, actions, is_pad, vlm_embedding)

            optimizer.zero_grad()
            loss_dict["loss"].backward()
            torch.nn.utils.clip_grad_norm_(
                list(bridge.parameters()) + list(act_policy.parameters()), 1.0
            )
            optimizer.step()

            epoch_loss += loss_dict["loss"].item()
            n_batches += 1
            pbar.set_postfix(loss=f"{epoch_loss / n_batches:.4f}")

        avg_train_loss = epoch_loss / max(n_batches, 1)

        if use_wandb:
            wandb.log({
                "train/loss": avg_train_loss,
                "epoch": epoch + 1,
            }, step=epoch + 1)

        # Validate
        if (epoch + 1) % 10 == 0 or epoch == 0:
            bridge.eval()
            act_policy.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for batch in val_loader:
                    image = batch["image"].to(device)
                    state = batch["state"].to(device)
                    actions = batch["actions"].to(device)
                    is_pad = batch["is_pad"].to(device)
                    instructions = batch["instruction"]

                    images_pil = []
                    for i in range(image.shape[0]):
                        img_np = (image[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                        images_pil.append(Image.fromarray(img_np))

                    vlm_hidden = extract_vlm_features_batch(
                        qwen_model, qwen_processor, images_pil, instructions, device
                    )
                    vlm_embedding = bridge(vlm_hidden.unsqueeze(1).to(device, dtype=torch.float32))
                    loss_dict = act_policy(state, image, actions, is_pad, vlm_embedding)
                    val_loss += loss_dict["loss"].item()
                    n_val += 1

            avg_val_loss = val_loss / max(n_val, 1)
            print(f"Epoch {epoch+1} | Train={avg_train_loss:.4f} | Val={avg_val_loss:.4f}")

            if use_wandb:
                wandb.log({"val/loss": avg_val_loss}, step=epoch + 1)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    "epoch": epoch + 1,
                    "bridge_state_dict": bridge.state_dict(),
                    "act_state_dict": act_policy.state_dict(),
                    "act_config": act_config,
                    "vlm_hidden_dim": vlm_hidden_dim,
                    "val_loss": avg_val_loss,
                }, os.path.join(args.output_dir, "best.pt"))
                print(f"  -> New best (val_loss={avg_val_loss:.4f})")

        if (epoch + 1) % args.save_every == 0:
            torch.save({
                "epoch": epoch + 1,
                "bridge_state_dict": bridge.state_dict(),
                "act_state_dict": act_policy.state_dict(),
                "act_config": act_config,
                "vlm_hidden_dim": vlm_hidden_dim,
            }, os.path.join(args.output_dir, f"epoch_{epoch+1}.pt"))

    # Final save
    torch.save({
        "epoch": args.num_epochs,
        "bridge_state_dict": bridge.state_dict(),
        "act_state_dict": act_policy.state_dict(),
        "act_config": act_config,
        "vlm_hidden_dim": vlm_hidden_dim,
    }, os.path.join(args.output_dir, "final.pt"))

    print(f"\nStage 3 complete. Best val loss: {best_val_loss:.4f}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
