"""
Stage 2: Train Drone ACT model for 4-DOF action chunking.

Purpose: Train the low-level action policy to predict action chunks
         (dx, dy, dz, dyaw) from drone camera images and state.

Input:  ACT training data (from convert_dataset.py)
Output: ACT model checkpoints (does NOT modify original ACT code)

Usage:
    python scripts/train_stage2_act.py \
        --train_data dataset_tools/dataset_converted/act_train_episodes.pkl \
        --val_data dataset_tools/dataset_converted/act_val_episodes.pkl \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --output_dir checkpoints/stage2_act \
        --num_epochs 2000 \
        --batch_size 64 \
        --lr 1e-4 \
        --chunk_size 20 \
        --kl_weight 10
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
from torch.utils.data import DataLoader
from tqdm import tqdm

from drone_act_model import DroneACTPolicy
from drone_dataset import DroneACTDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str,
                        default="dataset_tools/dataset_converted/act_train_episodes.pkl")
    parser.add_argument("--val_data", type=str,
                        default="dataset_tools/dataset_converted/act_val_episodes.pkl")
    parser.add_argument("--norm_stats", type=str,
                        default="dataset_tools/dataset_converted/act_norm_stats.pkl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/stage2_act")
    parser.add_argument("--num_epochs", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_backbone", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dim_feedforward", type=int, default=2048)
    parser.add_argument("--nheads", type=int, default=8)
    parser.add_argument("--enc_layers", type=int, default=4)
    parser.add_argument("--dec_layers", type=int, default=7)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--kl_weight", type=float, default=10.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--wandb_project", type=str, default="qwen-act")
    parser.add_argument("--wandb_run_name", type=str, default="stage2-act")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate(policy, val_loader, device):
    policy.eval()
    total_loss = 0.0
    total_l1 = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            image = batch["image"].to(device)
            state = batch["state"].to(device)
            actions = batch["actions"].to(device)
            is_pad = batch["is_pad"].to(device)

            with torch.amp.autocast("cuda"):
                loss_dict = policy(state, image, actions, is_pad)
            total_loss += loss_dict["loss"].item()
            total_l1 += loss_dict["l1"].item()
            n_batches += 1

    return total_loss / max(n_batches, 1), total_l1 / max(n_batches, 1)


def main():
    args = parse_args()
    set_seed(args.seed)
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
    print(f"=== Stage 2: Drone ACT Training ===")
    print(f"Device: {device}")
    print(f"Output: {args.output_dir}")

    # ---- Dataset ----
    train_dataset = DroneACTDataset(
        args.train_data, args.norm_stats, chunk_size=args.chunk_size
    )
    val_dataset = DroneACTDataset(
        args.val_data, args.norm_stats, chunk_size=args.chunk_size
    )
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    persistent = args.num_workers > 0
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=persistent, prefetch_factor=2 if persistent else None,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=persistent, prefetch_factor=2 if persistent else None,
    )

    # ---- Model ----
    config = {
        "state_dim": 6,
        "action_dim": 4,
        "hidden_dim": args.hidden_dim,
        "chunk_size": args.chunk_size,
        "nheads": args.nheads,
        "enc_layers": args.enc_layers,
        "dec_layers": args.dec_layers,
        "dim_feedforward": args.dim_feedforward,
        "latent_dim": args.latent_dim,
        "kl_weight": args.kl_weight,
        "dropout": args.dropout,
        "use_vlm_conditioning": False,
    }

    policy = DroneACTPolicy(config).to(device)
    n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params / 1e6:.2f}M")


    # Save config
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # ---- Optimizer ----
    backbone_params = []
    other_params = []
    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr},
        {"params": backbone_params, "lr": args.lr_backbone},
    ], weight_decay=args.weight_decay)

    # ---- Training loop ----
    best_val_loss = float("inf")
    train_history = []
    scaler = torch.amp.GradScaler("cuda")

    print(f"\nStarting training: {args.num_epochs} epochs")
    for epoch in range(args.num_epochs):
        policy.train()
        epoch_loss = 0.0
        epoch_l1 = 0.0
        epoch_kl = 0.0
        n_batches = 0

        for batch in train_loader:
            image = batch["image"].to(device)
            state = batch["state"].to(device)
            actions = batch["actions"].to(device)
            is_pad = batch["is_pad"].to(device)

            with torch.amp.autocast("cuda"):
                loss_dict = policy(state, image, actions, is_pad)

            optimizer.zero_grad()
            scaler.scale(loss_dict["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss_dict["loss"].item()
            epoch_l1 += loss_dict["l1"].item()
            epoch_kl += loss_dict["kl"].item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        avg_l1 = epoch_l1 / n_batches
        avg_kl = epoch_kl / n_batches

        if use_wandb:
            wandb.log({
                "train/loss": avg_loss,
                "train/l1": avg_l1,
                "train/kl": avg_kl,
                "epoch": epoch + 1,
            }, step=epoch + 1)

        # Validate periodically
        if (epoch + 1) % 10 == 0 or epoch == 0:
            val_loss, val_l1 = validate(policy, val_loader, device)
            print(
                f"Epoch {epoch+1}/{args.num_epochs} | "
                f"Train loss={avg_loss:.4f} l1={avg_l1:.4f} kl={avg_kl:.4f} | "
                f"Val loss={val_loss:.4f} l1={val_l1:.4f}"
            )

            if use_wandb:
                wandb.log({
                    "val/loss": val_loss,
                    "val/l1": val_l1,
                }, step=epoch + 1)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "val_loss": val_loss,
                }, os.path.join(args.output_dir, "best.pt"))
                print(f"  -> New best model (val_loss={val_loss:.4f})")

            train_history.append({
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "train_l1": avg_l1,
                "train_kl": avg_kl,
                "val_loss": val_loss,
                "val_l1": val_l1,
            })

        # Save periodic checkpoints
        if (epoch + 1) % args.save_every == 0:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
            }, os.path.join(args.output_dir, f"epoch_{epoch+1}.pt"))

    # Save final
    torch.save({
        "epoch": args.num_epochs,
        "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
    }, os.path.join(args.output_dir, "final.pt"))

    # Save training history
    with open(os.path.join(args.output_dir, "train_history.json"), "w") as f:
        json.dump(train_history, f, indent=2)

    print(f"\nStage 2 training complete. Best val loss: {best_val_loss:.4f}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
