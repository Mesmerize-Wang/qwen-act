"""
VLA Inference Script - Load and run the full dual-system model.

Supports three modes:
1. Full VLA (Stage 3): Qwen3-VL + Bridge + ACT
2. ACT-only (Stage 2): ACT without VLM conditioning
3. Offline evaluation: Run on dataset episodes and compute metrics

Usage:
    # Full VLA inference on a single image
    python scripts/inference_vla.py \
        --mode vla \
        --qwen_model_path Qwen3-VL-4B-Instruct \
        --qwen_lora_path checkpoints/stage1_qwen_lora/best \
        --bridge_checkpoint checkpoints/stage3_bridge/best.pt \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --image_path test_image.jpg \
        --instruction "Move to the tree on the front side" \
        --state "[-358.9, -267.8, 300.0, -0.16, -179.7, 0.51]"

    # ACT-only inference
    python scripts/inference_vla.py \
        --mode act_only \
        --act_checkpoint checkpoints/stage2_act/best.pt \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --image_path test_image.jpg \
        --state "[-358.9, -267.8, 300.0, -0.16, -179.7, 0.51]"

    # Offline evaluation on dataset
    python scripts/inference_vla.py \
        --mode eval \
        --bridge_checkpoint checkpoints/stage3_bridge/best.pt \
        --qwen_model_path Qwen3-VL-4B-Instruct \
        --qwen_lora_path checkpoints/stage1_qwen_lora/best \
        --norm_stats dataset_tools/dataset_converted/act_norm_stats.pkl \
        --eval_data dataset_tools/dataset_converted/act_val_episodes.pkl \
        --vlm_interval 10
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["vla", "act_only", "eval"], default="vla")

    # Model paths
    parser.add_argument("--qwen_model_path", type=str, default="Qwen3-VL-4B-Instruct")
    parser.add_argument("--qwen_lora_path", type=str, default="checkpoints/stage1_qwen_lora/best")
    parser.add_argument("--act_checkpoint", type=str, default="checkpoints/stage2_act/best.pt")
    parser.add_argument("--bridge_checkpoint", type=str, default="checkpoints/stage3_bridge/best.pt")
    parser.add_argument("--norm_stats", type=str, default="dataset_tools/dataset_converted/act_norm_stats.pkl")

    # Single inference
    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--instruction", type=str, default="Move forward")
    parser.add_argument("--state", type=str, default="[0,0,300,0,-180,0]",
                        help="JSON array of 6 state values [x,y,z,rx,ry,rz]")

    # Eval mode
    parser.add_argument("--eval_data", type=str, default=None)
    parser.add_argument("--vlm_interval", type=int, default=10)
    parser.add_argument("--temporal_agg", action="store_true")
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--max_eval_episodes", type=int, default=50)
    parser.add_argument("--max_image_tokens", type=int, default=256)

    return parser.parse_args()


def load_act_only(act_checkpoint_path, device):
    """Load ACT model for standalone inference."""
    from drone_act_model import DroneACTPolicy

    ckpt = torch.load(act_checkpoint_path, map_location="cpu")
    config = ckpt["config"]
    config["use_vlm_conditioning"] = False

    policy = DroneACTPolicy(config).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    return policy, config


def load_full_vla(args, device):
    """Load full VLA model (Qwen + Bridge + ACT)."""
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
    from peft import PeftModel
    from drone_act_model import DroneACTPolicy
    from vla_model import DroneVLA

    # Load Qwen with LoRA
    print("Loading Qwen3-VL...")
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
    qwen_model = PeftModel.from_pretrained(qwen_model, args.qwen_lora_path)
    qwen_model.eval()

    qwen_processor = AutoProcessor.from_pretrained(
        args.qwen_lora_path,
        trust_remote_code=True,
        max_pixels=args.max_image_tokens * 28 * 28,
        min_pixels=56 * 56,
    )

    # Load bridge + ACT from Stage 3
    print("Loading Bridge + ACT...")
    bridge_ckpt = torch.load(args.bridge_checkpoint, map_location="cpu")
    act_config = bridge_ckpt["act_config"]
    vlm_hidden_dim = bridge_ckpt["vlm_hidden_dim"]

    act_policy = DroneACTPolicy(act_config).to(device)
    act_policy.load_state_dict(bridge_ckpt["act_state_dict"])

    vla = DroneVLA(
        qwen_model, qwen_processor, act_policy,
        vlm_hidden_dim=vlm_hidden_dim,
        act_hidden_dim=act_config["hidden_dim"],
    )
    vla.bridge.load_state_dict(bridge_ckpt["bridge_state_dict"])
    vla.bridge.to(device)
    vla.eval()

    return vla


def single_inference_act(policy, norm_stats, image_path, state_raw, device):
    """Run ACT-only inference on a single frame."""
    state_mean = torch.tensor(norm_stats["state_mean"], dtype=torch.float32, device=device)
    state_std = torch.tensor(norm_stats["state_std"], dtype=torch.float32, device=device)
    action_mean = torch.tensor(norm_stats["action_mean"], dtype=torch.float32, device=device)
    action_std = torch.tensor(norm_stats["action_std"], dtype=torch.float32, device=device)

    # Prepare inputs
    img = Image.open(image_path).convert("RGB").resize((256, 256))
    img_np = np.array(img, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

    state = torch.tensor(state_raw, dtype=torch.float32, device=device).unsqueeze(0)
    state_norm = (state - state_mean) / state_std

    with torch.no_grad():
        a_hat = policy(state_norm, img_tensor)  # (1, chunk_size, 4)

    # Denormalize
    actions = a_hat[0] * action_std + action_mean
    return actions.cpu().numpy()


def single_inference_vla(vla, norm_stats, image_path, state_raw, instruction, device):
    """Run full VLA inference on a single frame."""
    from vla_model import VLAInferenceEngine

    engine = VLAInferenceEngine(
        vla, norm_stats, vlm_interval=1, chunk_size=20,
        temporal_agg=False, device=device,
    )

    img = Image.open(image_path).convert("RGB")
    action = engine.step(img, np.array(state_raw), instruction)
    return action


def evaluate_on_dataset(args, device):
    """Evaluate model on dataset episodes."""
    with open(args.norm_stats, "rb") as f:
        norm_stats = pickle.load(f)
    with open(args.eval_data, "rb") as f:
        episodes = pickle.load(f)

    action_mean = np.array(norm_stats["action_mean"])
    action_std = np.array(norm_stats["action_std"])
    state_mean = np.array(norm_stats["state_mean"])
    state_std = np.array(norm_stats["state_std"])

    if args.mode == "vla":
        vla = load_full_vla(args, device)
        from vla_model import VLAInferenceEngine
        engine = VLAInferenceEngine(
            vla, norm_stats,
            vlm_interval=args.vlm_interval,
            chunk_size=args.chunk_size,
            temporal_agg=args.temporal_agg,
            device=device,
        )
    else:
        policy, config = load_act_only(args.act_checkpoint, device)

    episodes = episodes[:args.max_eval_episodes]
    all_l1_errors = []
    all_trajectory_errors = []

    print(f"\nEvaluating on {len(episodes)} episodes...")
    for ep_idx, ep in enumerate(episodes):
        T = ep["length"]
        actions_gt = np.array(ep["actions"])  # (T, 4)
        states = np.array(ep["states"])  # (T+1, 6)
        instruction = ep["instruction"]

        if args.mode == "vla":
            engine.reset()

        episode_preds = []
        for t in range(min(T, 100)):  # Cap at 100 steps
            img = Image.open(ep["image_paths"][t]).convert("RGB")
            state_raw = states[t]

            if args.mode == "vla":
                action = engine.step(img, state_raw, instruction)
            else:
                img_resized = img.resize((256, 256))
                img_np = np.array(img_resized, dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
                state_norm = (torch.tensor(state_raw, dtype=torch.float32) - torch.tensor(state_mean)) / torch.tensor(state_std)
                state_tensor = state_norm.unsqueeze(0).to(device)

                with torch.no_grad():
                    a_hat = policy(state_tensor, img_tensor)
                action = (a_hat[0, 0].cpu().numpy() * action_std + action_mean)

            episode_preds.append(action)

        # Compute metrics
        preds = np.array(episode_preds)  # (T', 4)
        gt = actions_gt[:len(preds)]  # (T', 4)

        l1_error = np.abs(preds - gt).mean()
        all_l1_errors.append(l1_error)

        # Trajectory error: cumulative position error
        pred_traj = np.cumsum(preds[:, :3], axis=0)
        gt_traj = np.cumsum(gt[:, :3], axis=0)
        traj_error = np.sqrt(((pred_traj - gt_traj) ** 2).sum(axis=1)).mean()
        all_trajectory_errors.append(traj_error)

        if (ep_idx + 1) % 10 == 0:
            print(f"  Episode {ep_idx+1}/{len(episodes)}: L1={l1_error:.4f}, Traj={traj_error:.2f}")

    print(f"\n=== Evaluation Results ===")
    print(f"Mean L1 Error: {np.mean(all_l1_errors):.4f} +/- {np.std(all_l1_errors):.4f}")
    print(f"Mean Trajectory Error: {np.mean(all_trajectory_errors):.2f} +/- {np.std(all_trajectory_errors):.2f}")

    results = {
        "mode": args.mode,
        "n_episodes": len(episodes),
        "mean_l1": float(np.mean(all_l1_errors)),
        "std_l1": float(np.std(all_l1_errors)),
        "mean_traj_error": float(np.mean(all_trajectory_errors)),
        "std_traj_error": float(np.std(all_trajectory_errors)),
    }

    output_path = os.path.join(os.path.dirname(args.norm_stats), "eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Add scripts dir to path for local imports
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    with open(args.norm_stats, "rb") as f:
        norm_stats = pickle.load(f)

    if args.mode == "eval":
        evaluate_on_dataset(args, device)
        return

    if args.image_path is None:
        print("Error: --image_path is required for single inference")
        return

    state_raw = json.loads(args.state)

    if args.mode == "act_only":
        print("=== ACT-Only Inference ===")
        policy, config = load_act_only(args.act_checkpoint, device)
        actions = single_inference_act(policy, norm_stats, args.image_path, state_raw, device)
        print(f"Predicted action chunk ({actions.shape[0]} steps):")
        print(f"  Format: [dx, dy, dz, dyaw]")
        for i, a in enumerate(actions):
            print(f"  Step {i:2d}: dx={a[0]:8.2f}, dy={a[1]:8.2f}, dz={a[2]:8.2f}, dyaw={a[3]:8.4f}")

    elif args.mode == "vla":
        print("=== Full VLA Inference ===")
        vla = load_full_vla(args, device)
        action = single_inference_vla(vla, norm_stats, args.image_path, state_raw, args.instruction, device)
        print(f"Instruction: {args.instruction}")
        print(f"State: {state_raw}")
        print(f"Predicted action: dx={action[0]:.2f}, dy={action[1]:.2f}, dz={action[2]:.2f}, dyaw={action[3]:.4f}")


if __name__ == "__main__":
    main()
