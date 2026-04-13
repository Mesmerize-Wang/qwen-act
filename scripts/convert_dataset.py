"""
Convert raw drone dataset to training formats for Stage 1 (Qwen3-VL) and Stage 2 (ACT).

Input:  dataset_tools/dataset_train/<episode_id>/  (images + log.json)
Output: dataset_tools/dataset_converted/
        ├── qwen_sft_train.jsonl      # Stage 1: Qwen3-VL SFT data
        ├── qwen_sft_val.jsonl
        ├── act_train/                 # Stage 2: ACT training episodes
        │   ├── episode_0000.pkl
        │   └── ...
        ├── act_val/
        ├── act_norm_stats.pkl         # Normalization statistics
        └── metadata.json             # Dataset info

Usage:
    python scripts/convert_dataset.py \
        --src_dir dataset_tools/dataset_train \
        --dst_dir dataset_tools/dataset_converted \
        --val_ratio 0.1 \
        --qwen_plan_horizon 10 \
        --seed 42
"""

import argparse
import json
import os
import pickle
import random
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm


# ---- 4-DOF action extraction ----
# raw_logs: [x, y, z, rx, ry, rz]
# 4-DOF delta action: [dx, dy, dz, dyaw(drz)]
ACTION_INDICES = [0, 1, 2, 5]  # x, y, z, rz
STATE_DIM = 6
ACTION_DIM = 4


def compute_delta_actions(raw_logs):
    """Compute 4-DOF delta actions from 6-DOF absolute positions."""
    raw = np.array(raw_logs, dtype=np.float32)
    deltas = np.diff(raw, axis=0)  # (T-1, 6)
    actions = deltas[:, ACTION_INDICES]  # (T-1, 4): [dx, dy, dz, drz]
    return actions


def compute_states(raw_logs):
    """Extract 6-DOF states."""
    return np.array(raw_logs, dtype=np.float32)  # (T, 6)


def load_episode(episode_dir):
    """Load a single episode from disk."""
    log_path = os.path.join(episode_dir, "log.json")
    with open(log_path, "r") as f:
        log = json.load(f)

    episode_id = log["id"]
    length = log["length"]
    raw_logs = log["raw_logs"]
    instruction = log.get("instruction_unified", log.get("instruction", ""))

    image_paths = []
    for i in range(length):
        img_path = os.path.join(episode_dir, f"{i:06d}.jpg")
        if os.path.exists(img_path):
            image_paths.append(img_path)
        else:
            break

    return {
        "id": episode_id,
        "length": length,
        "raw_logs": raw_logs,
        "instruction": instruction,
        "image_paths": image_paths,
    }


# ---- Qwen3-VL SFT data generation ----

def format_state_text(state):
    """Format 6-DOF state as readable text."""
    return (
        f"x={state[0]:.1f}, y={state[1]:.1f}, z={state[2]:.1f}, "
        f"roll={state[3]:.3f}, pitch={state[4]:.3f}, yaw={state[5]:.3f}"
    )


def format_action_plan_text(future_actions):
    """
    Format coarse action plan from future delta actions.
    Aggregates future_actions into a summary of movement direction and magnitude.
    """
    if len(future_actions) == 0:
        return json.dumps({"dx": 0.0, "dy": 0.0, "dz": 0.0, "dyaw": 0.0, "steps": 0})

    agg = future_actions.sum(axis=0)  # aggregate displacement
    plan = {
        "dx": round(float(agg[0]), 2),
        "dy": round(float(agg[1]), 2),
        "dz": round(float(agg[2]), 2),
        "dyaw": round(float(agg[3]), 4),
        "steps": len(future_actions),
    }
    return json.dumps(plan)


def generate_qwen_samples(episode, plan_horizon=10, sample_stride=5):
    """
    Generate Qwen3-VL SFT samples from one episode.
    At every `sample_stride` frames, create a sample with the current image
    and a plan covering the next `plan_horizon` steps.
    """
    states = compute_states(episode["raw_logs"])
    actions = compute_delta_actions(episode["raw_logs"])  # (T-1, 4)
    instruction = episode["instruction"]
    image_paths = episode["image_paths"]
    T = len(actions)

    samples = []
    for t in range(0, T, sample_stride):
        img_path = image_paths[t]
        state = states[t]
        future_end = min(t + plan_horizon, T)
        future_actions = actions[t:future_end]

        action_plan = format_action_plan_text(future_actions)
        state_text = format_state_text(state)

        sample = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a drone flight planner. Given the current camera image, "
                        "drone state, and a navigation instruction, output a JSON action "
                        "plan with aggregated displacement (dx, dy, dz in mm, dyaw in degrees) "
                        "and step count for the immediate future."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": os.path.abspath(img_path)},
                        {
                            "type": "text",
                            "text": (
                                f"Drone state: [{state_text}]\n"
                                f"Instruction: {instruction}\n"
                                f"Plan the next {plan_horizon} steps."
                            ),
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": action_plan,
                },
            ]
        }
        samples.append(sample)

    return samples


# ---- ACT data generation ----

def generate_act_episode(episode, images_dst_dir):
    """
    Convert one episode to ACT training format.
    Copies images to a new location and returns structured data.
    """
    states = compute_states(episode["raw_logs"])  # (T, 6)
    actions = compute_delta_actions(episode["raw_logs"])  # (T-1, 4)
    T = len(actions)

    # Copy images to destination (only T frames that have actions)
    new_image_paths = []
    for i in range(T):
        src = episode["image_paths"][i]
        dst = os.path.join(images_dst_dir, f"{i:06d}.jpg")
        shutil.copy2(src, dst)
        new_image_paths.append(dst)

    return {
        "id": episode["id"],
        "instruction": episode["instruction"],
        "states": states[:T].tolist(),      # (T, 6)
        "actions": actions.tolist(),         # (T, 4) - note: T = original_length - 1
        "image_paths": new_image_paths,
        "length": T,
    }


def compute_norm_stats(all_episodes_data):
    """Compute normalization statistics for states and actions across all episodes."""
    all_states = []
    all_actions = []
    for ep in all_episodes_data:
        all_states.append(np.array(ep["states"], dtype=np.float32))
        all_actions.append(np.array(ep["actions"], dtype=np.float32))

    all_states = np.concatenate(all_states, axis=0)
    all_actions = np.concatenate(all_actions, axis=0)

    stats = {
        "state_mean": all_states.mean(axis=0).tolist(),
        "state_std": np.clip(all_states.std(axis=0), 1e-2, None).tolist(),
        "action_mean": all_actions.mean(axis=0).tolist(),
        "action_std": np.clip(all_actions.std(axis=0), 1e-2, None).tolist(),
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
    }
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", type=str, default="dataset_tools/dataset_train")
    parser.add_argument("--dst_dir", type=str, default="dataset_tools/dataset_converted")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--qwen_plan_horizon", type=int, default=10,
                        help="Number of future steps for Qwen action plan")
    parser.add_argument("--qwen_sample_stride", type=int, default=5,
                        help="Frame stride for Qwen SFT sample generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)

    # Discover episodes
    episode_dirs = sorted([
        d for d in src_dir.iterdir()
        if d.is_dir() and (d / "log.json").exists()
    ])
    print(f"Found {len(episode_dirs)} episodes")

    # Shuffle and split
    indices = list(range(len(episode_dirs)))
    random.shuffle(indices)
    n_val = max(1, int(len(indices) * args.val_ratio))
    val_indices = set(indices[:n_val])
    train_indices = set(indices[n_val:])

    # Create output dirs
    act_train_dir = dst_dir / "act_train"
    act_val_dir = dst_dir / "act_val"
    for d in [dst_dir, act_train_dir, act_val_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Process all episodes
    qwen_train_samples = []
    qwen_val_samples = []
    act_train_episodes = []
    act_val_episodes = []

    for idx, ep_dir in enumerate(tqdm(episode_dirs, desc="Converting")):
        episode = load_episode(str(ep_dir))
        if episode["length"] < 3:
            continue

        is_val = idx in val_indices

        # Qwen samples
        qwen_samples = generate_qwen_samples(
            episode,
            plan_horizon=args.qwen_plan_horizon,
            sample_stride=args.qwen_sample_stride,
        )
        if is_val:
            qwen_val_samples.extend(qwen_samples)
        else:
            qwen_train_samples.extend(qwen_samples)

        # ACT data
        split_dir = act_val_dir if is_val else act_train_dir
        ep_images_dir = split_dir / episode["id"]
        ep_images_dir.mkdir(parents=True, exist_ok=True)

        act_ep = generate_act_episode(episode, str(ep_images_dir))
        if is_val:
            act_val_episodes.append(act_ep)
        else:
            act_train_episodes.append(act_ep)

    # Save Qwen SFT data
    for name, samples in [("qwen_sft_train.jsonl", qwen_train_samples),
                           ("qwen_sft_val.jsonl", qwen_val_samples)]:
        path = dst_dir / name
        with open(path, "w") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"Saved {len(samples)} Qwen samples to {path}")

    # Save ACT episodes
    for name, episodes in [("act_train_episodes.pkl", act_train_episodes),
                            ("act_val_episodes.pkl", act_val_episodes)]:
        path = dst_dir / name
        with open(path, "wb") as f:
            pickle.dump(episodes, f)
        print(f"Saved {len(episodes)} ACT episodes to {path}")

    # Compute and save normalization stats (from training set only)
    norm_stats = compute_norm_stats(act_train_episodes)
    stats_path = dst_dir / "act_norm_stats.pkl"
    with open(stats_path, "wb") as f:
        pickle.dump(norm_stats, f)
    print(f"Saved norm stats to {stats_path}")
    print(f"  State mean: {norm_stats['state_mean']}")
    print(f"  State std:  {norm_stats['state_std']}")
    print(f"  Action mean: {norm_stats['action_mean']}")
    print(f"  Action std:  {norm_stats['action_std']}")

    # Save metadata
    metadata = {
        "total_episodes": len(episode_dirs),
        "train_episodes": len(act_train_episodes),
        "val_episodes": len(act_val_episodes),
        "qwen_train_samples": len(qwen_train_samples),
        "qwen_val_samples": len(qwen_val_samples),
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "action_indices_from_6dof": ACTION_INDICES,
        "action_description": "[dx, dy, dz, dyaw]",
        "qwen_plan_horizon": args.qwen_plan_horizon,
        "qwen_sample_stride": args.qwen_sample_stride,
    }
    with open(dst_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved. Conversion complete.")


if __name__ == "__main__":
    main()
