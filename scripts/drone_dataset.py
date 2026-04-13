"""
PyTorch Dataset classes for drone VLA training.
- DroneQwenDataset: For Stage 1 Qwen3-VL LoRA fine-tuning
- DroneACTDataset: For Stage 2 ACT training
- DroneBridgeDataset: For Stage 3 bridge/joint training
"""

import json
import os
import pickle
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class DroneACTDataset(Dataset):
    """
    Dataset for ACT training on drone 4-DOF action prediction.
    Each sample: (image, state, action_chunk, is_pad)
    """

    def __init__(self, episodes_pkl, norm_stats_pkl, chunk_size=20,
                 image_size=(256, 256), augment=False):
        with open(episodes_pkl, "rb") as f:
            self.episodes = pickle.load(f)
        with open(norm_stats_pkl, "rb") as f:
            self.norm_stats = pickle.load(f)

        self.chunk_size = chunk_size
        self.image_size = image_size
        self.augment = augment

        self.state_mean = np.array(self.norm_stats["state_mean"], dtype=np.float32)
        self.state_std = np.array(self.norm_stats["state_std"], dtype=np.float32)
        self.action_mean = np.array(self.norm_stats["action_mean"], dtype=np.float32)
        self.action_std = np.array(self.norm_stats["action_std"], dtype=np.float32)

        # Build flat index: (episode_idx, timestep)
        self.index = []
        for ep_idx, ep in enumerate(self.episodes):
            T = ep["length"]
            for t in range(T):
                self.index.append((ep_idx, t))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ep_idx, t = self.index[idx]
        ep = self.episodes[ep_idx]
        T = ep["length"]

        # Load image
        img = Image.open(ep["image_paths"][t]).convert("RGB")
        img = img.resize(self.image_size, Image.BILINEAR)
        img = np.array(img, dtype=np.float32) / 255.0  # (H, W, 3)
        img = img.transpose(2, 0, 1)  # (3, H, W)

        # State: normalized 6-DOF
        state = np.array(ep["states"][t], dtype=np.float32)
        state = (state - self.state_mean) / self.state_std

        # Action chunk: next chunk_size actions, padded if needed
        actions = np.array(ep["actions"], dtype=np.float32)  # (T, 4)
        action_chunk = np.zeros((self.chunk_size, 4), dtype=np.float32)
        is_pad = np.ones(self.chunk_size, dtype=bool)

        actual_len = min(self.chunk_size, T - t)
        if actual_len > 0:
            action_chunk[:actual_len] = actions[t:t + actual_len]
            is_pad[:actual_len] = False

        # Normalize actions
        action_chunk = (action_chunk - self.action_mean) / self.action_std

        return {
            "image": torch.from_numpy(img),               # (3, H, W)
            "state": torch.from_numpy(state),              # (6,)
            "actions": torch.from_numpy(action_chunk),     # (chunk_size, 4)
            "is_pad": torch.from_numpy(is_pad),            # (chunk_size,)
        }


class DroneBridgeDataset(Dataset):
    """
    Dataset for Stage 3 bridge training.
    Each sample: (image, state, instruction, action_chunk, is_pad)
    """

    def __init__(self, episodes_pkl, norm_stats_pkl, chunk_size=20,
                 image_size=(256, 256)):
        with open(episodes_pkl, "rb") as f:
            self.episodes = pickle.load(f)
        with open(norm_stats_pkl, "rb") as f:
            self.norm_stats = pickle.load(f)

        self.chunk_size = chunk_size
        self.image_size = image_size

        self.state_mean = np.array(self.norm_stats["state_mean"], dtype=np.float32)
        self.state_std = np.array(self.norm_stats["state_std"], dtype=np.float32)
        self.action_mean = np.array(self.norm_stats["action_mean"], dtype=np.float32)
        self.action_std = np.array(self.norm_stats["action_std"], dtype=np.float32)

        # Build flat index
        self.index = []
        for ep_idx, ep in enumerate(self.episodes):
            T = ep["length"]
            for t in range(T):
                self.index.append((ep_idx, t))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ep_idx, t = self.index[idx]
        ep = self.episodes[ep_idx]
        T = ep["length"]

        # Load image
        img = Image.open(ep["image_paths"][t]).convert("RGB")
        img = img.resize(self.image_size, Image.BILINEAR)
        img = np.array(img, dtype=np.float32) / 255.0
        img = img.transpose(2, 0, 1)  # (3, H, W)

        # State
        state = np.array(ep["states"][t], dtype=np.float32)
        state = (state - self.state_mean) / self.state_std

        # Action chunk
        actions = np.array(ep["actions"], dtype=np.float32)
        action_chunk = np.zeros((self.chunk_size, 4), dtype=np.float32)
        is_pad = np.ones(self.chunk_size, dtype=bool)

        actual_len = min(self.chunk_size, T - t)
        if actual_len > 0:
            action_chunk[:actual_len] = actions[t:t + actual_len]
            is_pad[:actual_len] = False

        action_chunk = (action_chunk - self.action_mean) / self.action_std

        return {
            "image": torch.from_numpy(img),
            "state": torch.from_numpy(state),
            "instruction": ep["instruction"],
            "actions": torch.from_numpy(action_chunk),
            "is_pad": torch.from_numpy(is_pad),
        }
