"""
VLA (Vision-Language-Action) dual-system model.

Architecture:
    Qwen3-VL (low-freq, high-level planner)
        -> Bridge projection layer
            -> DroneACT (high-freq, low-level actor)

The bridge extracts Qwen3-VL's last hidden state for the instruction+image
and projects it to a conditioning vector for the ACT decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VLMBridge(nn.Module):
    """
    Bridge module that projects VLM hidden states to ACT conditioning space.
    Takes the pooled VLM output and projects to ACT hidden_dim.
    """

    def __init__(self, vlm_hidden_dim=2560, act_hidden_dim=256, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(vlm_hidden_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, act_hidden_dim),
            nn.LayerNorm(act_hidden_dim),
        )

    def forward(self, vlm_hidden_states):
        """
        vlm_hidden_states: (B, seq_len, vlm_hidden_dim)
        Returns: (B, act_hidden_dim)
        """
        # Mean pooling over sequence dimension
        pooled = vlm_hidden_states.mean(dim=1)  # (B, vlm_hidden_dim)
        return self.proj(pooled)  # (B, act_hidden_dim)


class DroneVLA(nn.Module):
    """
    Full VLA model combining Qwen3-VL and DroneACT.

    During Stage 3 training:
    - Qwen3-VL weights are frozen (only LoRA adapter loaded)
    - Bridge is trainable
    - ACT is fine-tuned with lower LR

    During inference:
    - Qwen3-VL runs at low frequency (e.g., every 10 steps)
    - ACT runs at high frequency (every step), conditioned on cached VLM output
    """

    def __init__(self, qwen_model, qwen_processor, act_policy,
                 vlm_hidden_dim=2560, act_hidden_dim=256):
        super().__init__()
        self.qwen_model = qwen_model
        self.qwen_processor = qwen_processor
        self.act_policy = act_policy
        self.bridge = VLMBridge(vlm_hidden_dim, act_hidden_dim)

        # Freeze Qwen
        for param in self.qwen_model.parameters():
            param.requires_grad = False

    def extract_vlm_features(self, images, instructions, device):
        """
        Extract VLM hidden state features from images and instructions.

        Args:
            images: list of PIL Images (batch)
            instructions: list of instruction strings (batch)

        Returns:
            vlm_embedding: (B, act_hidden_dim)
        """
        messages_batch = []
        for img, inst in zip(images, instructions):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": inst},
                    ],
                }
            ]
            messages_batch.append(messages)

        # Process each sample (batch processing with images is complex)
        all_hidden = []
        for messages in messages_batch:
            text = self.qwen_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.qwen_processor(
                text=[text],
                images=[messages[0]["content"][0]["image"]],
                return_tensors="pt",
                padding=True,
            ).to(device)

            with torch.no_grad():
                outputs = self.qwen_model(
                    **inputs,
                    output_hidden_states=True,
                    return_dict=True,
                )
                # Use last hidden state
                hidden = outputs.hidden_states[-1]  # (1, seq_len, hidden_dim)
                all_hidden.append(hidden.squeeze(0).mean(dim=0))  # (hidden_dim,)

        vlm_hidden = torch.stack(all_hidden, dim=0)  # (B, hidden_dim)
        vlm_embedding = self.bridge(vlm_hidden.unsqueeze(1))  # (B, act_hidden_dim)
        return vlm_embedding

    def forward(self, state, image_tensor, actions=None, is_pad=None,
                vlm_embedding=None):
        """
        Forward pass through ACT with VLM conditioning.
        vlm_embedding should be pre-computed via extract_vlm_features().
        """
        return self.act_policy(state, image_tensor, actions, is_pad, vlm_embedding)


class VLAInferenceEngine:
    """
    Inference engine for the dual-system VLA.
    Manages the different frequencies of VLM and ACT.
    """

    def __init__(self, vla_model, norm_stats, vlm_interval=10,
                 chunk_size=20, temporal_agg=True, temporal_agg_k=0.01,
                 device="cuda"):
        self.vla_model = vla_model
        self.norm_stats = norm_stats
        self.vlm_interval = vlm_interval
        self.chunk_size = chunk_size
        self.temporal_agg = temporal_agg
        self.temporal_agg_k = temporal_agg_k
        self.device = device

        self.state_mean = torch.tensor(norm_stats["state_mean"], dtype=torch.float32, device=device)
        self.state_std = torch.tensor(norm_stats["state_std"], dtype=torch.float32, device=device)
        self.action_mean = torch.tensor(norm_stats["action_mean"], dtype=torch.float32, device=device)
        self.action_std = torch.tensor(norm_stats["action_std"], dtype=torch.float32, device=device)

        # State
        self.step_count = 0
        self.cached_vlm_embedding = None

        # Temporal aggregation buffer
        if temporal_agg:
            self.action_buffer = []  # list of (B, chunk_size, action_dim) predictions

    def reset(self):
        """Reset state for a new episode."""
        self.step_count = 0
        self.cached_vlm_embedding = None
        if self.temporal_agg:
            self.action_buffer = []

    def normalize_state(self, state):
        """state: (B, 6) raw -> normalized"""
        return (state - self.state_mean) / self.state_std

    def denormalize_action(self, action):
        """action: (B, 4) normalized -> raw"""
        return action * self.action_std + self.action_mean

    @torch.no_grad()
    def step(self, image_pil, state_raw, instruction):
        """
        Single inference step.

        Args:
            image_pil: PIL Image (single frame)
            state_raw: np.array (6,) raw drone state
            instruction: str

        Returns:
            action: np.array (4,) raw delta action [dx, dy, dz, dyaw]
        """
        self.vla_model.eval()

        # Normalize state
        state = torch.tensor(state_raw, dtype=torch.float32, device=self.device).unsqueeze(0)
        state_norm = self.normalize_state(state)

        # Prepare image tensor for ACT
        import numpy as np
        from PIL import Image
        img = image_pil.resize((256, 256))
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        # Update VLM embedding at low frequency
        if self.step_count % self.vlm_interval == 0 or self.cached_vlm_embedding is None:
            self.cached_vlm_embedding = self.vla_model.extract_vlm_features(
                [image_pil], [instruction], self.device
            )

        # Run ACT
        a_hat = self.vla_model(
            state_norm, img_tensor,
            vlm_embedding=self.cached_vlm_embedding,
        )  # (1, chunk_size, 4)

        if self.temporal_agg:
            # Temporal aggregation
            self.action_buffer.append(a_hat.squeeze(0))  # (chunk_size, 4)
            # Keep only relevant predictions
            if len(self.action_buffer) > self.chunk_size:
                self.action_buffer.pop(0)

            # Weighted average of predictions for current timestep
            k = self.temporal_agg_k
            weights = []
            actions_for_now = []
            for i, pred in enumerate(self.action_buffer):
                # pred was made at step (current - len(buffer) + 1 + i)
                # The action for "now" within that prediction is at index (len(buffer) - 1 - i)
                action_idx = len(self.action_buffer) - 1 - i
                if action_idx < pred.shape[0]:
                    actions_for_now.append(pred[action_idx])
                    weights.append(np.exp(-k * action_idx))

            if actions_for_now:
                weights = torch.tensor(weights, device=self.device, dtype=torch.float32)
                weights = weights / weights.sum()
                action_norm = torch.stack(actions_for_now, dim=0)  # (N, 4)
                action_norm = (action_norm * weights.unsqueeze(-1)).sum(dim=0)  # (4,)
            else:
                action_norm = a_hat[0, 0]  # fallback
        else:
            action_norm = a_hat[0, 0]  # Take first action in chunk

        # Denormalize
        action_raw = self.denormalize_action(action_norm.unsqueeze(0)).squeeze(0)
        self.step_count += 1

        return action_raw.cpu().numpy()
