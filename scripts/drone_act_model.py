"""
Drone ACT (Action Chunking with Transformers) model.
Adapted from the original ACT for 4-DOF drone control.

Key differences from original ACT:
- state_dim=6 (drone 6-DOF state: x, y, z, roll, pitch, yaw)
- action_dim=4 (delta actions: dx, dy, dz, dyaw)
- Single camera input
- Optional VLM conditioning input for Stage 3
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision.models import resnet18


# ---- Positional Encoding ----

def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class PositionEmbeddingSine(nn.Module):
    """Sinusoidal 2D positional encoding for image features."""

    def __init__(self, num_pos_feats=128, temperature=10000, normalize=True, scale=2 * math.pi):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        mask = torch.zeros(B, H, W, dtype=torch.bool, device=x.device)
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)  # (B, 2*num_pos_feats, H, W)
        return pos


# ---- Backbone ----

class DroneBackbone(nn.Module):
    """ResNet18 backbone for drone image feature extraction."""

    def __init__(self, hidden_dim=256, pretrained=True):
        super().__init__()
        backbone = resnet18(pretrained=pretrained)
        # Remove avgpool and fc
        self.features = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.num_channels = 512
        self.input_proj = nn.Conv2d(self.num_channels, hidden_dim, kernel_size=1)
        self.pos_enc = PositionEmbeddingSine(num_pos_feats=hidden_dim // 2)

    def forward(self, x):
        """x: (B, 3, H, W) -> features: (B, hidden_dim, h, w), pos: (B, hidden_dim, h, w)"""
        feat = self.features(x)  # (B, 512, h, w)
        feat = self.input_proj(feat)  # (B, hidden_dim, h, w)
        pos = self.pos_enc(feat)  # (B, hidden_dim, h, w)
        return feat, pos


# ---- Transformer Components ----

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, pos=None, src_key_padding_mask=None):
        q = k = src if pos is None else src + pos
        src2 = self.self_attn(q, k, src, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_pos=None, memory_pos=None):
        q = k = tgt if tgt_pos is None else tgt + tgt_pos
        tgt2 = self.self_attn(q, k, tgt)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        q = tgt if tgt_pos is None else tgt + tgt_pos
        k = memory if memory_pos is None else memory + memory_pos
        tgt2 = self.cross_attn(q, k, memory)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        tgt2 = self.linear2(self.dropout(F.relu(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


# ---- Main Model ----

def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = Variable(std.data.new(std.size()).normal_())
    return mu + std * eps


class DroneACT(nn.Module):
    """
    Drone ACT model: CVAE-based action chunking transformer.

    Inputs:
        state: (B, 6)  - normalized drone state
        image: (B, 3, H, W) - drone camera image
        actions: (B, chunk_size, 4) - ground truth actions (training only)
        is_pad: (B, chunk_size) - padding mask (training only)
        vlm_embedding: (B, hidden_dim) - optional VLM conditioning (Stage 3)

    Outputs (training):
        a_hat: (B, chunk_size, 4) - predicted actions
        is_pad_hat: (B, chunk_size, 1) - predicted padding
        (mu, logvar): VAE latent distribution

    Outputs (inference):
        a_hat: (B, chunk_size, 4) - predicted action chunk
    """

    def __init__(
        self,
        state_dim=6,
        action_dim=4,
        hidden_dim=256,
        num_queries=20,     # chunk_size
        nheads=8,
        enc_layers=4,
        dec_layers=7,
        dim_feedforward=2048,
        latent_dim=32,
        dropout=0.1,
        use_vlm_conditioning=False,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.latent_dim = latent_dim
        self.use_vlm_conditioning = use_vlm_conditioning

        # Backbone
        self.backbone = DroneBackbone(hidden_dim=hidden_dim)

        # State projection
        self.state_proj = nn.Linear(state_dim, hidden_dim)

        # Query embeddings for action sequence
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # ---- VAE Encoder ----
        self.encoder_action_proj = nn.Linear(action_dim, hidden_dim)
        self.encoder_state_proj = nn.Linear(state_dim, hidden_dim)
        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)  # mu + logvar
        self.register_buffer(
            "pos_table",
            get_sinusoid_encoding_table(1 + 1 + num_queries, hidden_dim)
        )

        # VAE encoder transformer
        self.vae_encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(hidden_dim, nheads, dim_feedforward, dropout)
            for _ in range(enc_layers)
        ])
        self.vae_encoder_norm = nn.LayerNorm(hidden_dim)

        # ---- Decoder ----
        self.latent_out_proj = nn.Linear(latent_dim, hidden_dim)

        # Extra positional embeddings: [state, latent, (vlm_cond)]
        n_extra = 3 if use_vlm_conditioning else 2
        self.additional_pos_embed = nn.Embedding(n_extra, hidden_dim)

        # Decoder transformer layers
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(hidden_dim, nheads, dim_feedforward, dropout)
            for _ in range(dec_layers)
        ])
        self.decoder_norm = nn.LayerNorm(hidden_dim)

        # Encoder (for image features)
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(hidden_dim, nheads, dim_feedforward, dropout)
            for _ in range(enc_layers)
        ])
        self.encoder_norm = nn.LayerNorm(hidden_dim)

        # Output heads
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)

    def encode_vae(self, state, actions, is_pad):
        """Encode action sequence into latent space."""
        bs = state.shape[0]
        action_embed = self.encoder_action_proj(actions)  # (B, T, hidden)
        state_embed = self.encoder_state_proj(state).unsqueeze(1)  # (B, 1, hidden)
        cls_embed = self.cls_embed.weight.unsqueeze(0).expand(bs, -1, -1)  # (B, 1, hidden)

        # (B, 1+1+T, hidden) -> (1+1+T, B, hidden)
        encoder_input = torch.cat([cls_embed, state_embed, action_embed], dim=1)
        encoder_input = encoder_input.permute(1, 0, 2)

        # Padding mask
        cls_state_pad = torch.zeros(bs, 2, dtype=torch.bool, device=state.device)
        pad_mask = torch.cat([cls_state_pad, is_pad], dim=1)

        # Positional encoding
        pos = self.pos_table.clone().detach().permute(1, 0, 2)  # (seq, 1, hidden)

        # Run through encoder layers
        x = encoder_input
        for layer in self.vae_encoder_layers:
            x = layer(x, pos=pos, src_key_padding_mask=pad_mask)
        x = self.vae_encoder_norm(x)

        # Extract CLS token output
        cls_output = x[0]  # (B, hidden)
        latent_info = self.latent_proj(cls_output)
        mu = latent_info[:, :self.latent_dim]
        logvar = latent_info[:, self.latent_dim:]
        latent_sample = reparametrize(mu, logvar)
        return latent_sample, mu, logvar

    def decode(self, state, image, latent_sample, vlm_embedding=None):
        """Decode action sequence from image features + latent + state."""
        bs = state.shape[0]

        # Image features
        img_feat, img_pos = self.backbone(image)  # (B, hidden, h, w)
        h, w = img_feat.shape[-2:]

        # Flatten image features: (h*w, B, hidden)
        src = img_feat.flatten(2).permute(2, 0, 1)
        pos = img_pos.flatten(2).permute(2, 0, 1)

        # Prepend state + latent (+ vlm) to source sequence
        state_input = self.state_proj(state).unsqueeze(0)  # (1, B, hidden)
        latent_input = self.latent_out_proj(latent_sample).unsqueeze(0)  # (1, B, hidden)

        if self.use_vlm_conditioning and vlm_embedding is not None:
            vlm_input = vlm_embedding.unsqueeze(0)  # (1, B, hidden)
            extra_src = torch.cat([state_input, latent_input, vlm_input], dim=0)
        else:
            extra_src = torch.cat([state_input, latent_input], dim=0)

        extra_pos = self.additional_pos_embed.weight.unsqueeze(1).expand(-1, bs, -1)

        # Concatenate extra tokens with image features
        src = torch.cat([extra_src, src], dim=0)
        pos = torch.cat([extra_pos, pos], dim=0)

        # Encode
        memory = src
        for layer in self.encoder_layers:
            memory = layer(memory, pos=pos)
        memory = self.encoder_norm(memory)

        # Decode
        query_pos = self.query_embed.weight.unsqueeze(1).expand(-1, bs, -1)
        tgt = torch.zeros_like(query_pos)

        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, tgt_pos=query_pos, memory_pos=pos)
        tgt = self.decoder_norm(tgt)

        # Output: (num_queries, B, hidden) -> (B, num_queries, hidden)
        hs = tgt.permute(1, 0, 2)
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        return a_hat, is_pad_hat

    def forward(self, state, image, actions=None, is_pad=None, vlm_embedding=None):
        bs = state.shape[0]

        if actions is not None:
            # Training: encode actions into latent
            actions = actions[:, :self.num_queries]
            is_pad = is_pad[:, :self.num_queries]
            latent_sample, mu, logvar = self.encode_vae(state, actions, is_pad)
        else:
            # Inference: sample from prior
            mu = logvar = None
            latent_sample = torch.zeros(bs, self.latent_dim, device=state.device)

        a_hat, is_pad_hat = self.decode(state, image, latent_sample, vlm_embedding)
        return a_hat, is_pad_hat, (mu, logvar)


class DroneACTPolicy(nn.Module):
    """
    Policy wrapper for DroneACT model.
    Handles loss computation and image normalization.
    """

    def __init__(self, config):
        super().__init__()
        self.model = DroneACT(
            state_dim=config.get("state_dim", 6),
            action_dim=config.get("action_dim", 4),
            hidden_dim=config.get("hidden_dim", 256),
            num_queries=config.get("chunk_size", 20),
            nheads=config.get("nheads", 8),
            enc_layers=config.get("enc_layers", 4),
            dec_layers=config.get("dec_layers", 7),
            dim_feedforward=config.get("dim_feedforward", 2048),
            latent_dim=config.get("latent_dim", 32),
            dropout=config.get("dropout", 0.1),
            use_vlm_conditioning=config.get("use_vlm_conditioning", False),
        )
        self.kl_weight = config.get("kl_weight", 10.0)
        self.config = config

        # ImageNet normalization
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def normalize_image(self, image):
        return (image - self.img_mean) / self.img_std

    def forward(self, state, image, actions=None, is_pad=None, vlm_embedding=None):
        image = self.normalize_image(image)

        a_hat, is_pad_hat, (mu, logvar) = self.model(
            state, image, actions, is_pad, vlm_embedding
        )

        if actions is not None:
            # Compute loss
            actions_target = actions[:, :self.model.num_queries]
            is_pad_target = is_pad[:, :self.model.num_queries]

            # L1 loss on actions (ignore padded positions)
            all_l1 = F.l1_loss(actions_target, a_hat, reduction="none")
            l1 = (all_l1 * ~is_pad_target.unsqueeze(-1)).mean()

            # KL divergence
            klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            total_kld = klds.sum(1).mean(0, True)

            loss = l1 + total_kld[0] * self.kl_weight

            return {
                "loss": loss,
                "l1": l1,
                "kl": total_kld[0],
                "a_hat": a_hat,
            }
        else:
            return a_hat
