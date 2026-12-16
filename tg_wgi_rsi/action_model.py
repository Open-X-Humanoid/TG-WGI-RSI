"""Predict relative joint actions with a flow-matching transformer."""

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted for TG-WGI-RSI inference with native PyTorch attention and feed-forward layers.

import math

import torch
import torch.nn.functional as F
from torch import nn

from .contract import ACTION_DIM, FLOW_STEPS, HORIZON

WIDTH = 1024
DEPTH = 36
HEADS = 16
HEAD_DIM = 64


class TimestepEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.timestep_embedder = nn.Sequential()
        self.timestep_embedder.add_module("linear_1", nn.Linear(256, WIDTH))
        self.timestep_embedder.add_module("act", nn.SiLU())
        self.timestep_embedder.add_module("linear_2", nn.Linear(WIDTH, WIDTH))

    def forward(self, timesteps):
        exponent = -math.log(10000) * torch.arange(128, dtype=torch.float32, device=timesteps.device)
        phase = timesteps[:, None].float() * (exponent / 127).exp()[None, :]
        embedding = torch.cat((phase.cos(), phase.sin()), dim=-1)
        return self.timestep_embedder(embedding.to(self.timestep_embedder.linear_1.weight.dtype))


class AdaptiveLayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(WIDTH, 2 * WIDTH)
        self.norm = nn.LayerNorm(WIDTH, eps=1e-5, elementwise_affine=False)

    def forward(self, hidden, time_embedding):
        scale, shift = self.linear(F.silu(time_embedding)).chunk(2, dim=1)
        return self.norm(hidden) * (1 + scale[:, None]) + shift[:, None]


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(WIDTH, WIDTH)
        self.to_k = nn.Linear(WIDTH, WIDTH)
        self.to_v = nn.Linear(WIDTH, WIDTH)
        self.to_out = nn.Sequential(nn.Linear(WIDTH, WIDTH))

    def forward(self, hidden, context, mask):
        batch = hidden.shape[0]
        q = self.to_q(hidden).view(batch, -1, HEADS, HEAD_DIM).transpose(1, 2)
        k = self.to_k(context).view(batch, -1, HEADS, HEAD_DIM).transpose(1, 2)
        v = self.to_v(context).view(batch, -1, HEADS, HEAD_DIM).transpose(1, 2)
        if mask is not None:
            mask = mask.repeat_interleave(HEADS, dim=0, output_size=batch * HEADS).view(batch, HEADS, 1, -1)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.to_out(attended.transpose(1, 2).reshape(batch, -1, WIDTH).to(q.dtype))


class ProjectedGELU(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(WIDTH, 4 * WIDTH)

    def forward(self, hidden):
        return F.gelu(self.proj(hidden), approximate="tanh")


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = AdaptiveLayerNorm()
        self.attn1 = Attention()
        self.norm3 = nn.LayerNorm(WIDTH, eps=1e-5, elementwise_affine=False)
        self.ff = nn.Module()
        self.ff.net = nn.Sequential(ProjectedGELU(), nn.Identity(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, hidden, time_embedding, context=None, mask=None):
        query = self.norm1(hidden, time_embedding)
        hidden = self.attn1(query, query if context is None else context, mask) + hidden
        return self.ff.net(self.norm3(hidden)) + hidden


class ActionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.timestep_encoder = TimestepEncoder()
        self.transformer_blocks = nn.ModuleList(TransformerBlock() for _ in range(DEPTH))
        # Kept so the original state dict loads strictly. The sampler consumes pre-output features.
        self.proj_out_1 = nn.Linear(WIDTH, 2 * WIDTH)
        self.proj_out_2 = nn.Linear(WIDTH, 26)

    def forward(self, hidden, layers, timestep, mask):
        embedding = self.timestep_encoder(timestep)
        hidden = hidden.contiguous()
        for index, block in enumerate(self.transformer_blocks):
            if index % 2:
                hidden = block(hidden, embedding)
            else:
                hidden = block(hidden, embedding, layers[index], mask)
        return hidden


class MLP(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.layer1 = nn.Linear(inputs, WIDTH)
        self.layer2 = nn.Linear(WIDTH, outputs)

    def forward(self, value):
        return self.layer2(F.relu(self.layer1(value)))


class ActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(ACTION_DIM, WIDTH)
        self.layer2 = nn.Linear(2 * WIDTH, WIDTH)
        self.layer3 = nn.Linear(WIDTH, WIDTH)

    def forward(self, actions, timesteps):
        times = timesteps[:, None].expand(-1, HORIZON).float()
        half_dim = WIDTH // 2
        exponent = -torch.arange(half_dim, dtype=torch.float32, device=actions.device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        phase = times.unsqueeze(-1) * exponent.exp()
        embedded = self.layer1(actions)
        sinusoid = torch.cat((phase.sin(), phase.cos()), dim=-1).to(embedded.dtype)
        hidden = self.layer2(torch.cat((embedded, sinusoid), dim=-1))
        return self.layer3(hidden * hidden.sigmoid())


class ActionExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ActionTransformer()
        # State is encoded in the prompt. This layer is retained for checkpoint loading.
        self.state_encoder = MLP(ACTION_DIM, WIDTH)
        self.action_encoder = ActionEncoder()
        self.action_decoder = MLP(WIDTH, ACTION_DIM)
        self.future_tokens = nn.Embedding(32, WIDTH)
        self.position_embedding = nn.Embedding(1024, WIDTH)

    def forward(self, layers, mask, seed):
        layers = [layer.contiguous() for layer in layers]
        batch, _, _ = layers[0].shape
        device = layers[0].device
        generator = torch.Generator(device=device).manual_seed(seed)
        actions = torch.randn((batch, HORIZON, ACTION_DIM), dtype=layers[0].dtype, device=device, generator=generator)
        positions = self.position_embedding(torch.arange(HORIZON, device=device)).unsqueeze(0)
        future = self.future_tokens.weight.unsqueeze(0).expand(batch, -1, -1)
        for step in range(FLOW_STEPS):
            timestep = torch.full((batch,), int(step / FLOW_STEPS * 1000), device=device, dtype=torch.long)
            encoded = self.action_encoder(actions, timestep) + positions
            hidden = self.model(torch.cat((future, encoded), dim=1), layers, timestep, mask)
            velocity = self.action_decoder(hidden)[:, -HORIZON:]
            actions = actions + (1.0 / FLOW_STEPS) * velocity
        return actions
