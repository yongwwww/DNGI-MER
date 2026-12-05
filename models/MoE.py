"""Vectorized sparse mixture-of-experts layer."""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_size: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, value):
        return self.layers(value)


class MoE(nn.Module):
    """Top-k expert routing with a differentiable load-balancing penalty."""

    def __init__(
        self,
        input_size,
        output_size,
        num_experts,
        hidden_size,
        model=MLP,
        noisy_gating=True,
        k=2,
        all_mode=False,
    ):
        super().__init__()
        if not 1 <= k <= num_experts:
            raise ValueError("k must be in [1, num_experts]")
        self.num_experts = num_experts
        self.k = k
        self.noisy_gating = noisy_gating
        self.gate = nn.Linear(input_size, num_experts, bias=False)
        self.noise = nn.Linear(input_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            model(input_size, output_size, hidden_size) for _ in range(num_experts)
        )

    def forward(self, value, loss_coef=1e-2):
        logits = self.gate(value)
        if self.training and self.noisy_gating:
            scale = torch.nn.functional.softplus(self.noise(value)) + 1e-2
            logits = logits + torch.randn_like(logits) * scale

        top_values, top_indices = logits.topk(self.k, dim=-1)
        top_weights = torch.softmax(top_values, dim=-1)
        gates = torch.zeros_like(logits).scatter(-1, top_indices, top_weights)

        expert_outputs = torch.stack([expert(value) for expert in self.experts], dim=1)
        output = (expert_outputs * gates.unsqueeze(-1)).sum(dim=1)

        importance = gates.mean(dim=0)
        target = torch.full_like(importance, 1.0 / self.num_experts)
        balance_loss = torch.mean((importance - target) ** 2) * self.num_experts
        return output, balance_loss * loss_coef
