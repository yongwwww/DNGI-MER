"""Dynamic modality contribution weighting."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MultiModalDynamicFusion(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.aggregation = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, text, audio, visual):
        aggregate = self.aggregation(torch.cat([text, audio, visual], dim=-1))
        similarities = torch.stack(
            [F.cosine_similarity(value, aggregate, dim=-1) for value in (text, audio, visual)],
            dim=-1,
        )
        weights = torch.softmax(similarities, dim=-1)
        curved = torch.sin(weights * torch.pi)
        weights = curved / curved.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        text = text * (1.0 + weights[:, 0:1])
        audio = audio * (1.0 + weights[:, 1:2])
        visual = visual * (1.0 + weights[:, 2:3])
        return text, audio, visual, weights
