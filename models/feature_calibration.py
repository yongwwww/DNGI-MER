"""Raw-feature-guided calibration used by DHF-MER."""

from __future__ import annotations

import torch
from torch import nn


class Feature_Calibration(nn.Module):
    """Inject raw modality evidence into self- and cross-attended features."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.raw_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(3)])

    def forward(self, raw, self_feature, cross_feature_1, cross_feature_2, mask=None):
        raw_hidden = self.raw_projection(raw)
        gate = self.gate(raw_hidden)
        calibrated = []
        for norm, feature in zip(
            self.norms, (self_feature, cross_feature_1, cross_feature_2)
        ):
            value = norm(feature + gate * raw_hidden)
            if mask is not None:
                value = value * mask.unsqueeze(-1).to(value.dtype)
            calibrated.append(value)
        return tuple(calibrated)
