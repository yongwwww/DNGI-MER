"""Stable utterance-level multimodal contrastive loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MultimodalContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def _pair(self, first, second):
        first = F.normalize(first, dim=-1)
        second = F.normalize(second, dim=-1)
        logits = first @ second.transpose(0, 1) / self.temperature
        targets = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (
            F.cross_entropy(logits, targets)
            + F.cross_entropy(logits.transpose(0, 1), targets)
        )

    def forward(self, audio, text, visual):
        audio = audio.squeeze(1)
        text = text.squeeze(1)
        visual = visual.squeeze(1)
        if audio.size(0) < 2:
            return audio.new_zeros(())
        return (
            self._pair(audio, text)
            + self._pair(text, visual)
            + self._pair(audio, visual)
        ) / 3.0


# Backward-compatible name used by the original training script.
cl = MultimodalContrastiveLoss
