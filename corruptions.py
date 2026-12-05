"""Label-preserving feature corruptions for paired quality supervision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class CorruptionPlan:
    selected: torch.Tensor       # [batch, 3]
    weak_severity: torch.Tensor  # [batch, 3]
    strong_severity: torch.Tensor
    kind: torch.Tensor           # 0 = Gaussian, 1 = local masking


def sample_plan(batch_size: int, device: torch.device, probability: float = 0.5):
    selected = torch.rand(batch_size, 3, device=device) < probability
    empty = ~selected.any(dim=1)
    if empty.any():
        chosen = torch.randint(0, 3, (int(empty.sum()),), device=device)
        selected[empty] = False
        selected[empty, chosen] = True
    weak = torch.empty(batch_size, 3, device=device).uniform_(0.05, 0.18)
    strong = weak + torch.empty(batch_size, 3, device=device).uniform_(0.12, 0.27)
    weak = weak * selected
    strong = strong.clamp_max(0.5) * selected
    kind = torch.randint(0, 2, (batch_size, 3), device=device)
    return CorruptionPlan(selected, weak, strong, kind)


def _paired_modality_corruption(
    feature: torch.Tensor,
    utterance_mask: torch.Tensor,
    selected: torch.Tensor,
    weak_severity: torch.Tensor,
    strong_severity: torch.Tensor,
    kind: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    weak = feature.clone()
    strong = feature.clone()
    time_mask = utterance_mask.transpose(0, 1).unsqueeze(-1).bool()
    for sample in range(feature.size(1)):
        if not bool(selected[sample]):
            continue
        valid = time_mask[:, sample]
        original = feature[:, sample]
        if int(kind[sample]) == 0:
            valid_values = original[valid.expand_as(original)]
            scale = valid_values.std(unbiased=False).clamp_min(1e-3)
            noise = torch.randn_like(original) * scale
            weak[:, sample] = original + noise * weak_severity[sample]
            strong[:, sample] = original + noise * strong_severity[sample]
        else:
            random_map = torch.rand_like(original)
            weak_drop = (random_map < weak_severity[sample]) & valid.expand_as(original)
            strong_drop = (random_map < strong_severity[sample]) & valid.expand_as(original)
            weak[:, sample] = original.masked_fill(weak_drop, 0.0)
            strong[:, sample] = original.masked_fill(strong_drop, 0.0)
        weak[:, sample] *= valid.to(weak.dtype)
        strong[:, sample] *= valid.to(strong.dtype)
    return weak, strong


def paired_corruptions(audio, text, visual, utterance_mask, probability=0.5):
    batch_size = utterance_mask.size(0)
    plan = sample_plan(batch_size, utterance_mask.device, probability)
    weak_views, strong_views = [], []
    for modality, feature in enumerate((audio, text, visual)):
        weak, strong = _paired_modality_corruption(
            feature,
            utterance_mask,
            plan.selected[:, modality],
            plan.weak_severity[:, modality],
            plan.strong_severity[:, modality],
            plan.kind[:, modality],
        )
        weak_views.append(weak)
        strong_views.append(strong)
    return tuple(weak_views), tuple(strong_views), plan


def _continuous_time_mask(feature, utterance_mask, selected, severity):
    """Mask one contiguous span of valid utterances per selected conversation."""
    output = feature.clone()
    for sample in range(feature.size(1)):
        if not bool(selected[sample]):
            continue
        valid_length = int(utterance_mask[sample].sum().item())
        if valid_length <= 0:
            continue
        span = max(1, min(valid_length, int(round(valid_length * float(severity)))))
        max_start = valid_length - span
        start = int(torch.randint(max_start + 1, (1,), device=feature.device).item())
        output[start:start + span, sample] = 0.0
    return output


def fixed_corruption(
    audio,
    text,
    visual,
    utterance_mask,
    kind: str,
    severity: float,
    modality_pattern: str = "atv",
):
    """Deterministic-shape corruption used by robustness evaluation.

    Random values still follow the caller's torch seed. All three modalities are
    corrupted so that the requested severity has an unambiguous interpretation.
    """
    if kind not in {"gaussian", "mask", "temporal_mask"}:
        raise ValueError(f"Unsupported corruption: {kind}")
    if not modality_pattern or any(letter not in "atv" for letter in modality_pattern):
        raise ValueError(f"Unsupported modality pattern: {modality_pattern}")
    batch_size = utterance_mask.size(0)
    selected = torch.tensor(
        [letter in modality_pattern for letter in "atv"],
        dtype=torch.bool,
        device=utterance_mask.device,
    ).view(1, 3).expand(batch_size, -1)
    severity_tensor = torch.full(
        (batch_size, 3), float(severity), device=utterance_mask.device
    )
    kinds = torch.full(
        (batch_size, 3), 0 if kind == "gaussian" else 1,
        dtype=torch.long,
        device=utterance_mask.device,
    )
    outputs = []
    for modality, feature in enumerate((audio, text, visual)):
        if kind == "temporal_mask":
            outputs.append(
                _continuous_time_mask(
                    feature,
                    utterance_mask,
                    selected[:, modality],
                    severity,
                )
            )
            continue
        corrupted, _ = _paired_modality_corruption(
            feature,
            utterance_mask,
            selected[:, modality],
            severity_tensor[:, modality],
            severity_tensor[:, modality],
            kinds[:, modality],
        )
        outputs.append(corrupted)
    return tuple(outputs)
