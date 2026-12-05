"""Evaluate a DNGI-MER checkpoint under noise and missing modalities."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from corruptions import fixed_corruption
from main import DATASET_NAMES, build_model, classification_metrics, move_batch, regression_metrics, valid_labels
from utils import build_loaders, resolve_device, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--severities", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


@torch.no_grad()
def evaluate_condition(model, loader, device, classification, num_labels,
                       condition="clean", severity=0.0, availability_pattern="atv",
                       corruption_pattern="atv"):
    model.eval()
    predictions, truths = [], []
    keep = torch.tensor(
        [float(letter in availability_pattern) for letter in "atv"], device=device
    )
    for batch in loader:
        batch = move_batch(batch, device)
        audio, text, visual, utterance_mask = batch[0], batch[1], batch[2], batch[7]
        if condition != "clean":
            audio, text, visual = fixed_corruption(
                audio, text, visual, utterance_mask, condition, severity,
                modality_pattern=corruption_pattern,
            )
        audio = audio * keep[0]
        text = text * keep[1]
        visual = visual * keep[2]
        _, logits, _, _, _ = model(audio, text, visual, utterance_mask)
        labels = valid_labels(batch[8], utterance_mask)
        predictions.append(
            logits.argmax(dim=-1).cpu().numpy()
            if classification else logits.squeeze(-1).cpu().numpy()
        )
        truths.append(labels.cpu().numpy())
    prediction = np.concatenate(predictions)
    truth = np.concatenate(truths)
    return (
        classification_metrics(truth, prediction, num_labels)
        if classification else regression_metrics(truth, prediction)
    )


def main():
    cli = parse_args()
    device = resolve_device(cli.device)
    seed_everything(cli.seed)
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    train_args = Namespace(**checkpoint["args"])
    dataset = DATASET_NAMES[train_args.dataset]
    classification = dataset.startswith("IEMOCAP")
    num_labels = checkpoint["num_labels"]
    bundle = build_loaders(
        dataset, train_args.batch_size, train_args.audio_feature,
        train_args.text_feature, train_args.video_feature, train_args.num_workers,
    )
    fold = int(cli.checkpoint.stem.split("_fold")[-1].split("_")[0])
    split = next((item for item in bundle.splits if (item.fold or 1) == fold), bundle.splits[0])
    model = build_model(train_args, bundle, num_labels, device)
    model.load_state_dict(checkpoint["model_state"])

    results = {"clean": evaluate_condition(model, split.test, device, classification, num_labels)}
    for corruption in ("gaussian", "mask"):
        for severity in cli.severities:
            name = f"{corruption}_{severity:g}"
            seed_everything(cli.seed)
            results[name] = evaluate_condition(
                model, split.test, device, classification, num_labels,
                condition=corruption, severity=severity,
            )
    explicit_conditions = (
        ("text_local_mask", "mask", "t"),
        ("audio_gaussian", "gaussian", "a"),
        ("visual_gaussian", "gaussian", "v"),
        ("continuous_time_mask", "temporal_mask", "atv"),
        ("two_modality_gaussian", "gaussian", "av"),
        ("three_modality_gaussian", "gaussian", "atv"),
    )
    for label, corruption, pattern in explicit_conditions:
        for severity in cli.severities:
            seed_everything(cli.seed)
            results[f"{label}_{severity:g}"] = evaluate_condition(
                model, split.test, device, classification, num_labels,
                condition=corruption, severity=severity,
                corruption_pattern=pattern,
            )
    for pattern in ("a", "t", "v", "at", "av", "tv"):
        results[f"available_{pattern}"] = evaluate_condition(
            model, split.test, device, classification, num_labels,
            availability_pattern=pattern,
        )

    report = {
        "checkpoint": str(cli.checkpoint.resolve()), "dataset": dataset,
        "fold": fold, "seed": cli.seed, "results": results,
    }
    output = cli.output or cli.checkpoint.with_name(cli.checkpoint.stem + "_robustness.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved report: {output}")


if __name__ == "__main__":
    main()
