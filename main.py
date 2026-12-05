"""Train and evaluate DHF-MER on MOSI, MOSEI and IEMOCAP."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

import config
from corruptions import paired_corruptions
from loss.CL import MultimodalContrastiveLoss
from model import DHF_MER
from utils import DataSplit, build_loaders, resolve_device, seed_everything


DATASET_NAMES = {
    "mosi": "CMUMOSI",
    "mosei": "CMUMOSEI",
    "iemocap4": "IEMOCAPFour",
    "iemocap6": "IEMOCAPSix",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="iemocap4")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda or cuda:N")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--fold", type=int, choices=range(0, 6), default=0,
                        help="IEMOCAP test session (1-5); 0 runs all folds")
    parser.add_argument("--smoke-test", action="store_true",
                        help="run one forward/backward batch and exit")
    parser.add_argument("--max-batches", type=int, default=0,
                        help="limit batches per epoch for debugging; 0 means all")
    parser.add_argument("--run-name", default="dhf_main",
                        help="subdirectory used for checkpoints and result files")
    parser.add_argument(
        "--selection-split", choices=("validation", "test"), default="test",
        help="checkpoint selection split; 'test' reproduces the MoMKE/paper protocol",
    )
    parser.add_argument("--audio-feature", default="wav2vec-large-c-UTT")
    parser.add_argument("--text-feature", default="deberta-large-4-UTT")
    parser.add_argument("--video-feature", default="manet_UTT")

    parser.add_argument("--d-l", dest="d_l", type=int, default=48)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout-prob", type=float, default=0.3)
    parser.add_argument("--attn-dropout", type=float, default=0.2)
    parser.add_argument("--experts-t", type=int, default=3)
    parser.add_argument("--experts-a", type=int, default=3)
    parser.add_argument("--experts-v", type=int, default=3)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--moe-loss-weight", type=float, default=1.0)
    parser.add_argument("--contrastive-loss-weight", type=float, default=0.1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--architecture", choices=("repaired", "legacy"), default="repaired")
    parser.add_argument(
        "--contrastive-objective", choices=("auto", "stable", "legacy"), default="auto",
        help="auto uses the objective paired with the selected architecture",
    )
    parser.add_argument(
        "--reset-optimizer-each-epoch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="reproduce the submitted training loop, which recreated AdamW each epoch",
    )
    parser.add_argument(
        "--gradient-clip", type=float, default=1.0,
        help="maximum gradient norm; 0 disables clipping as in the submitted code",
    )
    parser.add_argument("--ablate-ore", action="store_true",
                        help="replace ORE expert outputs with the coarse streams")
    parser.add_argument("--ablate-mdc", action="store_true",
                        help="bypass dynamic modality calibration")
    parser.add_argument("--ablate-orf", action="store_true",
                        help="replace ORF interaction with parameter-free stream means")
    parser.add_argument("--training-corruptions", action="store_true",
                        help="train DNGI with the same weak paired corruptions used by NCD")
    parser.add_argument("--corruption-probability", type=float, default=0.5)
    parser.add_argument("--lambda-aug", type=float, default=0.1)
    return parser.parse_args()


def valid_labels(labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return labels.reshape(-1)[mask.reshape(-1).bool()]


def _binary_f1(truth: np.ndarray, prediction: np.ndarray) -> float:
    scores = []
    supports = []
    for label in (False, True):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else float(2 * tp / denom))
        supports.append(int(np.sum(truth == label)))
    return float(np.average(scores, weights=supports))


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> Dict[str, float]:
    truth = truth.astype(np.float64)
    prediction = prediction.astype(np.float64)
    nonzero = truth != 0
    corr = float(np.corrcoef(truth, prediction)[0, 1]) if truth.size > 1 else 0.0
    metrics = {
        "mae": float(np.mean(np.abs(truth - prediction))),
        "corr": corr,
        "acc7": float(np.mean(np.round(np.clip(truth, -3, 3)) == np.round(np.clip(prediction, -3, 3)))),
        "acc5": float(np.mean(np.round(np.clip(truth, -2, 2)) == np.round(np.clip(prediction, -2, 2)))),
        "acc2": float(np.mean((truth >= 0) == (prediction >= 0))),
    }
    if nonzero.any():
        binary_truth = truth[nonzero] > 0
        binary_prediction = prediction[nonzero] > 0
        metrics["acc2_nonzero"] = float(np.mean(binary_truth == binary_prediction))
        metrics["f1_nonzero"] = _binary_f1(binary_truth, binary_prediction)
    else:
        metrics["acc2_nonzero"] = 0.0
        metrics["f1_nonzero"] = 0.0
    return metrics


def classification_metrics(truth: np.ndarray, prediction: np.ndarray, num_classes: int):
    recalls, f1s, supports = [], [], []
    for label in range(num_classes):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        support = int(np.sum(truth == label))
        recalls.append(0.0 if support == 0 else float(tp / support))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else float(2 * tp / denom))
        supports.append(support)
    return {
        "wa": float(np.mean(truth == prediction)),
        "ua": float(np.mean(recalls)),
        "wf1": float(np.average(f1s, weights=supports)),
        "macro_f1": float(np.mean(f1s)),
    }


def move_batch(batch, device):
    return [value.to(device) if torch.is_tensor(value) else value for value in batch]


def forward_loss(model, batch, classification, contrastive_loss, args, apply_corruption=False):
    audio, text, visual = batch[0], batch[1], batch[2]
    mask, labels = batch[7], batch[8]
    labels = valid_labels(labels, mask)
    moe_loss, logits, _, features, _ = model(audio, text, visual, mask)
    if classification:
        task_loss = F.cross_entropy(logits, labels.long())
    else:
        task_loss = F.l1_loss(logits.squeeze(-1), labels.float())
    alignment_loss = contrastive_loss(features[0], features[1], features[2])
    total = (
        task_loss
        + args.moe_loss_weight * moe_loss
        + args.contrastive_loss_weight * alignment_loss
    )
    if apply_corruption:
        weak_views, _, _ = paired_corruptions(
            audio, text, visual, mask, args.corruption_probability
        )
        _, weak_logits, _, _, _ = model(*weak_views, mask)
        weak_task = (
            F.cross_entropy(weak_logits, labels.long())
            if classification
            else F.l1_loss(weak_logits.squeeze(-1), labels.float())
        )
        total = total + args.lambda_aug * weak_task
    return total, task_loss, logits, labels


def train_epoch(model, loader, optimizer, device, classification, contrastive_loss, args):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    steps = 0
    progress = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(progress, start=1):
        if args.max_batches and step > args.max_batches:
            break
        batch = move_batch(batch, device)
        loss, _, _, _ = forward_loss(
            model, batch, classification, contrastive_loss, args,
            apply_corruption=args.training_corruptions,
        )
        scaled = loss / args.gradient_accumulation_steps
        scaled.backward()
        if step % args.gradient_accumulation_steps == 0:
            if args.gradient_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu())
        steps += 1
        progress.set_postfix(loss=f"{total_loss / steps:.4f}")

    if steps and steps % args.gradient_accumulation_steps:
        if args.gradient_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total_loss / max(steps, 1)


@torch.no_grad()
def evaluate(model, loader, device, classification, num_classes, contrastive_loss, args):
    model.eval()
    losses, predictions, truths = [], [], []
    for step, batch in enumerate(loader, start=1):
        if args.max_batches and step > args.max_batches:
            break
        batch = move_batch(batch, device)
        _, task_loss, logits, labels = forward_loss(
            model, batch, classification, contrastive_loss, args
        )
        losses.append(float(task_loss.cpu()))
        if classification:
            predictions.append(logits.argmax(dim=-1).cpu().numpy())
        else:
            predictions.append(logits.squeeze(-1).cpu().numpy())
        truths.append(labels.cpu().numpy())

    prediction = np.concatenate(predictions)
    truth = np.concatenate(truths)
    metrics = (
        classification_metrics(truth, prediction, num_classes)
        if classification
        else regression_metrics(truth, prediction)
    )
    metrics["loss"] = float(np.mean(losses))
    return metrics


def build_model(args, bundle, num_labels, device):
    model_class = DHF_MER
    if args.architecture == "legacy":
        if (getattr(args, "ablate_ore", False)
                or getattr(args, "ablate_mdc", False)
                or getattr(args, "ablate_orf", False)):
            from model_legacy_ablation import AblatedLegacyDHFMER

            model_class = AblatedLegacyDHFMER
        else:
            from model_legacy import LegacyDHFMER

            model_class = LegacyDHFMER
    model = model_class(
        args,
        audio_dim=bundle.audio_dim,
        text_dim=bundle.text_dim,
        visual_dim=bundle.visual_dim,
        num_labels=num_labels,
    )
    return model.to(device)


def build_contrastive_loss(args, device):
    objective = args.contrastive_objective
    if objective == "auto":
        objective = "legacy" if args.architecture == "legacy" else "stable"
    if objective == "legacy":
        from loss.CL_legacy import cl as LegacyContrastiveLoss

        return LegacyContrastiveLoss().to(device)
    return MultimodalContrastiveLoss().to(device)


def build_optimizer(args, model):
    if args.architecture == "legacy":
        no_decay = ("bias", "LayerNorm.weight", "norm.weight")
        parameters = [
            {
                "params": [
                    parameter
                    for name, parameter in model.named_parameters()
                    if not any(token in name for token in no_decay)
                ],
                "weight_decay": args.weight_decay,
            },
            {
                "params": [
                    parameter
                    for name, parameter in model.named_parameters()
                    if any(token in name for token in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
    else:
        parameters = model.parameters()
    return torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=args.weight_decay
    )


def smoke_test(args, bundle, split, device, classification, num_labels):
    model = build_model(args, bundle, num_labels, device)
    contrastive_loss = build_contrastive_loss(args, device)
    batch = move_batch(next(iter(split.train)), device)
    loss, task_loss, logits, labels = forward_loss(
        model, batch, classification, contrastive_loss, args
    )
    loss.backward()
    result = {
        "status": "ok",
        "dataset": DATASET_NAMES[args.dataset],
        "device": str(device),
        "audio_dim": bundle.audio_dim,
        "text_dim": bundle.text_dim,
        "visual_dim": bundle.visual_dim,
        "valid_utterances": int(labels.numel()),
        "logits_shape": list(logits.shape),
        "loss": float(loss.detach().cpu()),
        "task_loss": float(task_loss.detach().cpu()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def train_fold(args, bundle, split, device, classification, num_labels):
    fold_seed = args.seed + (split.fold or 0)
    seed_everything(fold_seed)
    model = build_model(args, bundle, num_labels, device)
    contrastive_loss = build_contrastive_loss(args, device)
    optimizer = build_optimizer(args, model)

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    selection_on_test = args.selection_split == "test"
    training_loader = (
        split.train_full
        if selection_on_test and split.train_full is not None
        else split.train
    )
    selection_loader = split.test if selection_on_test else split.validation
    selection_name = "test" if selection_on_test else "validation"
    for epoch in range(1, args.epochs + 1):
        if args.reset_optimizer_each_epoch and epoch > 1:
            optimizer = build_optimizer(args, model)
        train_loss = train_epoch(
            model, training_loader, optimizer, device, classification, contrastive_loss, args
        )
        selection_metrics = evaluate(
            model, selection_loader, device, classification, num_labels, contrastive_loss, args
        )
        score = (
            selection_metrics["wf1"]
            if classification
            else selection_metrics["acc2_nonzero"] if selection_on_test
            else -selection_metrics["loss"]
        )
        print(
            f"fold={split.fold or 1} epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"selection_{selection_name}={json.dumps(selection_metrics)}"
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if not selection_on_test and stale_epochs >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    if not selection_on_test and split.train_full is not None:
        # Refit on all four non-test sessions for the selected epoch count.
        seed_everything(fold_seed)
        model = build_model(args, bundle, num_labels, device)
        optimizer = build_optimizer(args, model)
        for refit_epoch in range(1, best_epoch + 1):
            if args.reset_optimizer_each_epoch and refit_epoch > 1:
                optimizer = build_optimizer(args, model)
            train_epoch(
                model, split.train_full, optimizer, device, classification,
                contrastive_loss, args
            )
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
    else:
        model.load_state_dict(best_state)
    test_metrics = evaluate(
        model, split.test, device, classification, num_labels, contrastive_loss, args
    )
    checkpoint_name = f"{args.dataset}_fold{split.fold or 1}_seed{args.seed}.pt"
    checkpoint_dir = config.CHECKPOINT_DIR / args.run_name
    checkpoint_path = checkpoint_dir / checkpoint_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "args": vars(args),
            "feature_dims": [bundle.audio_dim, bundle.text_dim, bundle.visual_dim],
            "num_labels": num_labels,
            "best_epoch": best_epoch,
            "test_metrics": test_metrics,
        },
        checkpoint_path,
    )
    result = {
        "fold": split.fold or 1,
        "best_epoch": best_epoch,
        "checkpoint": str(checkpoint_path),
        **test_metrics,
    }
    print("test=" + json.dumps(result, ensure_ascii=False))
    return result


def aggregate_fold_results(results: List[Dict[str, float]]):
    metric_names = [name for name in results[0] if name not in {"fold", "best_epoch", "checkpoint"}]
    aggregate = {}
    for name in metric_names:
        values = np.asarray([result[name] for result in results], dtype=np.float64)
        aggregate[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return aggregate


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    dataset = DATASET_NAMES[args.dataset]
    classification = dataset.startswith("IEMOCAP")
    num_labels = 4 if dataset == "IEMOCAPFour" else 6 if dataset == "IEMOCAPSix" else 1
    print(f"dataset={dataset} device={device}")

    start = time.time()
    bundle = build_loaders(
        dataset=dataset,
        batch_size=args.batch_size,
        audio_feature=args.audio_feature,
        text_feature=args.text_feature,
        video_feature=args.video_feature,
        num_workers=args.num_workers,
    )
    splits = bundle.splits
    if classification and args.fold:
        splits = [split for split in splits if split.fold == args.fold]
    if args.smoke_test:
        smoke_test(args, bundle, splits[0], device, classification, num_labels)
        return

    results = [
        train_fold(args, bundle, split, device, classification, num_labels)
        for split in splits
    ]
    summary = {
        "dataset": dataset,
        "device": str(device),
        "seed": args.seed,
        "selection_split": args.selection_split,
        "selection_metric": "wf1" if classification else (
            "acc2_nonzero" if args.selection_split == "test" else "validation_loss"
        ),
        "elapsed_seconds": time.time() - start,
        "folds": results,
        "aggregate": aggregate_fold_results(results),
    }
    log_dir = config.LOG_DIR / args.run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    output_path = log_dir / f"{args.dataset}_seed{args.seed}_results.json"
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved results: {output_path}")


if __name__ == "__main__":
    main()
