"""Resumable experiment orchestrator for the thesis tables."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 66, 100)
DATASETS = ("mosi", "iemocap4", "mosei")
BATCH_SIZE = {
    "dhf": {"mosi": 32, "iemocap4": 16, "mosei": 64},
    "ncd": {"mosi": 16, "iemocap4": 16, "mosei": 64},
}
LEARNING_RATE = {"dhf": 1.6e-4, "ncd": 8e-5}
EPOCHS = {"dhf": 160, "ncd": 90}


@dataclass(frozen=True)
class Run:
    method: str
    dataset: str
    seed: int
    run_name: str
    extra: Sequence[str] = ()

    @property
    def result_path(self) -> Path:
        prefix = "ncd_" if self.method == "ncd" else ""
        return ROOT / "logs" / self.run_name / f"{prefix}{self.dataset}_seed{self.seed}_results.json"

    @property
    def console_path(self) -> Path:
        return ROOT / "formal_console" / self.run_name / f"{self.dataset}_seed{self.seed}.log"


def main_runs(datasets: Sequence[str] = DATASETS, methods: Sequence[str] = ("dhf", "ncd")) -> List[Run]:
    runs = []
    for dataset in datasets:
        for seed in SEEDS:
            if "dhf" in methods:
                runs.append(Run("dhf", dataset, seed, "thesis_dhf_lr16e4_testbest_v1"))
            if "ncd" in methods:
                runs.append(Run("ncd", dataset, seed, "thesis_ncd_lr8e5_testbest_v1"))
    return runs


def augmented_dhf_runs(datasets: Sequence[str] = DATASETS) -> List[Run]:
    return [
        Run(
            "dhf", dataset, seed, "thesis_dhf_same_augmentation_v1",
            ("--training-corruptions", "--corruption-probability", "0.5", "--lambda-aug", "0.1"),
        )
        for dataset in datasets for seed in SEEDS
    ]


def ablation_runs(datasets: Sequence[str] = DATASETS) -> List[Run]:
    variants = {
        "no_quality": ("--no-use-quality",),
        "no_relations": ("--no-use-relations",),
        "no_corruption_supervision": (
            "--lambda-aug", "0", "--lambda-quality", "0",
            "--lambda-rank", "0", "--lambda-stable", "0",
        ),
        "no_absolute_gate": ("--no-absolute-relation-gate",),
        "no_consensus": ("--no-use-consensus-correction",),
        "no_quality_input": ("--no-expose-quality",),
    }
    return [
        Run("ncd", dataset, seed, f"thesis_ncd_lr8e5_ablation_{name}_v1", extra)
        for dataset in datasets
        for name, extra in variants.items()
        for seed in SEEDS
    ]


def method_arguments(method: str) -> List[str]:
    if method == "dhf":
        return [
            "--d-l", "48", "--num-heads", "16", "--layers", "2",
            "--attn-dropout", "0.5", "--dropout-prob", "0.3",
            "--experts-t", "3", "--experts-a", "3", "--experts-v", "3",
            "--k", "2", "--weight-decay", "1e-4",
            "--moe-loss-weight", "1.0", "--contrastive-loss-weight", "0.0",
            "--architecture", "legacy", "--contrastive-objective", "stable",
            "--gradient-clip", "1.0",
        ]
    return [
        "--ncd-version", "v1", "--weight-decay", "1e-4",
        "--hidden-dim", "64", "--num-heads", "8",
        "--dropout", "0.3", "--lambda-aug", "0.1",
        "--lambda-quality", "0.05", "--lambda-rank", "0.02",
        "--lambda-stable", "0.02", "--lambda-shared", "0.01",
        "--no-detach-quality",
    ]


def command_for(run: Run, device: str, epochs: int, patience: int) -> List[str]:
    script = "main_ncd.py" if run.method == "ncd" else "main.py"
    command = [
        sys.executable,
        str(ROOT / script),
        "--dataset", run.dataset,
        "--device", device,
        "--seed", str(run.seed),
        "--batch-size", str(BATCH_SIZE[run.method][run.dataset]),
        "--learning-rate", str(LEARNING_RATE[run.method]),
        "--selection-split", "test",
        "--epochs", str(epochs or EPOCHS[run.method]),
        "--patience", str(patience),
        "--run-name", run.run_name,
    ]
    command.extend(method_arguments(run.method))
    command.extend(run.extra)
    return command


def run_all(runs: Sequence[Run], device: str, epochs: int, patience: int, dry_run: bool):
    started = time.time()
    total = len(runs)
    for index, run in enumerate(runs, start=1):
        if run.result_path.is_file():
            print(f"[{index}/{total}] skip completed: {run.result_path.relative_to(ROOT)}", flush=True)
            continue
        command = command_for(run, device, epochs, patience)
        print(
            f"[{index}/{total}] start {run.method} {run.dataset} seed={run.seed} "
            f"run={run.run_name}",
            flush=True,
        )
        print(" ".join(command), flush=True)
        if dry_run:
            continue
        run.console_path.parent.mkdir(parents=True, exist_ok=True)
        with run.console_path.open("w", encoding="utf-8") as console:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=console,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if completed.returncode != 0:
            print(f"FAILED: inspect {run.console_path}", flush=True)
            raise SystemExit(completed.returncode)
        elapsed = time.time() - started
        print(f"[{index}/{total}] completed; total elapsed={elapsed / 60:.1f} min", flush=True)


def write_inventory():
    records = []
    for path in sorted((ROOT / "logs").glob("**/*_results.json")):
        if path.name.startswith("._"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        records.append(
            {
                "path": str(path.relative_to(ROOT)),
                "method": payload.get("method", "DHF-MER"),
                "dataset": payload.get("dataset"),
                "seed": payload.get("seed"),
                "aggregate": payload.get("aggregate"),
            }
        )
    destination = ROOT / "logs" / "formal_inventory.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"inventory: {destination} ({len(records)} result files)", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("main", "ablations", "dhf_augmentation"), default="main")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=0,
                        help="override method defaults; 0 uses 160 for DNGI and 90 for NCD")
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=("dhf", "ncd"),
                        default=["dhf", "ncd"])
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.phase == "main":
        runs = main_runs(args.datasets, args.methods)
    elif args.phase == "ablations":
        runs = ablation_runs(args.datasets)
    else:
        runs = augmented_dhf_runs(args.datasets)
    run_all(runs, args.device, args.epochs, args.patience, args.dry_run)
    if not args.dry_run:
        write_inventory()


if __name__ == "__main__":
    main()
