"""Project paths for the repaired DHF-MER implementation."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_DIR / "datasets"
DATA_ROOT = Path(os.environ.get("DHF_DATA_ROOT", DEFAULT_DATA_ROOT)).expanduser().resolve()

DATA_DIR = {
    "CMUMOSI": DATA_ROOT / "CMUMOSI",
    "CMUMOSEI": DATA_ROOT / "CMUMOSEI",
    "IEMOCAPFour": DATA_ROOT / "IEMOCAP",
    "IEMOCAPSix": DATA_ROOT / "IEMOCAP",
}

PATH_TO_FEATURES = {name: path / "features" for name, path in DATA_DIR.items()}
PATH_TO_LABEL = {
    "CMUMOSI": DATA_DIR["CMUMOSI"] / "CMUMOSI_features_raw_2way.pkl",
    "CMUMOSEI": DATA_DIR["CMUMOSEI"] / "CMUMOSEI_features_raw_2way.pkl",
    "IEMOCAPFour": DATA_DIR["IEMOCAPFour"] / "IEMOCAP_features_raw_4way.pkl",
    "IEMOCAPSix": DATA_DIR["IEMOCAPSix"] / "IEMOCAP_features_raw_6way.pkl",
}

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
LOG_DIR = PROJECT_DIR / "logs"
CACHE_DIR = PROJECT_DIR / "cache"


def validate_dataset(dataset: str) -> None:
    """Fail early with a useful message when a dataset is incomplete."""
    if dataset not in DATA_DIR:
        raise ValueError(f"Unsupported dataset: {dataset}")

    required = [PATH_TO_LABEL[dataset], PATH_TO_FEATURES[dataset]]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(
            f"Dataset {dataset} is incomplete. Missing:\n  - {joined}\n"
            "Set DHF_DATA_ROOT if the datasets were moved."
        )
