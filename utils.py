"""Data split and reproducibility helpers."""

from __future__ import annotations

import random
import pickle
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import config
from dataloader.dataloader import CMUMOSIDataset, IEMOCAPDataset, iemocap_session


@dataclass
class DataSplit:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    fold: Optional[int] = None
    train_full: Optional[DataLoader] = None


@dataclass
class LoaderBundle:
    splits: List[DataSplit]
    audio_dim: int
    text_dim: int
    visual_dim: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA device is available")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested, but this PyTorch build cannot use it")
    return torch.device(requested)


def _loader(dataset, indices: Sequence[int], batch_size: int, shuffle: bool, num_workers: int):
    subset = Subset(dataset, list(indices))
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=dataset.collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _feature_roots(dataset: str, audio_feature: str, text_feature: str, video_feature: str):
    root = config.PATH_TO_FEATURES[dataset]
    paths = (root / audio_feature, root / text_feature, root / video_feature)
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Missing feature directories:\n  - " + "\n  - ".join(missing))
    return paths


def build_loaders(
    dataset: str,
    batch_size: int,
    audio_feature: str = "wav2vec-large-c-UTT",
    text_feature: str = "deberta-large-4-UTT",
    video_feature: str = "manet_UTT",
    num_workers: int = 0,
) -> LoaderBundle:
    config.validate_dataset(dataset)
    audio_root, text_root, video_root = _feature_roots(
        dataset, audio_feature, text_feature, video_feature
    )

    cache_name = "__".join(
        [dataset, audio_feature, text_feature, video_feature, "loader-v2.pkl"]
    )
    cache_path = config.CACHE_DIR / cache_name
    if cache_path.is_file():
        with cache_path.open("rb") as handle:
            data = pickle.load(handle)
    else:
        dataset_cls = IEMOCAPDataset if dataset.startswith("IEMOCAP") else CMUMOSIDataset
        data = dataset_cls(
            label_path=config.PATH_TO_LABEL[dataset],
            audio_root=audio_root,
            text_root=text_root,
            video_root=video_root,
        )
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as handle:
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

    if dataset in {"CMUMOSI", "CMUMOSEI"}:
        n_train = len(data.trainVids)
        n_val = len(data.valVids)
        splits = [
            DataSplit(
                train=_loader(data, range(0, n_train), batch_size, True, num_workers),
                validation=_loader(data, range(n_train, n_train + n_val), batch_size, False, num_workers),
                test=_loader(data, range(n_train + n_val, len(data)), batch_size, False, num_workers),
            )
        ]
    else:
        by_session = {session: [] for session in range(1, 6)}
        for index, vid in enumerate(data.vids):
            by_session[iemocap_session(vid)].append(index)
        if any(not indices for indices in by_session.values()):
            raise ValueError("IEMOCAP must contain all five sessions")

        splits = []
        for test_session in range(1, 6):
            # Keep the standard leave-one-session-out protocol. Within the four
            # training sessions, reserve every tenth dialogue for checkpoint
            # selection, then retrain on all four sessions after selecting the
            # epoch count. The held-out test session is never used for selection.
            train_indices, validation_indices, train_full_indices = [], [], []
            for session in range(1, 6):
                if session == test_session:
                    continue
                session_indices = by_session[session]
                train_full_indices.extend(session_indices)
                validation_indices.extend(session_indices[::10])
                validation_set = set(session_indices[::10])
                train_indices.extend(index for index in session_indices if index not in validation_set)
            splits.append(
                DataSplit(
                    train=_loader(data, train_indices, batch_size, True, num_workers),
                    validation=_loader(data, validation_indices, batch_size, False, num_workers),
                    test=_loader(data, by_session[test_session], batch_size, False, num_workers),
                    fold=test_session,
                    train_full=_loader(data, train_full_indices, batch_size, True, num_workers),
                )
            )

    adim, tdim, vdim = data.get_featDim()
    return LoaderBundle(splits=splits, audio_dim=adim, text_dim=tdim, visual_dim=vdim)
