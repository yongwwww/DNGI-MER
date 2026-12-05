"""Conversation-level loaders for the GCNet/MoMKE pre-extracted features."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def _pool_feature(path: Path) -> np.ndarray:
    """Load one utterance feature and mean-pool frame-level arrays."""
    value = np.load(path, allow_pickle=False).squeeze()
    if value.ndim == 2:
        value = value.mean(axis=0)
    if value.ndim != 1:
        raise ValueError(f"Expected a vector or frame matrix in {path}, got {value.shape}")
    return value.astype(np.float32, copy=False)


def _feature_files(directory: Path):
    """Return real NumPy feature files, excluding macOS AppleDouble metadata."""
    return [
        path for path in sorted(directory.glob("*.npy"))
        if not path.name.startswith(".") and not path.name.startswith("._")
    ]


def _load_single_speaker_features(
    video_ids: Mapping[str, Sequence[str]], feature_root: Path
) -> Tuple[Dict[str, np.ndarray], int]:
    features: Dict[str, np.ndarray] = {}
    feature_dim = -1
    for vid in sorted(video_ids):
        for uid in video_ids[vid]:
            direct = feature_root / f"{uid}.npy"
            if direct.is_file():
                value = _pool_feature(direct)
            else:
                frame_dir = feature_root / uid
                if not frame_dir.is_dir():
                    raise FileNotFoundError(f"Feature not found for {uid}: {feature_root}")
                frames = [_pool_feature(path) for path in _feature_files(frame_dir)]
                if not frames:
                    raise FileNotFoundError(f"No feature frames found for {uid}: {frame_dir}")
                value = np.stack(frames).mean(axis=0).astype(np.float32)
            feature_dim = value.shape[-1] if feature_dim < 0 else feature_dim
            if value.shape[-1] != feature_dim:
                raise ValueError(f"Inconsistent feature dimension for {uid}: {value.shape[-1]} != {feature_dim}")
            features[uid] = value
    return features, feature_dim


def _load_iemocap_features(
    video_ids: Mapping[str, Sequence[str]],
    video_speakers: Mapping[str, Sequence[str]],
    feature_root: Path,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], int]:
    """Return separate F/M streams, matching the original GCNet protocol."""
    result: Dict[str, Dict[str, np.ndarray]] = {}
    feature_dim = -1
    for vid in sorted(video_ids):
        for uid, active_speaker in zip(video_ids[vid], video_speakers[vid]):
            direct = feature_root / f"{uid}.npy"
            directory = feature_root / uid
            matches = [path for path in (direct, directory) if path.exists()]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one feature entry for {uid}, found {len(matches)}")

            streams: Dict[str, List[np.ndarray]] = {"F": [], "M": []}
            entry = matches[0]
            if entry.is_file():
                streams[active_speaker].append(_pool_feature(entry))
            else:
                for frame in _feature_files(entry):
                    stem = frame.stem.upper()
                    if "F" in stem:
                        streams["F"].append(_pool_feature(frame))
                    elif "M" in stem:
                        streams["M"].append(_pool_feature(frame))
                    else:
                        raise ValueError(f"Cannot infer speaker from {frame}")

            non_empty = streams[active_speaker]
            if non_empty:
                feature_dim = non_empty[0].shape[-1] if feature_dim < 0 else feature_dim
            if feature_dim < 0:
                raise ValueError(f"Could not infer feature dimension from {entry}")

            pooled: Dict[str, np.ndarray] = {}
            for speaker, values in streams.items():
                if values:
                    value = np.stack(values).mean(axis=0).astype(np.float32)
                    if value.shape[-1] != feature_dim:
                        raise ValueError(f"Inconsistent feature dimension for {uid}: {value.shape[-1]} != {feature_dim}")
                    pooled[speaker] = value
                else:
                    pooled[speaker] = np.zeros(feature_dim, dtype=np.float32)
            result[uid] = pooled
    return result, feature_dim


class ConversationDataset(Dataset):
    """Common tensor layout used by DHF-MER."""

    classification = False

    def __len__(self) -> int:
        return len(self.vids)

    def get_featDim(self) -> Tuple[int, int, int]:
        return self.adim, self.tdim, self.vdim

    def __getitem__(self, index: int):
        vid = self.vids[index]
        label_dtype = torch.long if self.classification else torch.float32
        return (
            torch.as_tensor(self.audio_host[vid], dtype=torch.float32),
            torch.as_tensor(self.text_host[vid], dtype=torch.float32),
            torch.as_tensor(self.visual_host[vid], dtype=torch.float32),
            torch.as_tensor(self.audio_guest[vid], dtype=torch.float32),
            torch.as_tensor(self.text_guest[vid], dtype=torch.float32),
            torch.as_tensor(self.visual_guest[vid], dtype=torch.float32),
            torch.as_tensor(self.speakers[vid], dtype=torch.float32),
            torch.ones(len(self.labels[vid]), dtype=torch.float32),
            torch.as_tensor(self.labels[vid], dtype=label_dtype),
            vid,
        )

    @staticmethod
    def collate_fn(items):
        columns = list(zip(*items))
        padded = [pad_sequence(list(columns[i])) for i in range(6)]
        padded.extend(pad_sequence(list(columns[i]), batch_first=True) for i in range(6, 9))
        padded.append(list(columns[9]))
        return padded


class CMUMOSIDataset(ConversationDataset):
    def __init__(self, label_path, audio_root, text_root, video_root):
        with Path(label_path).open("rb") as handle:
            (
                video_ids,
                video_labels,
                _video_speakers,
                _video_sentences,
                self.trainVids,
                self.valVids,
                self.testVids,
            ) = pickle.load(handle, encoding="latin1")

        audio, self.adim = _load_single_speaker_features(video_ids, Path(audio_root))
        text, self.tdim = _load_single_speaker_features(video_ids, Path(text_root))
        visual, self.vdim = _load_single_speaker_features(video_ids, Path(video_root))

        self.vids = sorted(self.trainVids) + sorted(self.valVids) + sorted(self.testVids)
        self.audio_host, self.text_host, self.visual_host = {}, {}, {}
        self.audio_guest, self.text_guest, self.visual_guest = {}, {}, {}
        self.labels, self.speakers = {}, {}
        for vid in self.vids:
            uids = video_ids[vid]
            self.audio_host[vid] = np.stack([audio[uid] for uid in uids])
            self.text_host[vid] = np.stack([text[uid] for uid in uids])
            self.visual_host[vid] = np.stack([visual[uid] for uid in uids])
            self.audio_guest[vid] = np.zeros_like(self.audio_host[vid])
            self.text_guest[vid] = np.zeros_like(self.text_host[vid])
            self.visual_guest[vid] = np.zeros_like(self.visual_host[vid])
            self.labels[vid] = np.asarray(video_labels[vid], dtype=np.float32)
            self.speakers[vid] = np.zeros(len(uids), dtype=np.float32)


class IEMOCAPDataset(ConversationDataset):
    classification = True

    def __init__(self, label_path, audio_root, text_root, video_root):
        with Path(label_path).open("rb") as handle:
            (
                video_ids,
                video_labels,
                video_speakers,
                _video_sentences,
                train_vids,
                test_vids,
            ) = pickle.load(handle, encoding="latin1")

        audio, self.adim = _load_iemocap_features(video_ids, video_speakers, Path(audio_root))
        text, self.tdim = _load_iemocap_features(video_ids, video_speakers, Path(text_root))
        visual, self.vdim = _load_iemocap_features(video_ids, video_speakers, Path(video_root))

        self.vids = sorted(train_vids | test_vids)
        self.audio_host, self.text_host, self.visual_host = {}, {}, {}
        self.audio_guest, self.text_guest, self.visual_guest = {}, {}, {}
        self.labels, self.speakers = {}, {}
        speaker_map = {"F": 0.0, "M": 1.0}
        for vid in self.vids:
            uids = video_ids[vid]
            self.audio_host[vid] = np.stack([audio[uid]["F"] for uid in uids])
            self.text_host[vid] = np.stack([text[uid]["F"] for uid in uids])
            self.visual_host[vid] = np.stack([visual[uid]["F"] for uid in uids])
            self.audio_guest[vid] = np.stack([audio[uid]["M"] for uid in uids])
            self.text_guest[vid] = np.stack([text[uid]["M"] for uid in uids])
            self.visual_guest[vid] = np.stack([visual[uid]["M"] for uid in uids])
            self.labels[vid] = np.asarray(video_labels[vid], dtype=np.int64)
            self.speakers[vid] = np.asarray([speaker_map[s] for s in video_speakers[vid]], dtype=np.float32)


def iemocap_session(vid: str) -> int:
    if not vid.startswith("Ses") or len(vid) < 5 or not vid[3:5].isdigit():
        raise ValueError(f"Unexpected IEMOCAP dialogue id: {vid}")
    return int(vid[3:5])
