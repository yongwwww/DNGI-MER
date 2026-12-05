# DNGI-MER

**Dynamic Noise Reduction and Granularity-Aware Interaction Fusion for Multimodal Emotion Recognition**

Huan Zhao, Yong Wei, Zhijie Yu, KeHan Wang — College of Computer Science and Electronic Engineering, Hunan University, China

> Official repository of our ICASSP 2027 submission. This repository contains the training and evaluation code of DNGI-MER. Results below are identical to Table 1–3 of the paper.

## Overview

DNGI-MER is a unified framework for noise-robust multimodal emotion recognition (text + audio + visual). It models modality corruption at three complementary levels:

| Module | Level | Function |
|---|---|---|
| **ORE** (Original–Refined Expert) | Channel | Refines each modality with a lightweight expert; original-guided channel calibration gates the refined features before alignment. |
| **MDC** (Modality-wise Dynamic Calibration) | Modality | Aligns modalities in a shared semantic space (directional InfoNCE), builds a cross-modal consensus anchor, and converts modality–anchor consistency into sample-wise suppression scores driving a residual correction gate. |
| **ORF** (Original–Refined Fusion) | Stream | Models cross-modal and cross-granularity interactions between the original and refined streams via a Transformer encoder and pair-attention head. |

The learned suppression scores `{n_t, n_a, n_v}` provide a direct view of the model's calibration behavior.

## Results

### Main results on CMU-MOSI and CMU-MOSEI

ACC-2 and F1 are reported as "neg/non-neg / neg/pos". **Bold** = best, <u>underlined</u> = second-best.

| Model | MOSI MAE↓ | MOSI Corr | MOSI ACC-2 | MOSI F1 | MOSI ACC-7 | MOSEI MAE↓ | MOSEI Corr | MOSEI ACC-2 | MOSEI F1 | MOSEI ACC-7 |
|---|---|---|---|---|---|---|---|---|---|---|
| CubeMLP | 0.770 | 0.767 | -/85.6 | -/85.5 | 45.5 | 0.529 | 0.789 | -/86.2 | -/86.2 | 54.9 |
| PriSA | 0.714 | 0.769 | 83.4/85.2 | 83.2/85.5 | 47.3 | 0.523 | 0.772 | 82.8/85.9 | 83.2/85.9 | 54.7 |
| C-MIB | 0.728 | 0.769 | -/85.2 | -/85.2 | 48.2 | 0.539 | 0.772 | -/86.2 | -/86.2 | 53.0 |
| UniMSE | 0.691 | <u>0.809</u> | <u>85.9</u>/86.9 | <u>85.8</u>/86.4 | <u>48.7</u> | 0.523 | 0.773 | <u>85.9</u>/87.5 | <u>85.8</u>/87.5 | 54.4 |
| GLoMo | 0.718 | 0.782 | 84.1/86.7 | 83.9/86.6 | 48.3 | 0.539 | 0.771 | 83.7/86.5 | 84.0/86.4 | 55.0 |
| DTMD | 0.705 | 0.799 | 84.0/86.0 | 83.9/86.0 | 47.5 | 0.531 | 0.767 | 84.8/86.1 | 84.9/85.9 | 53.7 |
| DMD | 0.710 | 0.792 | -/86.0 | -/86.0 | 45.6 | 0.537 | 0.771 | -/86.6 | -/86.6 | 54.5 |
| MM-PEAR-CoT | <u>0.647</u> | 0.798 | -/<u>88.3</u> | -/<u>88.2</u> | 48.1 | <u>0.486</u> | <u>0.798</u> | -/<u>88.3</u> | -/<u>88.4</u> | <u>56.0</u> |
| **DNGI-MER (Ours)** | **0.510** | **0.816** | **87.0/89.2** | **87.0/89.1** | **49.3** | **0.470** | **0.801** | **86.6/88.5** | **86.2/88.5** | **56.6** |

### Module ablation (CMU-MOSI)

| ORE | MDC | ORF | ACC-2 (%) | F1 (%) |
|:---:|:---:|:---:|---|---|
| | | | 81.9/83.7 | 81.9/83.7 |
| ✓ | | | 85.2/86.8 | 85.3/86.9 |
| ✓ | ✓ | | 85.4/87.5 | 85.5/87.5 |
| ✓ | ✓ | ✓ | **87.0/89.2** | **87.0/89.1** |

### Robustness: ACC-2/F1 under Gaussian noise added at test time

| Dataset | Method | ε=5 | ε=10 | ε=20 |
|---|---|---|---|---|
| MOSI | MoMKE | 55.9/55.8 | 53.9/54.1 | 52.7/52.9 |
| MOSI | **DNGI-MER** | **68.4/67.8** | **60.8/60.2** | **53.0/53.0** |
| MOSEI | MoMKE | 71.0/69.3 | 61.2/58.4 | 59.4/55.4 |
| MOSEI | **DNGI-MER** | **74.5/73.7** | **71.2/70.5** | **66.3/63.9** |

## Training objective

The model is trained end-to-end with `L = L_task + 0.3·L_ORE + 0.05·L_align + 0.005·L_reg`, where `L_task` is MAE regression loss over sentiment scores in [-3, 3], `L_ORE` is token-wise deep supervision, `L_align` is symmetrized directional InfoNCE, and `L_reg` discourages excessive suppression. Loss weights are selected by grid search on the validation set.

## Getting started

```text
DNGI-MER/
├── main.py                     # training entry point (DNGI-MER)
├── model.py                    # DHF_MER: ORE + MDC + ORF
├── models/                     # MoE expert, feature calibration, dynamic fusion, attention
├── modules/AttentionLayer.py   # attention building blocks
├── loss/CL.py                  # multimodal contrastive (InfoNCE) loss
├── dataloader/                 # CMU-MOSI / CMU-MOSEI / IEMOCAP loading
├── config.py / utils.py        # data roots, loaders, seeding, devices
├── corruptions.py              # controlled corruption for robustness evaluation
├── evaluate_dhf.py             # clean + corrupted evaluation (Table 3)
├── dhf_ablation_experiments.py # module ablation (Table 2)
└── formal_experiments.py       # batch experiment scheduler
```

1. **Datasets.** We use the pre-extracted utterance-level features released with MoMKE/GCNet: audio `wav2vec-large-c-UTT` (512-d), text `deberta-large-4-UTT` (1024-d), visual `manet_UTT` (1024-d). Point the data root to your copy via `export DHF_DATA_ROOT=/path/to/datasets`.
2. **Install.** `pip install -r requirements.txt`
3. **Train.** `python main.py --dataset mosi --device auto` (or `--dataset mosei`)
4. **Evaluate.** `python evaluate_dhf.py --checkpoint checkpoints/<run>.pt --device auto` for clean and corrupted settings.
5. **Ablation.** `python dhf_ablation_experiments.py --datasets mosi --device cuda`

Reference hyperparameters (see `formal_experiments.py`): learning rate 1.6e-4, 160 epochs; loss weights λ1=0.3, λ2=0.05, λ3=0.005.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{zhao2027dngimer,
  title     = {Dynamic Noise Reduction and Granularity-Aware Interaction Fusion for Multimodal Emotion Recognition},
  author    = {Zhao, Huan and Wei, Yong and Yu, Zhijie and Wang, KeHan},
  booktitle = {Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2027}
}
```

## Acknowledgment

This work was supported by the National Natural Science Foundation of China under Grant 62076092.
