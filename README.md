# CFAR-DETR

Core clutter-suppression modules and training configurations for **CFAR-DETR**:  
*CFAR-DETR: A Clutter-Suppressed Lightweight Detection Transformer for Small Object Detection in UAV Imagery*.

> **Release Status:** This repository currently provides the core PyTorch module implementations (`clutter_modules_v3.py`) and YAML training configurations (`configs/*.yml`) for **VisDrone2019-DET** and **UAVDT**. The complete training/evaluation codebase and pretrained model checkpoints will be released publicly upon acceptance of the manuscript.

## Repository Structure

```text
CFAR-DETR/
├── README.md
├── clutter_modules_v3.py                  # Core SACSN, SCR-HRF (S2ResidualCarrier + SCREvidenceModulator), and TM-CFAR modules
└── configs/
    ├── visdrone_rtdetr_r18_baseline.yml   # RT-DETR-R18 baseline configuration on VisDrone2019-DET
    ├── visdrone_cfar_v3_base.yml          # Stage-5 width-trimmed Base (width=256) configuration
    ├── visdrone_cfar_v3_full.yml          # Full CFAR-DETR configuration on VisDrone2019-DET
    └── uavdt_cfar_v3_full.yml             # Full CFAR-DETR cross-dataset configuration on UAVDT
```

## Core Modules (`clutter_modules_v3.py`)

- **`SACSN` (Scene-Adaptive Clutter Subspace Nulling)**: Estimates a scene-conditioned rank-8 orthonormal clutter basis via positive-diagonal reduced QR factorization from 4 × 4 pooled descriptors, suppresses spatially extended background modes inside ℝ<sup>8</sup>, and outputs parameter-free Pythagorean log-SCR maps (ρ<sub>l</sub>).
- **`S2ResidualCarrier` & `SCREvidenceModulator` (SCR-HRF)**: Cleans stride-4 (S<sub>2</sub>) features prior to lossless 2 × 2 `PixelUnshuffle` folding into P<sub>3</sub> while keeping the encoder token count fixed at 8,400, and modulates bidirectional FPN/PAN fusion using the shared log-SCR maps.
- **`TMCFAR` (Scale-Matched Trimmed-Mean Annular CFAR Calibration)**: Computes stride-matched annular ring moments (`[(13, 5), (9, 3), (5, 3)]`) with sort-free upper-tail Winsorization (δ<sub>c</sub> = 0.15) in probability-energy space to calibrate encoder logits ahead of top-300 query selection.

## Summary of Results

| Model | Params (M) | GFLOPs | VisDrone-val AP / AP<sub>50</sub> / AP<sub>S</sub> (%) | VisDrone test-dev AP / AP<sub>50</sub> / AP<sub>S</sub> (%) | UAVDT AP / AP<sub>50</sub> / AP<sub>S</sub> (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| RT-DETR-R18 (Baseline) | 20.10 | 61.2 | 27.5 / 46.7 / 19.1 | 21.2 / 38.1 / 11.8 | 16.8 / 29.7 / 11.2 |
| Base (Stage-5 `512 -> 256`) | 14.06 | 56.4 | 27.1 / 46.1 / 18.7 | 20.8 / 37.5 / 11.4 | 16.5 / 29.2 / 10.9 |
| **CFAR-DETR (Ours)** | **14.14** | **57.4** | **30.8 / 51.1 / 22.6** | **24.0 / 41.9 / 14.5** | **18.9 / 33.1 / 13.9** |

## Training Protocol

- **Framework**: PyTorch 2.1.0 + CUDA 12.1 (Python 3.10), built on the standard PyTorch RT-DETR architecture.
- **Schedule**: 350 epochs from random initialization, AdamW (lr<sub>backbone</sub> = 1.0 × 10<sup>−5</sup>, lr<sub>enc/dec</sub> = 1.0 × 10<sup>−4</sup>, weight decay 1.0 × 10<sup>−4</sup>, EMA decay 0.9999), multi-scale training over {480, 512, …, 800} for epochs 1–330 and fixed 640 × 640 for epochs 331–350.
- Full training/evaluation scripts, backbone/encoder/decoder integration files, and checkpoints will be added to this repository upon paper acceptance.
