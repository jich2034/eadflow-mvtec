# Multi-Scale EADFlow for High-Resolution Anomaly Detection (MVTec AD 2: sheet_metal)

> **Status: Archived (Experiment Concluded)**
>
> Normalizing-flow ablations on the scratch `openimages-300` backbone are concluded here. Active development moved to the standalone, training-free pipeline in [gaussian-ad](https://github.com) (`Stage 2` channel-wise Mahalanobis + local `AvgPool`). The earlier ImageNet-1K baseline remains frozen at tag `v1.0-imagenet`.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://shields.io/badge/PyTorch%20Lightning-2.x-792EE5?logo=lightning&logoColor=white)
![GPU](https://shields.io/badge/GPU-GTX%201050%20Ti%20(4GB)-76B900?logo=nvidia&logoColor=white)

**This is a lightweight anomaly detection pipeline for ultra-high-resolution industrial images (4224 x 1056 px) based on Edge-Enhanced and Dual-Attention Normalizing Flow (EADFlow).
It runs on entry-level GPUs (4 GB VRAM) and targets fine scratch detection on MVTec AD 2 (sheet_metal) under lighting changes and positional shifts.

---

## Key Features

* **Lightweight Backbone (VGG16_GAP): Replaces fully connected layers with Global Average Pooling (GAP) and keeps weights frozen (eval mode), reducing backbone VRAM usage to approximately 0.4-0.6 GB.
* **Training Stabilization (EADFlowNeck + Bounded FlowHead): Combines frequency-domain edge enhancement (FDEAM), dual attention (FLGAttention), BatchNorm2d, and bounded affine scale transformation (exp(2.0 * tanh(s))) to suppress normalizing-flow instability.
* **Boundary Noise Removal Inference (trim=32): Splits reflect-padded images into 256 x 256 px tiles, discards the outer 32 px border, and stitches the central 192 x 192 px regions by overlap averaging.
* **Multi-Scale Hybrid Fusion: Fuses Stage 2 (128ch) (fine scratch localization) and Stage 3 (256ch) (wide-area background suppression) via additive and multiplicative terms, scoring excess anomaly energy inside a dynamic ROI.

## Pre-trained Weights & Dataset Notice

**Neither model weights nor dataset images are distributed in this repository. Switch backbone profiles via EADFLOW_BACKBONE (openimages-300 on main, or imagenet for the frozen v1.0-imagenet baseline).
* **main branch (openimages-300 scratch initialization): Uses vgg16_gap_oi300_backbone.pth, trained from random initialization on a 300-class Open Images subset (individual Open Images photos and annotations remain subject to their respective upstream licenses).
* **Frozen v1.0-imagenet tag (archive/imagenet-v1 branch): Initialized from torchvision.models.vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1) (DEFAULT, checkpoint vgg16_bn-6c64b313.pth) under the BSD 3-Clause License (pytorch/vision), with FC layers replaced by GAP and fine-tuned end-to-end on ImageNet-1K (ILSVRC2012; non-commercial research and educational use only under the ImageNet Terms of Access).

---

## Architecture Overview

![Pipeline Diagram](docs/pipeline_diagram.png)

---

## Open Images 300 Results (`test_public`)

- EADFlow Stage 2 (`c=0.5`, `affine=False`, residual `0.1`, `ep02`): `th=23.98`, regular `0.4667`, all `0.5343`.
- EADFlow Stage 2 (`c=2.0`, `lr=2e-5`, `ep01`): `th=267.12`, regular `0.5833`, all `0.6620`.
- EADFlow Stage 3 (`c=2.0`, `lr=1e-4`, `ep01`): `th=71.23`, regular `0.6500`, all `0.6227`.
- EADFlow Stage 2 (`c=2.0`, `lr=1e-4`, `ep00`): `th=967.90`, regular `0.7333`, all `0.6391`.
- Mahalanobis Stage 3 (`256x256`): `th=29.12`, regular `0.6333`, all `0.6454`.
- Mahalanobis Stage 1+2 (`192x192`): `th=27.85`, regular `0.7000`, all `0.5898`.
- PatchCore-kNN Stage 2 (L2-normalized, `bank=4096, k=3`): `th=0.0851`, regular `0.7333`, all `0.6866`.
- Mahalanobis Stage 2 (`128x128`): `th=20.51`, regular `0.8000`, all `0.7051`.
- Mahalanobis Stage 2 + `3x3` AvgPool (`128x128`): `th=19.53`, regular `0.8833`, all `0.8306`.

### Stage 2 Local Pooling & Post-Processing (`openimages-300`, Training-Free Mahalanobis)

- `1x1` (no pooling): `pixel_th=20.51`, regular Image AUROC `0.8000`, all Image AUROC `0.7051`.
- `3x3` AvgPool (`kernel_size=3, padding=1`): `pixel_th=19.53`, regular Image AUROC `0.8833`, all Image AUROC `0.8306`.
- `5x5` AvgPool (`kernel_size=5, padding=2`): `pixel_th=17.52`, regular Image AUROC `0.9000`, all Image AUROC `0.8519`.
- `7x7` AvgPool (`min_area=40`, `min_energy=0`, close `15x15`): `pixel_th=15.69`, `img_th=10049.23`, regular Image AUROC `0.9333`, all Image AUROC `0.8565`, regular F1 `0.9286`, all F1 `0.8364`, all Pixel AUROC `0.5445` (`90` masks, `4x` downsampled evaluation).
- `7x7` AvgPool (`min_area=120`, `min_energy=200`, close `31x31`): `pixel_th=15.69`, `img_th=8955.05`, regular Image AUROC `0.9500`, all Image AUROC `0.8657`, regular F1 `0.9286`, all F1 `0.8554`, all Pixel AUROC `0.5445` (`90` masks, `4x` downsampled evaluation).

### Findings

- **Best layer**: `Stage 2` (`128ch`, `64x64`) beats both `Stage 1+2` (lighting noise) and `Stage 3` (coarse maps).
- **Flow drop**: `FlowHead` grew `log|det J|` and shrank `z`, lowering scores below training-free `Stage 2` Mahalanobis.


---

## Directory Structure

```text
eadflow/
|-- README.md                       # Project overview and usage instructions
|-- .gitignore                      # Settings to exclude large files (.ckpt, .npy, data/)
|-- requirements.txt                # List of required libraries
|
|-- src/
|   |-- __init__.py
|   |-- model.py                    # Model structure definitions (VGG16_GAP, EADFlowNeck, FlowHead, ThermalGuard)
|   |
|   |-- train/
|   |   |-- __init__.py
|   |   |-- train_stage2_robust.py  # Stage 2 (128ch) Robust Training (Best: epoch=01)
|   |   `-- train_stage3_robust.py  # Stage 3 (256ch) Robust Training (Best: epoch=02)
|   |
|   `-- infer/
|       |-- __init__.py
|       |-- select_best_ckpt.py     # Comparison and selection of checkpoints by epoch
|       |-- predict.py              # Single-stage high-resolution patch inference (outputs .npy files)
|       |-- fuse_and_evaluate.py    # Multiscale fusion & AUROC/AU-PRO calculation
|       |-- eval_f1_metrics.py      # Image / Pixel F1-score & F1-max evaluation
|       `-- predict_test_private.py # Batch inference on unknown data (test_private); outputs CSV, masks, and red boxes
|
|-- tools/                          # Scripts for generating figures and charts for slides and papers
|   |-- make_pipeline_diagram.py    # Generate an overall system flowchart
|   `-- make_auroc_chart.py         # Generate a graph showing accuracy trends at each stage
|
`-- docs/                           # Images for documentation and raw data for draw.io
    |-- pipeline_diagram.png
    |-- auroc_progression.png
    |-- sample_bad_003_regular.png
    |-- eadflow_architecture.drawio
    `-- eadflow_modules_detail.drawio
```

## Quick Start (Usage)

Please **run all commands from the project root (`eadflow-mvtec/`) with the `-m` option**.

### 1. Setting Up the Environment (Installation)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Dataset Setup
Set up the MVTec AD 2 `sheet_metal` dataset with the following structure:
```text
data/mvtec_ad_2/sheet_metal/
|-- train/good/
|-- test_public/
`-- test_private/
```

### 3. Training
```bash
# Training for Stage 2 (fine-line scratch detection)
python -m src.train.train_stage2_robust

# Training for Stage 3 (wide-area background suppression)
python -m src.train.train_stage3_robust
```

### 4. Inference, Multiscale Fusion, and Evaluation
```bash
# 1. Select the best model by epoch (optional)
python -m src.infer.select_best_ckpt

# 2. Individual inference for each stage (outputs .npy files)
python -m src.infer.predict

# 3. Multiscale fusion and AUROC / AU-PRO / F1 evaluation
python -m src.infer.fuse_and_evaluate
python -m src.infer.eval_f1_metrics

# 4. Batch inference on unknown data (test_private) with CSV, masking, and red-box visualization output
python -m src.infer.predict_test_private
```

### Pre-trained Weights & Dataset Notice

Neither model weights nor dataset images are distributed in this repository; only inference results are published.

- **`main` (`openimages-300`)**: Uses `vgg16_gap_oi300_backbone.pth`, trained from random initialization (no ImageNet weights) on a 300-class Open Images subset. Upstream photo and annotation licenses apply.
- **Frozen `v1.0-imagenet` tag (`archive/imagenet-v1`)**: Initialized from `torchvision.models.vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1)` (`vgg16_bn-6c64b313.pth`, [BSD 3-Clause License](https://github.com/pytorch/vision/blob/main/LICENSE)), with FC layers replaced by GAP and fine-tuned end-to-end on ImageNet-1K (ILSVRC2012; non-commercial research and educational use only under the ImageNet Terms of Access).

## License Note

- Source code in this repository is written for this project (no dataset images or model weights are redistributed).
- MVTec AD 2 (`sheet_metal`) is used strictly for non-commercial evaluation under CC BY-NC-SA 4.0.
- `openimages-300` uses a scratch `VGG16_GAP` backbone trained on an Open Images V7 subset (annotations: CC BY 4.0; images listed as CC BY 2.0, verify individually).

## References

1. L. Heckler-Kram et al., *"The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection,"* arXiv:2503.21622, 2025.
2. J. Yu et al., *"FastFlow: Unsupervised Anomaly Detection and Localization via 2D Normalizing Flows,"* arXiv:2111.07677, 2021.
