# Few-Shot Object Detection with YOLOv5 Dual-Head

A production-ready implementation of Few-Shot Object Detection (FSL) for airborne objects using a modified YOLOv5m architecture with prototype-based classification.

## 📋 Overview

This repository implements a dual-head detection system capable of:
- **Standard Training**: Full supervised learning on all 4 classes (airplane, helicopter, drone, bird)
- **Meta-Learning**: Episodic N-way K-shot training on base classes only
- **Few-Shot Adaptation**: Rapid adaptation to novel classes without weight updates

## 🏗️ Architecture

```
Input Image → YOLOv5m Backbone → PANet Neck → [YOLO Head + Feature Projection → Proto Head]
```

## 🚀 Quick Start

### Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Dataset Preparation

```
data/AOD4/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### Training

```bash
# Standard training
./scripts/run_standard.sh

# FSL meta-training
./scripts/run_fsl_meta.sh

# Novel class adaptation
./scripts/run_adaptation.sh

# Generate comparison report
python scripts/compare_and_plot.py --results-dir ./results --n-runs 10
```

## 📊 Metrics

| Metric | Formula |
|--------|---------|
| mAP@0.5 | VOC-style AP at IoU=0.5 |
| mAP@0.5:0.95 | COCO mAP across thresholds |
| Drop Ratio | (mAP_std - mAP_FSL) / mAP_std × 100% |
| Stability Index | std(mAP across runs) |

## 📁 Structure

See `reproduce.md` for detailed reproduction instructions.
