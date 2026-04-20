# Reproduction Guide

This document provides step-by-step instructions for reproducing all experiments in the Few-Shot Object Detection project.

## Prerequisites

### Hardware Requirements
- NVIDIA GPU with 12GB+ VRAM (RTX 5070 or equivalent recommended)
- 32GB RAM minimum
- 100GB free disk space

### Software Requirements
- Python 3.9+
- PyTorch 2.0+ with CUDA support
- Linux/WSL environment recommended

## Step 1: Environment Setup

```bash
# Clone repository (if applicable)
cd /workspace

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__} with CUDA: {torch.cuda.is_available()}')"
```

## Step 2: Dataset Preparation

Download and organize the AOD4 dataset:

```bash
# Create directory structure
mkdir -p data/AOD4/{images,labels}/{train,val,test}

# Place your images and YOLO-format annotations
# Images: .jpg, .png files
# Labels: .txt files with format: <class_id> <x_center> <y_center> <width> <height>
```

Expected class mapping:
- 0: airplane
- 1: helicopter
- 2: drone
- 3: bird

## Step 3: Standard Training (Baseline)

Train the standard YOLOv5 dual-head model on all 4 classes:

```bash
# Using bash script
./scripts/run_standard.sh ./configs/standard_train.yaml

# Or directly with Python
python -m src.training.train_standard \
    --config ./configs/standard_train.yaml \
    --log-dir ./logs/standard \
    --output-dir ./checkpoints/standard \
    --seed 42 \
    --device cuda
```

**Expected Duration**: ~4-6 hours on RTX 5070

**Output**:
- `./checkpoints/standard/best_checkpoint.pt`
- `./logs/standard/tensorboard/`

## Step 4: FSL Meta-Training

Train the encoder using episodic N-way K-shot learning on base classes only (airplane, helicopter):

```bash
# Using bash script
./scripts/run_fsl_meta.sh ./configs/fsl_meta_train.yaml

# Or directly
python -m src.training.train_fsl_meta \
    --config ./configs/fsl_meta_train.yaml \
    --log-dir ./logs/fsl_meta \
    --output-dir ./checkpoints/fsl_meta \
    --seed 42 \
    --device cuda
```

**Expected Duration**: ~6-8 hours on RTX 5070

**Output**:
- `./checkpoints/fsl_meta/encoder_meta_checkpoint.pt`

## Step 5: Novel Class Adaptation

Adapt to novel classes (drone, bird) using few-shot prototypes:

```bash
# Using bash script
./scripts/run_adaptation.sh ./configs/fsl_adaptation.yaml

# Or directly
python -m src.training.adapt_novel \
    --config ./configs/fsl_adaptation.yaml \
    --log-dir ./logs/adaptation \
    --output-dir ./results \
    --seed 42
```

**Expected Duration**: <1 minute (adaptation should be <1 second per class)

**Output**:
- `./results/novel_prototypes.pt`

## Step 6: Evaluation and Comparison

Run comprehensive evaluation with multiple repetitions:

```bash
# Generate comparison tables and figures
python scripts/compare_and_plot.py \
    --results-dir ./results \
    --n-runs 10 \
    --seed 42
```

**Output**:
- `./results/tables/table_4_1_comparison.csv`
- `./results/tables/table_4_2_metrics.csv`
- `./results/tables/table_4_3_perclass.csv`
- `./results/figures/figure_4_1_pr_curves.png`
- `./results/figures/figure_4_2_saturation.png`
- `./results/figures/figure_4_3_confusion.png`
- `./results/comparison_report.md`

## Step 7: Statistical Validation

The comparison script automatically performs:
- Paired t-test between Standard and FSL results
- Wilcoxon signed-rank test (non-parametric)
- Significance testing at α=0.05 and α=0.01

Results are included in `comparison_report.md`.

## Configuration Options

### Modifying Hyperparameters

Edit YAML configs directly or use command-line overrides:

```bash
# Override learning rate
python -m src.training.train_standard --config ./configs/standard_train.yaml --opts training.lr=0.0005

# Change number of epochs
python -m src.training.train_standard --epochs 50
```

### Key Parameters to Tune

| Parameter | Default | Recommended Range |
|-----------|---------|-------------------|
| Learning rate | 0.001 | [0.0001, 0.01] |
| Batch size | 16 | [8, 32] |
| Lambda_proto | 0.5 | [0.25, 1.0] |
| Feature dim | 256 | [128, 512] |
| N-way | 2 | [2, 4] |
| K-shot | 5 | [1, 10] |

## Troubleshooting

### CUDA Out of Memory

Reduce batch size:
```bash
python -m src.training.train_standard --batch-size 8
```

### Slow Training

Enable mixed precision (already default):
```yaml
mixed_precision: true
```

Increase workers:
```bash
python -m src.training.train_standard --workers 16
```

### Non-Reproducible Results

Ensure deterministic mode:
```bash
python -m src.training.train_standard --deterministic --seed 42
```

## Expected Performance

Based on typical FSL object detection benchmarks:

| Method | mAP@0.5 | Drop Ratio |
|--------|---------|------------|
| Standard (all classes) | 75-80% | - |
| FSL 1-shot | 60-68% | 15-20% |
| FSL 5-shot | 68-74% | 5-10% |
| FSL 10-shot | 70-76% | 3-8% |

## Timeline Summary

| Step | Duration | GPU Required |
|------|----------|--------------|
| Environment setup | 10 min | No |
| Dataset preparation | Variable | No |
| Standard training | 4-6 hours | Yes |
| FSL meta-training | 6-8 hours | Yes |
| Adaptation | <1 min | Optional |
| Evaluation | 30 min | Yes |
| **Total** | **~12 hours** | **Yes** |

## Contact

For issues or questions, please check the README.md or open an issue.
