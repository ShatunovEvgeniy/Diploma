# === FILE: src/utils/cli.py ===
"""
Command-Line Interface Utilities for Few-Shot Object Detection.

This module provides argument parsing and CLI utilities for running
different training and evaluation modes.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the FSL detection system.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description="Few-Shot Object Detection with YOLOv5 Dual-Head",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Mode selection
    mode_group = parser.add_argument_group("Mode Selection")
    mode_group.add_argument(
        "--mode",
        type=str,
        choices=["standard", "fsl_meta", "adapt", "evaluate", "compare"],
        default="standard",
        help="Operation mode: standard training, FSL meta-training, adaptation, evaluation, or comparison",
    )
    
    # Configuration
    config_group = parser.add_argument_group("Configuration")
    config_group.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to main configuration YAML file",
    )
    config_group.add_argument(
        "--augment-config",
        type=str,
        default="./configs/augmentations.yaml",
        help="Path to augmentation configuration YAML file",
    )
    config_group.add_argument(
        "--opts",
        type=str,
        nargs="+",
        default=None,
        help="Override config options (e.g., training.epochs=50)",
    )
    
    # Dataset
    data_group = parser.add_argument_group("Dataset")
    data_group.add_argument(
        "--data-root",
        type=str,
        default="./data/AOD4",
        help="Root directory of the dataset",
    )
    data_group.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "test"],
        default=None,
        help="Dataset split to use",
    )
    data_group.add_argument(
        "--classes",
        type=str,
        nargs="+",
        default=None,
        help="Classes to include (default: all classes)",
    )
    
    # Model
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint for evaluation or fine-tuning",
    )
    model_group.add_argument(
        "--backbone",
        type=str,
        default="yolov5m",
        choices=["yolov5s", "yolov5m", "yolov5l"],
        help="YOLOv5 backbone variant",
    )
    model_group.add_argument(
        "--feature-dim",
        type=int,
        default=256,
        help="Dimension of feature embeddings",
    )
    model_group.add_argument(
        "--num-classes",
        type=int,
        default=4,
        help="Number of object classes",
    )
    
    # Training
    train_group = parser.add_argument_group("Training")
    train_group.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs",
    )
    train_group.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size per GPU",
    )
    train_group.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate",
    )
    train_group.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (cuda, cpu, or cuda:N)",
    )
    train_group.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of data loading workers",
    )
    
    # FSL-specific
    fsl_group = parser.add_argument_group("Few-Shot Learning")
    fsl_group.add_argument(
        "--n-way",
        type=int,
        default=2,
        help="Number of classes per episode (N-way)",
    )
    fsl_group.add_argument(
        "--k-shot",
        type=int,
        default=5,
        help="Number of support examples per class (K-shot)",
    )
    fsl_group.add_argument(
        "--q-query",
        type=int,
        default=15,
        help="Number of query examples per class",
    )
    fsl_group.add_argument(
        "--episodes-per-epoch",
        type=int,
        default=100,
        help="Number of episodes per training epoch",
    )
    
    # Evaluation
    eval_group = parser.add_argument_group("Evaluation")
    eval_group.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for mAP calculation",
    )
    eval_group.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold for detections",
    )
    eval_group.add_argument(
        "--nms-threshold",
        type=float,
        default=0.45,
        help="NMS IoU threshold",
    )
    eval_group.add_argument(
        "--n-runs",
        type=int,
        default=10,
        help="Number of runs for statistical evaluation",
    )
    
    # Output
    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Output directory for results and checkpoints",
    )
    output_group.add_argument(
        "--log-dir",
        type=str,
        default="./logs",
        help="Directory for TensorBoard logs",
    )
    output_group.add_argument(
        "--save-freq",
        type=int,
        default=10,
        help="Checkpoint saving frequency (epochs)",
    )
    output_group.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    # Reproducibility
    repro_group = parser.add_argument_group("Reproducibility")
    repro_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    repro_group.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Enable deterministic algorithms",
    )
    
    # Miscellaneous
    misc_group = parser.add_argument_group("Miscellaneous")
    misc_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoint",
    )
    misc_group.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Path to pretrained weights",
    )
    misc_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without saving or logging (for debugging)",
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    _validate_args(args)
    
    return args


def _validate_args(args: argparse.Namespace) -> None:
    """
    Validate parsed arguments.
    
    Args:
        args: Parsed arguments
        
    Raises:
        ValueError: If arguments are invalid
    """
    # Check config file exists if specified
    if args.config is not None:
        config_path = Path(args.config)
        if not config_path.exists():
            raise ValueError(f"Config file not found: {config_path}")
    
    # Validate FSL parameters
    if args.mode in ["fsl_meta", "adapt"]:
        if args.n_way < 1:
            raise ValueError("N-way must be at least 1")
        if args.k_shot < 1:
            raise ValueError("K-shot must be at least 1")
        if args.q_query < 1:
            raise ValueError("Q-query must be at least 1")
    
    # Validate thresholds
    if not 0 <= args.iou_threshold <= 1:
        raise ValueError("IoU threshold must be between 0 and 1")
    if not 0 <= args.conf_threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    if not 0 <= args.nms_threshold <= 1:
        raise ValueError("NMS threshold must be between 0 and 1")
    
    # Validate device
    if args.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU")
            args.device = "cpu"


def get_config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Convert parsed arguments to configuration dictionary.
    
    Args:
        args: Parsed arguments
        
    Returns:
        Configuration dictionary
    """
    config = {
        "mode": args.mode,
        "seed": args.seed,
        "device": args.device,
        "deterministic": args.deterministic,
        
        "dataset": {
            "root_dir": args.data_root,
            "split": args.split,
            "classes": args.classes,
        },
        
        "model": {
            "backbone": args.backbone,
            "feature_dim": args.feature_dim,
            "num_classes": args.num_classes,
            "checkpoint": args.checkpoint,
            "pretrained": args.pretrained,
        },
        
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "num_workers": args.workers,
        },
        
        "episodic": {
            "n_way": args.n_way,
            "k_shot": args.k_shot,
            "q_query": args.q_query,
            "episodes_per_epoch": args.episodes_per_epoch,
        },
        
        "evaluation": {
            "iou_threshold": args.iou_threshold,
            "conf_threshold": args.conf_threshold,
            "nms_threshold": args.nms_threshold,
            "n_runs": args.n_runs,
        },
        
        "output": {
            "output_dir": args.output_dir,
            "log_dir": args.log_dir,
            "save_freq": args.save_freq,
            "verbose": args.verbose,
        },
        
        "misc": {
            "resume": args.resume,
            "dry_run": args.dry_run,
        },
    }
    
    return config


def print_args(args: argparse.Namespace) -> None:
    """
    Print parsed arguments in a formatted way.
    
    Args:
        args: Parsed arguments
    """
    print("\n" + "=" * 60)
    print("Configuration")
    print("=" * 60)
    
    args_dict = vars(args)
    for key, value in sorted(args_dict.items()):
        print(f"  {key}: {value}")
    
    print("=" * 60 + "\n")
