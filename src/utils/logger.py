# === FILE: src/utils/logger.py ===
"""
Logging Utilities for Few-Shot Object Detection.

This module provides logging setup with TensorBoard and W&B integration,
along with structured logging for training metrics and artifacts.
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch


def setup_logger(
    name: str = "fsl_detection",
    level: int = logging.INFO,
    log_dir: Optional[str] = None,
    filename: Optional[str] = None,
) -> logging.Logger:
    """
    Setup logger with console and optional file output.
    
    Args:
        name: Logger name
        level: Logging level
        log_dir: Directory to save log files
        filename: Optional filename for log file
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}.log"
        
        file_path = log_dir / filename
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class TensorBoardLogger:
    """
    TensorBoard logger for tracking training metrics and visualizations.
    
    Supports logging of:
    - Scalar metrics (loss, accuracy, mAP, etc.)
    - Images (detections, feature visualizations)
    - Histograms (weight distributions, gradients)
    - Text (configuration, results tables)
    """
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: Optional[str] = None,
    ) -> None:
        """
        Initialize TensorBoard logger.
        
        Args:
            log_dir: Base directory for logs
            experiment_name: Optional experiment name subdirectory
        """
        from torch.utils.tensorboard import SummaryWriter
        
        self.log_dir = Path(log_dir)
        if experiment_name is not None:
            self.log_dir = self.log_dir / experiment_name
        
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(str(self.log_dir))
        self.step_counters: Dict[str, int] = {}
    
    def log_scalar(
        self,
        tag: str,
        value: float,
        step: Optional[int] = None,
        mode: str = "train",
    ) -> None:
        """
        Log a scalar value.
        
        Args:
            tag: Metric name
            value: Metric value
            step: Global step (auto-incremented if None)
            mode: Mode prefix ('train', 'val', 'test')
        """
        full_tag = f"{mode}/{tag}"
        
        if step is None:
            if mode not in self.step_counters:
                self.step_counters[mode] = 0
            step = self.step_counters[mode]
            self.step_counters[mode] += 1
        
        self.writer.add_scalar(full_tag, value, step)
    
    def log_scalars(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
        mode: str = "train",
    ) -> None:
        """
        Log multiple scalar values at once.
        
        Args:
            metrics: Dictionary of metric name -> value
            step: Global step
            mode: Mode prefix
        """
        for tag, value in metrics.items():
            self.log_scalar(tag, value, step, mode)
    
    def log_image(
        self,
        tag: str,
        image: Union[np.ndarray, torch.Tensor],
        step: Optional[int] = None,
        mode: str = "train",
    ) -> None:
        """
        Log an image.
        
        Args:
            tag: Image name
            image: Image array/tensor (C, H, W) or (H, W, C)
            step: Global step
            mode: Mode prefix
        """
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        
        # Ensure CHW format
        if image.ndim == 3 and image.shape[0] in [1, 3]:
            pass  # Already CHW
        elif image.ndim == 3 and image.shape[-1] in [1, 3]:
            image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
        
        # Clip to [0, 1] range
        image = np.clip(image, 0, 1)
        
        full_tag = f"{mode}/{tag}"
        self.writer.add_image(full_tag, image, global_step=step or 0)
    
    def log_histogram(
        self,
        tag: str,
        values: Union[np.ndarray, torch.Tensor],
        step: Optional[int] = None,
        mode: str = "train",
    ) -> None:
        """
        Log histogram of values.
        
        Args:
            tag: Histogram name
            values: Values to histogram
            step: Global step
            mode: Mode prefix
        """
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        
        full_tag = f"{mode}/{tag}"
        self.writer.add_histogram(full_tag, values, global_step=step or 0)
    
    def log_text(
        self,
        tag: str,
        text: str,
        step: Optional[int] = None,
        mode: str = "train",
    ) -> None:
        """
        Log text (e.g., configuration, results table).
        
        Args:
            tag: Text name
            text: Text content
            step: Global step
            mode: Mode prefix
        """
        full_tag = f"{mode}/{tag}"
        self.writer.add_text(full_tag, text, global_step=step or 0)
    
    def log_figure(
        self,
        tag: str,
        figure,
        step: Optional[int] = None,
        mode: str = "train",
    ) -> None:
        """
        Log matplotlib figure.
        
        Args:
            tag: Figure name
            figure: Matplotlib figure object
            step: Global step
            mode: Mode prefix
        """
        full_tag = f"{mode}/{tag}"
        self.writer.add_figure(full_tag, figure, global_step=step or 0)
    
    def close(self) -> None:
        """Close the TensorBoard writer."""
        self.writer.close()


class WandBLogger:
    """
    Weights & Biases logger for experiment tracking.
    
    Provides cloud-based experiment tracking with automatic
    hyperparameter logging and artifact management.
    """
    
    def __init__(
        self,
        project: str = "fsl-object-detection",
        experiment_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        log_dir: Optional[str] = None,
        entity: Optional[str] = None,
    ) -> None:
        """
        Initialize W&B logger.
        
        Args:
            project: W&B project name
            experiment_name: Run name
            config: Configuration dictionary to log
            log_dir: Local log directory
            entity: W&B entity/team name
        """
        try:
            import wandb
        except ImportError:
            raise ImportError("wandb is required. Install with: pip install wandb")
        
        self.wandb = wandb
        
        # Initialize run
        self.run = wandb.init(
            project=project,
            name=experiment_name,
            config=config,
            dir=log_dir,
            entity=entity,
            reinit=True,
        )
        
        if config is not None:
            wandb.config.update(config)
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """
        Log metrics to W&B.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Optional step number
        """
        self.wandb.log(metrics, step=step)
    
    def log_artifact(self, file_path: str, artifact_type: str = "model") -> None:
        """
        Log file artifact to W&B.
        
        Args:
            file_path: Path to file
            artifact_type: Type of artifact
        """
        artifact = self.wandb.Artifact(
            name=f"{Path(file_path).stem}_{artifact_type}",
            type=artifact_type,
        )
        artifact.add_file(file_path)
        self.wandb.log_artifact(artifact)
    
    def finish(self) -> None:
        """Finish the W&B run."""
        self.wandb.finish()


def get_logger(
    name: str = "fsl_detection",
    use_tensorboard: bool = True,
    use_wandb: bool = False,
    log_dir: str = "./logs",
    config: Optional[Dict[str, Any]] = None,
) -> tuple:
    """
    Get configured loggers.
    
    Args:
        name: Logger name
        use_tensorboard: Whether to use TensorBoard
        use_wandb: Whether to use W&B
        log_dir: Log directory
        config: Optional config for W&B
        
    Returns:
        Tuple of (console_logger, tensorboard_logger, wandb_logger)
    """
    # Setup console/file logger
    console_logger = setup_logger(name=name, log_dir=log_dir)
    
    # Setup TensorBoard
    tb_logger = None
    if use_tensorboard:
        tb_logger = TensorBoardLogger(log_dir=log_dir, experiment_name=name)
    
    # Setup W&B
    wandb_logger = None
    if use_wandb:
        wandb_logger = WandBLogger(
            project="fsl-object-detection",
            experiment_name=name,
            config=config,
            log_dir=log_dir,
        )
    
    return console_logger, tb_logger, wandb_logger
