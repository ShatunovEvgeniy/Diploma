# === FILE: src/training/train_standard.py ===
"""
Standard Training Script for YOLOv5 Dual-Head.

This module implements classical supervised training on all classes
with standard YOLO losses (objectness, classification, box regression).
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.dataset import AOD4Dataset
from src.data.augmentations import AugmentationPipeline
from src.models.yolov5_dual_head import YOLOv5DualHead
from src.models.losses import CombinedLossStandard
from src.utils.config import load_config
from src.utils.logger import setup_logger, TensorBoardLogger
from src.utils.seed import set_seed


class StandardTrainer:
    """
    Trainer for standard YOLOv5 dual-head model.
    
    Implements training loop with:
    - Mixed precision support
    - Cosine annealing learning rate schedule
    - Early stopping based on mAP
    - Checkpoint saving
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
    ) -> None:
        """
        Initialize the trainer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Setup device
        self.device = config.get("device", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = "cpu"
        
        # Setup logging
        log_dir = config.get("logging", {}).get("checkpoint_dir", "./checkpoints/standard")
        self.logger = setup_logger(name="standard_train", log_dir=log_dir)
        self.tb_logger = TensorBoardLogger(log_dir=log_dir)
        
        # Setup model
        self.model = self._build_model()
        
        # Setup optimizer
        self.optimizer = self._build_optimizer()
        
        # Setup scheduler
        self.scheduler = self._build_scheduler()
        
        # Setup loss
        self.criterion = self._build_loss()
        
        # Setup data
        self.train_loader, self.val_loader = self._build_dataloaders()
        
        # Training state
        self.best_map = 0.0
        self.patience_counter = 0
        self.current_epoch = 0
        
        # Mixed precision
        self.use_amp = config.get("mixed_precision", True)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp and self.device == "cuda" else None
    
    def _build_model(self) -> YOLOv5DualHead:
        """Build the YOLOv5 dual-head model."""
        model_config = self.config.get("model", {})
        
        model = YOLOv5DualHead(
            num_classes=model_config.get("num_classes", 4),
            feature_dim=model_config.get("feature_dim", 256),
            pretrained=model_config.get("pretrained", False),
            pretrained_weights=model_config.get("pretrained_weights"),
        )
        
        model = model.to(self.device)
        return model
    
    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build the optimizer."""
        opt_config = self.config.get("optimizer", {})
        
        lr = opt_config.get("lr", 0.001)
        weight_decay = opt_config.get("weight_decay", 5e-4)
        betas = tuple(opt_config.get("betas", [0.9, 0.999]))
        
        optimizer_type = opt_config.get("type", "AdamW")
        
        if optimizer_type == "AdamW":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
            )
        elif optimizer_type == "Adam":
            return torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
            )
        elif optimizer_type == "SGD":
            momentum = opt_config.get("momentum", 0.9)
            return torch.optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    def _build_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        """Build the learning rate scheduler."""
        sched_config = self.config.get("scheduler", {})
        train_config = self.config.get("training", {})
        
        epochs = train_config.get("epochs", 100)
        warmup_epochs = sched_config.get("warmup_epochs", 5)
        
        scheduler_type = sched_config.get("type", "cosine")
        
        if scheduler_type == "cosine":
            T_max = sched_config.get("T_max", epochs)
            eta_min = sched_config.get("eta_min", 0.0001)
            
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=T_max,
                eta_min=eta_min,
            )
            
            # Warmup
            if warmup_epochs > 0:
                warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                    self.optimizer,
                    start_factor=0.1,
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                )
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    self.optimizer,
                    schedulers=[warmup_scheduler, scheduler],
                    milestones=[warmup_epochs],
                )
            
            return scheduler
        else:
            return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
    
    def _build_loss(self) -> CombinedLossStandard:
        """Build the combined loss function."""
        loss_config = self.config.get("loss", {})
        
        return CombinedLossStandard(
            lambda_obj=loss_config.get("lambda_obj", 1.0),
            lambda_cls=loss_config.get("lambda_cls", 1.0),
            lambda_box=loss_config.get("lambda_box", 1.0),
            num_classes=self.config.get("model", {}).get("num_classes", 4),
        )
    
    def _build_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """Build training and validation dataloaders."""
        dataset_config = self.config.get("dataset", {})
        train_config = self.config.get("training", {})
        
        root_dir = dataset_config.get("root_dir", "./data/AOD4")
        input_size = dataset_config.get("input_size", 640)
        classes = dataset_config.get("classes", ["airplane", "helicopter", "drone", "bird"])
        
        # Build augmentation pipeline
        aug_config = self.config.get("augmentations", {})
        aug_pipeline = AugmentationPipeline(
            input_size=input_size,
            mosaic_prob=0.5,
            hsv_h_gain=0.015,
            hsv_s_gain=0.7,
            hsv_v_gain=0.4,
            degrees=15.0,
            scale_range=(0.5, 1.5),
            flip_lr_prob=0.5,
            noise_prob=0.3,
        )
        
        # Build datasets
        train_dataset = AOD4Dataset(
            root_dir=root_dir,
            split="train",
            classes=classes,
            input_size=input_size,
            augmentations=aug_pipeline,
        )
        
        val_dataset = AOD4Dataset(
            root_dir=root_dir,
            split="val",
            classes=classes,
            input_size=input_size,
            augmentations=None,  # No augmentation for validation
        )
        
        # Build dataloaders
        batch_size = train_config.get("batch_size", 16)
        num_workers = train_config.get("num_workers", 8)
        pin_memory = train_config.get("pin_memory", True)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=self._collate_fn,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=self._collate_fn,
        )
        
        self.logger.info(f"Train dataset: {len(train_dataset)} images")
        self.logger.info(f"Val dataset: {len(val_dataset)} images")
        
        return train_loader, val_loader
    
    def _collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate function for DataLoader."""
        imgs = torch.stack([item["img"] for item in batch])
        bboxes = [item["bboxes"] for item in batch]
        labels = [item["labels"] for item in batch]
        
        return {
            "imgs": imgs,
            "bboxes": bboxes,
            "labels": labels,
        }
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of average losses
        """
        self.model.train()
        
        total_losses = {"total": 0.0, "obj": 0.0, "cls": 0.0, "box": 0.0}
        n_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            imgs = batch["imgs"].to(self.device)
            bboxes = batch["bboxes"]
            labels = batch["labels"]
            
            # Forward pass
            if self.use_amp and self.device == "cuda":
                with torch.cuda.amp.autocast():
                    output = self.model(imgs)
                    
                    # Compute loss (simplified - needs proper target generation)
                    obj_targets = self._generate_obj_targets(bboxes, imgs.shape[2:])
                    loss_dict = self.criterion(
                        output["detections"],
                        bboxes,
                        labels,
                        obj_targets,
                    )
                    
                    loss = loss_dict["total_loss"]
                
                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(imgs)
                obj_targets = self._generate_obj_targets(bboxes, imgs.shape[2:])
                loss_dict = self.criterion(
                    output["detections"],
                    bboxes,
                    labels,
                    obj_targets,
                )
                
                loss = loss_dict["total_loss"]
                
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                grad_clip = self.config.get("training", {}).get("gradient_clip", 1.0)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                
                self.optimizer.step()
            
            # Update totals
            total_losses["total"] += loss.item()
            total_losses["obj"] += loss_dict["obj_loss"].item()
            total_losses["cls"] += loss_dict["cls_loss"].item()
            total_losses["box"] += loss_dict["box_loss"].item()
            
            # Update progress bar
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
            })
        
        # Average losses
        avg_losses = {k: v / n_batches for k, v in total_losses.items()}
        
        return avg_losses
    
    def _generate_obj_targets(
        self,
        bboxes: List[torch.Tensor],
        img_size: Tuple[int, int],
    ) -> List[torch.Tensor]:
        """Generate objectness targets for each scale."""
        # Simplified implementation - in practice needs proper anchor matching
        batch_size = len(bboxes)
        
        # Generate dummy targets for three scales
        targets = []
        for scale_idx, scale_factor in enumerate([8, 16, 32]):
            h = img_size[0] // scale_factor
            w = img_size[1] // scale_factor
            num_anchors = 3
            
            # Create empty targets (simplified)
            target = torch.zeros(batch_size, num_anchors, h, w, device=self.device)
            targets.append(target)
        
        return targets
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate the model.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        # Placeholder validation - implement proper mAP calculation
        # For now, return dummy metrics
        metrics = {
            "val_loss": 0.0,
            "mAP@0.5": 0.0,
            "mAP@0.5:0.95": 0.0,
        }
        
        return metrics
    
    def save_checkpoint(self, filepath: str, is_best: bool = False) -> None:
        """
        Save model checkpoint.
        
        Args:
            filepath: Path to save checkpoint
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_map": self.best_map,
            "config": self.config,
        }
        
        torch.save(checkpoint, filepath)
        self.logger.info(f"Checkpoint saved: {filepath}")
        
        if is_best:
            best_path = Path(filepath).parent / "best_checkpoint.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Best checkpoint saved: {best_path}")
    
    def load_checkpoint(self, filepath: str) -> None:
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.current_epoch = checkpoint["epoch"] + 1
        self.best_map = checkpoint["best_map"]
        
        self.logger.info(f"Checkpoint loaded: {filepath}")
    
    def train(self) -> None:
        """Run the full training loop."""
        train_config = self.config.get("training", {})
        epochs = train_config.get("epochs", 100)
        val_freq = self.config.get("validation", {}).get("freq", 1)
        
        early_stopping = self.config.get("training", {}).get("early_stopping", {})
        es_enabled = early_stopping.get("enabled", True)
        es_patience = early_stopping.get("patience", 10)
        
        self.logger.info(f"Starting training for {epochs} epochs")
        
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            
            # Train
            train_losses = self.train_epoch(epoch)
            
            # Log training losses
            self.tb_logger.log_scalars(train_losses, step=epoch, mode="train")
            
            # Validate
            if (epoch + 1) % val_freq == 0:
                val_metrics = self.validate()
                
                # Log validation metrics
                self.tb_logger.log_scalars(val_metrics, step=epoch, mode="val")
                
                # Check for improvement
                current_map = val_metrics.get("mAP@0.5", 0.0)
                if current_map > self.best_map:
                    self.best_map = current_map
                    self.patience_counter = 0
                    
                    # Save best checkpoint
                    ckpt_path = Path(self.config.get("logging", {}).get("checkpoint_dir", "./checkpoints"))
                    ckpt_path.mkdir(parents=True, exist_ok=True)
                    self.save_checkpoint(ckpt_path / f"checkpoint_epoch_{epoch}.pt", is_best=True)
                    
                    self.logger.info(f"New best mAP@0.5: {self.best_map:.4f}")
                else:
                    self.patience_counter += 1
                
                # Early stopping check
                if es_enabled and self.patience_counter >= es_patience:
                    self.logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            # Update scheduler
            self.scheduler.step()
            
            # Save periodic checkpoint
            save_freq = self.config.get("logging", {}).get("save_freq", 10)
            if (epoch + 1) % save_freq == 0:
                ckpt_path = Path(self.config.get("logging", {}).get("checkpoint_dir", "./checkpoints"))
                ckpt_path.mkdir(parents=True, exist_ok=True)
                self.save_checkpoint(ckpt_path / f"checkpoint_epoch_{epoch}.pt")
        
        self.logger.info(f"Training completed. Best mAP@0.5: {self.best_map:.4f}")
        self.tb_logger.close()


def main():
    """Main entry point for standard training."""
    args = None  # Would be parsed from CLI in real usage
    
    # Load config
    config_path = "./configs/standard_train.yaml"
    config = load_config(config_path)
    
    # Set seed
    set_seed(config.get("seed", 42))
    
    # Create trainer and train
    trainer = StandardTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
