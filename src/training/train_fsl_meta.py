# === FILE: src/training/train_fsl_meta.py ===
"""
Few-Shot Meta-Training Script with Episodic Learning.

This module implements episodic meta-training for few-shot object detection
using N-way K-shot episodes on base classes only.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.dataset import AOD4Dataset
from src.data.episodic_sampler import EpisodeBatchSampler, EpisodicBatchCollator
from src.data.augmentations import AugmentationPipeline
from src.models.yolov5_dual_head import YOLOv5DualHead
from src.models.proto_head import ProtoHead
from src.models.losses import CombinedLossFSL
from src.utils.config import load_config
from src.utils.logger import setup_logger, TensorBoardLogger
from src.utils.seed import set_seed


class FSLMetaTrainer:
    """
    Trainer for Few-Shot meta-learning with episodic training.
    
    Trains on base classes using N-way K-shot episodes to learn
    transferable feature representations for novel class adaptation.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        
        # Setup device
        self.device = config.get("device", "cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        # Setup logging
        log_dir = config.get("logging", {}).get("checkpoint_dir", "./checkpoints/fsl_meta")
        self.logger = setup_logger(name="fsl_meta_train", log_dir=log_dir)
        self.tb_logger = TensorBoardLogger(log_dir=log_dir)
        
        # Setup model and proto head
        self.model = self._build_model()
        self.proto_head = ProtoHead(
            feature_dim=config.get("model", {}).get("feature_dim", 256),
            temperature=config.get("loss", {}).get("proto_temperature", 1.0),
        ).to(self.device)
        
        # Setup optimizer
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        
        # Setup loss
        self.criterion = self._build_loss()
        
        # Setup episodic data
        self.train_sampler, self.val_sampler = self._build_episodic_data()
        
        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.current_epoch = 0
    
    def _build_model(self) -> YOLOv5DualHead:
        model_config = self.config.get("model", {})
        return YOLOv5DualHead(
            num_classes=len(model_config.get("base_classes", ["airplane", "helicopter"])),
            feature_dim=model_config.get("feature_dim", 256),
            pretrained=model_config.get("pretrained", False),
        ).to(self.device)
    
    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt_config = self.config.get("optimizer", {})
        return torch.optim.AdamW(
            list(self.model.parameters()) + list(self.proto_head.parameters()),
            lr=opt_config.get("lr", 0.001),
            weight_decay=opt_config.get("weight_decay", 5e-4),
        )
    
    def _build_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        train_config = self.config.get("training", {})
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=train_config.get("epochs", 100),
            eta_min=0.0001,
        )
    
    def _build_loss(self) -> CombinedLossFSL:
        loss_config = self.config.get("loss", {})
        return CombinedLossFSL(
            lambda_obj=loss_config.get("lambda_obj", 1.0),
            lambda_box=loss_config.get("lambda_box", 1.0),
            lambda_proto=loss_config.get("lambda_proto", 0.5),
        )
    
    def _build_episodic_data(self) -> Tuple[EpisodeBatchSampler, EpisodeBatchSampler]:
        dataset_config = self.config.get("dataset", {})
        episodic_config = self.config.get("episodic", {})
        
        root_dir = dataset_config.get("root_dir", "./data/AOD4")
        base_classes = dataset_config.get("base_classes", ["airplane", "helicopter"])
        input_size = dataset_config.get("input_size", 640)
        
        # Build datasets with base classes only
        aug_pipeline = AugmentationPipeline(input_size=input_size)
        
        train_dataset = AOD4Dataset(
            root_dir=root_dir,
            split="train",
            classes=base_classes,
            input_size=input_size,
            augmentations=aug_pipeline,
        )
        
        val_dataset = AOD4Dataset(
            root_dir=root_dir,
            split="val",
            classes=base_classes,
            input_size=input_size,
        )
        
        n_way = episodic_config.get("n_way", 2)
        k_shot = episodic_config.get("k_shot", 5)
        q_query = episodic_config.get("q_query", 15)
        episodes_per_epoch = episodic_config.get("episodes_per_epoch", 100)
        
        train_sampler = EpisodeBatchSampler(
            train_dataset,
            n_way=n_way,
            k_shot=k_shot,
            q_query=q_query,
            episodes_per_epoch=episodes_per_epoch,
        )
        
        val_sampler = EpisodeBatchSampler(
            val_dataset,
            n_way=n_way,
            k_shot=k_shot,
            q_query=q_query,
            episodes_per_epoch=episodic_config.get("val_episodes", 50),
        )
        
        return train_sampler, val_sampler
    
    def train_episode(self, episode_batch: Dict) -> Dict[str, float]:
        """Train on a single episode."""
        self.model.train()
        self.proto_head.train()
        
        support_imgs = episode_batch["support_imgs"].to(self.device)
        query_imgs = episode_batch["query_imgs"].to(self.device)
        support_labels = episode_batch["support_labels"].to(self.device)
        query_labels = episode_batch["query_labels"].to(self.device)
        
        # Extract features
        _, support_embeddings = self.model.extract_features(support_imgs)
        _, query_embeddings = self.model.extract_features(query_imgs)
        
        # Classify with proto head
        proto_result = self.proto_head(
            query_embeddings,
            support_embeddings,
            support_labels,
            num_classes=support_labels.max().item() + 1,
        )
        
        # Compute prototype loss
        proto_loss = self.proto_head.compute_loss(proto_result["probs"], query_labels)
        
        # Backward pass
        self.optimizer.zero_grad()
        proto_loss.backward()
        self.optimizer.step()
        
        return {"proto_loss": proto_loss.item()}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on episodic data."""
        self.model.eval()
        self.proto_head.eval()
        
        total_losses = []
        correct = 0
        total = 0
        
        collator = EpisodicBatchCollator(self.train_sampler.dataset, self.device)
        
        for episode_data in self.val_sampler:
            batch = collator(episode_data)
            
            support_embeddings = self.model.extract_features(batch["support_imgs"])[1]
            query_embeddings = self.model.extract_features(batch["query_imgs"])[1]
            
            result = self.proto_head(
                query_embeddings,
                support_embeddings,
                batch["support_labels"],
            )
            
            loss = self.proto_head.compute_loss(result["probs"], batch["query_labels"])
            total_losses.append(loss.item())
            
            correct += (result["preds"] == batch["query_labels"]).sum().item()
            total += len(batch["query_labels"])
        
        return {
            "val_loss": sum(total_losses) / len(total_losses),
            "accuracy": correct / total if total > 0 else 0.0,
        }
    
    def train(self) -> None:
        """Run meta-training loop."""
        train_config = self.config.get("training", {})
        epochs = train_config.get("epochs", 100)
        val_freq = self.config.get("validation", {}).get("freq", 10)
        
        collator = EpisodicBatchCollator(self.train_sampler.dataset, self.device)
        
        self.logger.info(f"Starting FSL meta-training for {epochs} epochs")
        
        for epoch in range(epochs):
            epoch_losses = []
            
            progress_bar = tqdm(self.train_sampler, desc=f"Epoch {epoch}")
            for episode_data in progress_bar:
                batch = collator(episode_data)
                loss_dict = self.train_episode(batch)
                epoch_losses.append(loss_dict["proto_loss"])
                
                progress_bar.set_postfix({"loss": f"{loss_dict['proto_loss']:.4f}"})
            
            avg_loss = sum(epoch_losses) / len(epoch_losses)
            self.tb_logger.log_scalar("proto_loss", avg_loss, epoch, mode="train")
            
            # Validation
            if (epoch + 1) % val_freq == 0:
                val_metrics = self.validate()
                self.tb_logger.log_scalars(val_metrics, epoch, mode="val")
                
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    
                    # Save checkpoint
                    ckpt_path = Path(self.config.get("logging", {}).get("checkpoint_dir", "./checkpoints"))
                    ckpt_path.mkdir(parents=True, exist_ok=True)
                    
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "proto_head_state_dict": self.proto_head.state_dict(),
                        "best_val_loss": self.best_val_loss,
                    }, ckpt_path / "encoder_meta_checkpoint.pt")
                    
                    self.logger.info(f"Saved best checkpoint with val_loss: {self.best_val_loss:.4f}")
            
            self.scheduler.step()
        
        self.logger.info(f"Meta-training completed. Best val_loss: {self.best_val_loss:.4f}")
        self.tb_logger.close()


def main():
    config = load_config("./configs/fsl_meta_train.yaml")
    set_seed(config.get("seed", 42))
    trainer = FSLMetaTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
