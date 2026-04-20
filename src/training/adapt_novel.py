# === FILE: src/training/adapt_novel.py ===
"""
Few-Shot Adaptation Script for Novel Classes.

This module handles adaptation to novel classes using pre-computed
prototypes from the meta-trained encoder. No weight updates are performed.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.dataset import AOD4Dataset
from src.models.yolov5_dual_head import YOLOv5DualHead
from src.models.proto_head import ProtoHead
from src.utils.config import load_config
from src.utils.logger import setup_logger


class NovelClassAdapter:
    """
    Adapter for novel class few-shot detection.
    
    Computes and stores prototypes for novel classes without
    modifying model weights.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.device = config.get("device", "cpu")
        
        # Setup logging
        self.logger = setup_logger(name="novel_adapt", log_dir="./logs")
        
        # Load model
        self.model = self._load_model()
        self.proto_head = ProtoHead(
            feature_dim=config.get("model", {}).get("feature_dim", 256),
        ).to(self.device)
        
        # Store for prototypes
        self.novel_prototypes: Dict[str, torch.Tensor] = {}
        self.base_prototypes: Dict[str, torch.Tensor] = {}
    
    def _load_model(self) -> YOLOv5DualHead:
        model_config = self.config.get("model", {})
        checkpoint_path = model_config.get("meta_checkpoint")
        
        model = YOLOv5DualHead(
            num_classes=4,
            feature_dim=model_config.get("feature_dim", 256),
        ).to(self.device)
        
        if checkpoint_path and Path(checkpoint_path).exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            
            self.logger.info(f"Loaded meta-trained checkpoint from {checkpoint_path}")
        
        model.eval()
        return model
    
    def compute_novel_prototypes(
        self,
        novel_class: str,
        support_images: List[torch.Tensor],
        n_shot: int,
    ) -> torch.Tensor:
        """
        Compute prototype for a novel class from support images.
        
        Args:
            novel_class: Name of the novel class
            support_images: List of support image tensors
            n_shot: Number of shots (for logging)
            
        Returns:
            Prototype tensor [feature_dim]
        """
        self.model.eval()
        
        start_time = time.time()
        
        with torch.no_grad():
            # Stack and move to device
            imgs = torch.stack(support_images[:n_shot]).to(self.device)
            
            # Extract embeddings
            _, embeddings = self.model.extract_features(imgs)
            
            # Compute prototype (mean embedding)
            prototype = embeddings.mean(dim=0)
            
            # L2 normalize
            prototype = torch.nn.functional.normalize(prototype, p=2, dim=0)
        
        elapsed_time = time.time() - start_time
        
        self.novel_prototypes[novel_class] = prototype.cpu()
        
        self.logger.info(
            f"Computed {n_shot}-shot prototype for '{novel_class}' "
            f"in {elapsed_time*1000:.2f}ms"
        )
        
        return prototype
    
    def adapt_to_novel_classes(
        self,
        dataset_root: str,
        novel_classes: List[str],
        shots: List[int],
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        """
        Adapt to multiple novel classes with different shot counts.
        
        Args:
            dataset_root: Root directory of dataset
            novel_classes: List of novel class names
            shots: List of shot counts to evaluate
            
        Returns:
            Dictionary mapping class -> shot -> prototype
        """
        adaptation_results = {}
        
        for novel_class in novel_classes:
            adaptation_results[novel_class] = {}
            
            # Load support images for this class
            support_dataset = AOD4Dataset(
                root_dir=dataset_root,
                split="train",  # Use train split for support
                classes=[novel_class],
                filter_classes=True,
            )
            
            if len(support_dataset) == 0:
                self.logger.warning(f"No support images found for class '{novel_class}'")
                continue
            
            for n_shot in shots:
                if n_shot > len(support_dataset):
                    self.logger.warning(
                        f"Not enough images for {n_shot}-shot: {novel_class} "
                        f"(only {len(support_dataset)} available)"
                    )
                    continue
                
                # Get support images
                support_imgs = [support_dataset[i]["img"] for i in range(min(n_shot * 2, len(support_dataset)))]
                
                # Compute prototype
                prototype = self.compute_novel_prototypes(novel_class, support_imgs, n_shot)
                adaptation_results[novel_class][n_shot] = prototype.cpu()
        
        return adaptation_results
    
    def save_prototypes(
        self,
        output_path: str,
        format: str = "pt",
    ) -> None:
        """
        Save computed prototypes to file.
        
        Args:
            output_path: Path to save prototypes
            format: File format ('pt' or 'json')
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "pt":
            # Save as PyTorch state dict
            all_prototypes = {
                "novel": {k: v for k, v in self.novel_prototypes.items()},
                "base": {k: v for k, v in self.base_prototypes.items()},
            }
            torch.save(all_prototypes, output_path)
            self.logger.info(f"Saved prototypes to {output_path}")
        
        elif format == "json":
            # Save as JSON (with flattened tensors)
            json_data = {
                "novel": {},
                "base": {},
            }
            
            for category, prototypes in [("novel", self.novel_prototypes), ("base", self.base_prototypes)]:
                for class_name, proto in prototypes.items():
                    json_data[category][class_name] = proto.tolist()
            
            with open(output_path, "w") as f:
                json.dump(json_data, f, indent=2)
            
            self.logger.info(f"Saved prototypes to {output_path}")
    
    def load_prototypes(self, input_path: str) -> None:
        """Load prototypes from file."""
        input_path = Path(input_path)
        
        if not input_path.exists():
            raise FileNotFoundError(f"Prototypes file not found: {input_path}")
        
        if input_path.suffix == ".pt":
            data = torch.load(input_path, map_location="cpu")
            self.novel_prototypes = data.get("novel", {})
            self.base_prototypes = data.get("base", {})
        elif input_path.suffix == ".json":
            with open(input_path, "r") as f:
                data = json.load(f)
            
            self.novel_prototypes = {
                k: torch.tensor(v) for k, v in data.get("novel", {}).items()
            }
            self.base_prototypes = {
                k: torch.tensor(v) for k, v in data.get("base", {}).items()
            }
        
        self.logger.info(f"Loaded prototypes from {input_path}")
    
    def check_adaptation_time(
        self,
        threshold: float = 1.0,
    ) -> bool:
        """
        Check if adaptation time is within threshold.
        
        Args:
            threshold: Maximum allowed adaptation time in seconds
            
        Returns:
            True if adaptation is within threshold
        """
        # Measure adaptation time for one class
        start_time = time.time()
        
        # Simulate prototype computation
        dummy_imgs = [torch.randn(3, 640, 640)]
        self.compute_novel_prototypes("dummy", dummy_imgs, 1)
        
        elapsed = time.time() - start_time
        
        within_threshold = elapsed <= threshold
        
        self.logger.info(
            f"Adaptation time: {elapsed*1000:.2f}ms "
            f"(threshold: {threshold*1000:.0f}ms) - "
            f"{'PASS' if within_threshold else 'FAIL'}"
        )
        
        return within_threshold


def main():
    """Main entry point for novel class adaptation."""
    config = load_config("./configs/fsl_adaptation.yaml")
    
    adapter = NovelClassAdapter(config)
    
    # Get adaptation settings
    adapt_config = config.get("adaptation", {})
    novel_classes = adapt_config.get("novel_classes", ["drone", "bird"])
    shots = adapt_config.get("shots", [1, 5, 10])
    dataset_root = config.get("dataset", {}).get("root_dir", "./data/AOD4")
    
    # Adapt to novel classes
    adapter.adapt_to_novel_classes(dataset_root, novel_classes, shots)
    
    # Save prototypes
    output_config = config.get("output", {})
    output_dir = output_config.get("results_dir", "./results")
    
    adapter.save_prototypes(
        Path(output_dir) / "novel_prototypes.pt",
        format=output_config.get("prototype_format", "pt"),
    )
    
    # Check adaptation time
    if adapt_config.get("timeout_check", True):
        adapter.check_adaptation_time(adapt_config.get("timeout_threshold", 1.0))


if __name__ == "__main__":
    main()
