# === FILE: src/data/dataset.py ===
"""
AOD4 Dataset for Airborne Object Detection.

This module provides the AOD4Dataset class for loading images and YOLO-format
annotations for the four airborne object classes: airplane, helicopter, drone, bird.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class AOD4Dataset(Dataset):
    """
    Dataset class for AOD4 (Airborne Object Detection 4 classes).
    
    Reads images and YOLO-format annotations (.txt files) and returns
    dictionaries containing image tensors, bounding boxes, labels, and class names.
    
    Attributes:
        root_dir: Root directory of the dataset
        split: Dataset split ('train', 'val', or 'test')
        classes: List of class names to include
        input_size: Target image size (height, width)
        filter_classes: If True, only include specified classes
    """
    
    # Default class mapping for AOD4
    DEFAULT_CLASSES = ["airplane", "helicopter", "drone", "bird"]
    CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(DEFAULT_CLASSES)}
    IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(DEFAULT_CLASSES)}
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        classes: Optional[List[str]] = None,
        input_size: int = 640,
        filter_classes: bool = False,
        augmentations: Optional[callable] = None,
    ) -> None:
        """
        Initialize the AOD4 dataset.
        
        Args:
            root_dir: Root directory containing images and labels subdirectories
            split: Dataset split ('train', 'val', or 'test')
            classes: List of class names to include. If None, uses all default classes
            input_size: Target image size (both height and width)
            filter_classes: If True, filters annotations to only include specified classes
            augmentations: Optional augmentation transform to apply to images
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.classes = classes if classes is not None else self.DEFAULT_CLASSES.copy()
        self.input_size = input_size
        self.filter_classes = filter_classes
        self.augmentations = augmentations
        
        # Build class index mapping for filtered classes
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for idx, cls in enumerate(self.classes)}
        
        # Load image paths and annotations
        self.image_paths: List[Path] = []
        self.annotations: List[Dict] = []
        
        self._load_dataset()
        
    def _load_dataset(self) -> None:
        """Load image paths and parse annotations from YOLO format files."""
        images_dir = self.root_dir / "images" / self.split
        labels_dir = self.root_dir / "labels" / self.split
        
        if not images_dir.exists():
            raise ValueError(f"Images directory not found: {images_dir}")
        
        # Get all image files
        image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
        image_files = []
        for ext in image_extensions:
            image_files.extend(images_dir.glob(f"*{ext}"))
            image_files.extend(images_dir.glob(f"*{ext.upper()}"))
        
        self.image_paths = sorted(image_files)
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {images_dir}")
        
        # Parse annotations for each image
        for img_path in self.image_paths:
            label_path = labels_dir / f"{img_path.stem}.txt"
            
            bboxes = []
            labels = []
            class_names = []
            
            if label_path.exists():
                with open(label_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        parts = line.split()
                        if len(parts) != 5:
                            continue
                        
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Get class name from default mapping
                        if class_id < len(self.DEFAULT_CLASSES):
                            class_name = self.DEFAULT_CLASSES[class_id]
                        else:
                            continue  # Skip unknown classes
                        
                        # Filter by specified classes if needed
                        if self.filter_classes and class_name not in self.classes:
                            continue
                        
                        # Convert to our filtered class index
                        if class_name in self.class_to_idx:
                            filtered_class_id = self.class_to_idx[class_name]
                            bboxes.append([x_center, y_center, width, height])
                            labels.append(filtered_class_id)
                            class_names.append(class_name)
            
            self.annotations.append({
                "bboxes": np.array(bboxes, dtype=np.float32) if bboxes else np.zeros((0, 4), dtype=np.float32),
                "labels": np.array(labels, dtype=np.int64) if labels else np.zeros(0, dtype=np.int64),
                "class_names": class_names,
            })
    
    def __len__(self) -> int:
        """Return the number of images in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, List, str]]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing:
                - img: Tensor[C, H, W] - Normalized image tensor
                - bboxes: Tensor[N, 4] - Bounding boxes in normalized (x_c, y_c, w, h) format
                - labels: Tensor[N] - Class labels
                - class_names: List[str] - Class names for each bbox
                - img_path: str - Path to the image file
                - orig_size: Tuple[int, int] - Original image size (H, W)
        """
        # Load image
        img_path = self.image_paths[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]
        
        # Get annotations
        ann = self.annotations[idx]
        bboxes = ann["bboxes"].copy()
        labels = ann["labels"].copy()
        class_names = ann["class_names"].copy()
        
        # Apply augmentations if provided
        if self.augmentations is not None:
            augmented = self.augmentations(
                image=img,
                bboxes=bboxes,
                labels=labels,
            )
            img = augmented["image"]
            bboxes = np.array(augmented["bboxes"], dtype=np.float32) if augmented["bboxes"] else np.zeros((0, 4), dtype=np.float32)
            labels = np.array(augmented["labels"], dtype=np.int64) if augmented["labels"] else np.zeros(0, dtype=np.int64)
        
        # Resize image to input size
        img = cv2.resize(img, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        
        # Convert to tensor and normalize
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        
        # Normalize using ImageNet statistics
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std
        
        # Convert bboxes to tensor
        bboxes_tensor = torch.from_numpy(bboxes).float() if len(bboxes) > 0 else torch.zeros(0, 4).float()
        labels_tensor = torch.from_numpy(labels).long() if len(labels) > 0 else torch.zeros(0, dtype=torch.long)
        
        return {
            "img": img_tensor,
            "bboxes": bboxes_tensor,
            "labels": labels_tensor,
            "class_names": class_names,
            "img_path": str(img_path),
            "orig_size": (orig_h, orig_w),
        }
    
    def get_class_counts(self) -> Dict[str, int]:
        """
        Count the number of instances per class in the dataset.
        
        Returns:
            Dictionary mapping class names to instance counts
        """
        counts = {cls: 0 for cls in self.classes}
        for ann in self.annotations:
            for class_name in ann["class_names"]:
                if class_name in counts:
                    counts[class_name] += 1
        return counts
    
    def get_image_ids(self) -> List[str]:
        """
        Get list of image IDs (file stems).
        
        Returns:
            List of image file stems
        """
        return [p.stem for p in self.image_paths]
    
    @staticmethod
    def denormalize_bboxes(
        bboxes: torch.Tensor,
        img_size: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Convert normalized bounding boxes to pixel coordinates.
        
        Args:
            bboxes: Tensor[N, 4] in (x_c, y_c, w, h) format, normalized to [0, 1]
            img_size: Image size (height, width)
            
        Returns:
            Tensor[N, 4] in pixel coordinates
        """
        h, w = img_size
        bboxes_px = bboxes.clone()
        bboxes_px[:, 0] *= w  # x_center
        bboxes_px[:, 1] *= h  # y_center
        bboxes_px[:, 2] *= w  # width
        bboxes_px[:, 3] *= h  # height
        return bboxes_px
    
    @staticmethod
    def xyxy_to_xywh(bboxes_xyxy: torch.Tensor) -> torch.Tensor:
        """
        Convert bounding boxes from (x_min, y_min, x_max, y_max) to (x_c, y_c, w, h).
        
        Args:
            bboxes_xyxy: Tensor[N, 4] in (x_min, y_min, x_max, y_max) format
            
        Returns:
            Tensor[N, 4] in (x_c, y_c, w, h) format
        """
        x_min, y_min, x_max, y_max = bboxes_xyxy.unbind(dim=-1)
        x_c = (x_min + x_max) / 2
        y_c = (y_min + y_max) / 2
        w = x_max - x_min
        h = y_max - y_min
        return torch.stack([x_c, y_c, w, h], dim=-1)
    
    @staticmethod
    def xywh_to_xyxy(bboxes_xywh: torch.Tensor) -> torch.Tensor:
        """
        Convert bounding boxes from (x_c, y_c, w, h) to (x_min, y_min, x_max, y_max).
        
        Args:
            bboxes_xywh: Tensor[N, 4] in (x_c, y_c, w, h) format
            
        Returns:
            Tensor[N, 4] in (x_min, y_min, x_max, y_max) format
        """
        x_c, y_c, w, h = bboxes_xywh.unbind(dim=-1)
        x_min = x_c - w / 2
        y_min = y_c - h / 2
        x_max = x_c + w / 2
        y_max = y_c + h / 2
        return torch.stack([x_min, y_min, x_max, y_max], dim=-1)
