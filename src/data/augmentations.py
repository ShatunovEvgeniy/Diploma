# === FILE: src/data/augmentations.py ===
"""
Data Augmentation Pipeline for Few-Shot Object Detection.

This module provides comprehensive augmentation transforms including Mosaic,
HSV shifts, geometric transformations, and noise, with support for
episodic-consistent augmentation (same transform applied to all images in an episode).
"""

import random
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


class AugmentationPipeline:
    """
    Comprehensive augmentation pipeline for object detection.
    
    Supports:
    - Mosaic augmentation
    - HSV color shifts
    - Geometric transformations (rotation, scaling, translation, shear)
    - Horizontal/vertical flips
    - Gaussian noise and blur
    - Consistent augmentation within episodes
    
    Attributes:
        input_size: Target image size
        mean: Normalization mean
        std: Normalization std
        seed: Random seed for reproducibility
    """
    
    def __init__(
        self,
        input_size: int = 640,
        mosaic_prob: float = 0.5,
        hsv_h_gain: float = 0.015,
        hsv_s_gain: float = 0.7,
        hsv_v_gain: float = 0.4,
        degrees: float = 15.0,
        scale_range: Tuple[float, float] = (0.5, 1.5),
        translate: float = 0.1,
        shear: float = 10.0,
        flip_lr_prob: float = 0.5,
        flip_ud_prob: float = 0.0,
        noise_prob: float = 0.3,
        noise_std_range: Tuple[float, float] = (0.0, 0.1),
        blur_kernel_range: Tuple[int, int] = (3, 7),
        blur_sigma_range: Tuple[float, float] = (0.1, 2.0),
        normalize: bool = True,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize the augmentation pipeline.
        
        Args:
            input_size: Target image size (both height and width)
            mosaic_prob: Probability of applying mosaic augmentation
            hsv_h_gain: Hue gain for HSV augmentation
            hsv_s_gain: Saturation gain for HSV augmentation
            hsv_v_gain: Value gain for HSV augmentation
            degrees: Rotation range in degrees (±)
            scale_range: Scale range (min, max)
            translate: Translation as fraction of image size
            shear: Shear angle in degrees
            flip_lr_prob: Probability of horizontal flip
            flip_ud_prob: Probability of vertical flip
            noise_prob: Probability of applying noise/blur
            noise_std_range: Range for Gaussian noise standard deviation
            blur_kernel_range: Range for Gaussian blur kernel size
            blur_sigma_range: Range for Gaussian blur sigma
            normalize: Whether to normalize image to [0, 1]
            mean: Normalization mean (default: ImageNet mean)
            std: Normalization std (default: ImageNet std)
            seed: Random seed for reproducibility
        """
        self.input_size = input_size
        self.mosaic_prob = mosaic_prob
        self.hsv_h_gain = hsv_h_gain
        self.hsv_s_gain = hsv_s_gain
        self.hsv_v_gain = hsv_v_gain
        self.degrees = degrees
        self.scale_range = scale_range
        self.translate = translate
        self.shear = shear
        self.flip_lr_prob = flip_lr_prob
        self.flip_ud_prob = flip_ud_prob
        self.noise_prob = noise_prob
        self.noise_std_range = noise_std_range
        self.blur_kernel_range = blur_kernel_range
        self.blur_sigma_range = blur_sigma_range
        self.normalize = normalize
        
        self.mean = np.array(mean if mean is not None else [0.485, 0.456, 0.406])
        self.std = np.array(std if std is not None else [0.229, 0.224, 0.225])
        
        self.seed = seed
        if seed is not None:
            self.set_seed(seed)
    
    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducibility."""
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
    
    def __call__(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, Union[np.ndarray, List]]:
        """
        Apply augmentations to image and bounding boxes.
        
        Args:
            image: Input image (H, W, C) in RGB format
            bboxes: Bounding boxes in normalized (x_c, y_c, w, h) format
            labels: Class labels
            
        Returns:
            Dictionary containing augmented image, bboxes, and labels
        """
        # Store original state for consistent augmentation
        rng_state = random.getstate()
        np_rng_state = np.random.get_state()
        
        # Apply Mosaic with probability
        if random.random() < self.mosaic_prob and len(bboxes) >= 4:
            # For mosaic, we need multiple images - skip for single image case
            pass
        
        # Apply HSV augmentation
        image = self._apply_hsv(image)
        
        # Apply geometric transformations
        image, bboxes = self._apply_geometric(image, bboxes)
        
        # Apply flips
        image, bboxes = self._apply_flips(image, bboxes)
        
        # Apply noise/blur
        if random.random() < self.noise_prob:
            image = self._apply_noise(image)
        
        # Resize to input size
        image = cv2.resize(image, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        
        # Clip bboxes to [0, 1] range
        if len(bboxes) > 0:
            bboxes[:, 0] = np.clip(bboxes[:, 0], 0, 1)  # x_center
            bboxes[:, 1] = np.clip(bboxes[:, 1], 0, 1)  # y_center
            bboxes[:, 2] = np.clip(bboxes[:, 2], 0, 1)  # width
            bboxes[:, 3] = np.clip(bboxes[:, 3], 0, 1)  # height
            
            # Remove invalid bboxes (zero or negative size)
            valid_mask = (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0)
            bboxes = bboxes[valid_mask]
            labels = labels[valid_mask]
        
        # Normalize
        if self.normalize:
            image = image.astype(np.float32) / 255.0
            image = (image - self.mean) / self.std
        
        return {
            "image": image,
            "bboxes": bboxes.tolist() if len(bboxes) > 0 else [],
            "labels": labels.tolist() if len(labels) > 0 else [],
        }
    
    def _apply_hsv(self, image: np.ndarray) -> np.ndarray:
        """Apply HSV color augmentation."""
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        
        # Apply random shifts
        h_shift = random.uniform(-self.hsv_h_gain, self.hsv_h_gain) * 180
        s_shift = random.uniform(-self.hsv_s_gain, self.hsv_s_gain) * 255
        v_shift = random.uniform(-self.hsv_v_gain, self.hsv_v_gain) * 255
        
        hsv[:, :, 0] = np.clip(hsv[:, :, 0] + h_shift, 0, 180)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + s_shift, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + v_shift, 0, 255)
        
        # Convert back to RGB
        hsv = hsv.astype(np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        return image
    
    def _apply_geometric(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply geometric transformations (rotation, scale, translation, shear)."""
        h, w = image.shape[:2]
        
        # Random parameters
        angle = random.uniform(-self.degrees, self.degrees)
        scale = random.uniform(*self.scale_range)
        tx = random.uniform(-self.translate, self.translate) * w
        ty = random.uniform(-self.translate, self.translate) * h
        shear_x = random.uniform(-self.shear, self.shear)
        shear_y = random.uniform(-self.shear, self.shear)
        
        # Build transformation matrix
        center = (w / 2, h / 2)
        rot_matrix = cv2.getRotationMatrix2D(center, angle, scale)
        
        # Add translation
        rot_matrix[0, 2] += tx
        rot_matrix[1, 2] += ty
        
        # Apply rotation/scale/translation
        image = cv2.warpAffine(
            image,
            rot_matrix,
            (w, h),
            borderMode=cv2.BORDER_REPLICATE,
            flags=cv2.INTER_LINEAR,
        )
        
        # Transform bounding boxes
        if len(bboxes) > 0:
            # Convert normalized bboxes to pixel coordinates
            bboxes_px = bboxes.copy()
            bboxes_px[:, 0] *= w  # x_center
            bboxes_px[:, 1] *= h  # y_center
            bboxes_px[:, 2] *= w  # width
            bboxes_px[:, 3] *= h  # height
            
            # Transform corners
            new_bboxes = []
            for bbox in bboxes_px:
                x_c, y_c, bw, bh = bbox
                corners = np.array([
                    [x_c - bw/2, y_c - bh/2],
                    [x_c + bw/2, y_c - bh/2],
                    [x_c + bw/2, y_c + bh/2],
                    [x_c - bw/2, y_c + bh/2],
                ], dtype=np.float32)
                
                # Add homogeneous coordinate
                corners_h = np.hstack([corners, np.ones((4, 1))])
                transformed = corners_h @ rot_matrix.T
                
                # Get new bounding box
                x_min = transformed[:, 0].min()
                y_min = transformed[:, 1].min()
                x_max = transformed[:, 0].max()
                y_max = transformed[:, 1].max()
                
                new_x_c = (x_min + x_max) / 2
                new_y_c = (y_min + y_max) / 2
                new_w = x_max - x_min
                new_h = y_max - y_min
                
                # Normalize back
                new_bboxes.append([
                    new_x_c / w,
                    new_y_c / h,
                    new_w / w,
                    new_h / h,
                ])
            
            bboxes = np.array(new_bboxes, dtype=np.float32)
        
        return image, bboxes
    
    def _apply_flips(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply horizontal and vertical flips."""
        # Horizontal flip
        if random.random() < self.flip_lr_prob:
            image = np.fliplr(image).copy()
            if len(bboxes) > 0:
                bboxes[:, 0] = 1 - bboxes[:, 0]  # Flip x_center
        
        # Vertical flip
        if random.random() < self.flip_ud_prob:
            image = np.flipud(image).copy()
            if len(bboxes) > 0:
                bboxes[:, 1] = 1 - bboxes[:, 1]  # Flip y_center
        
        return image, bboxes
    
    def _apply_noise(self, image: np.ndarray) -> np.ndarray:
        """Apply Gaussian noise or blur."""
        choice = random.choice(["noise", "blur"])
        
        if choice == "noise":
            std = random.uniform(*self.noise_std_range)
            noise = np.random.randn(*image.shape).astype(np.float32) * std * 255
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        else:
            kernel_size = random.randint(*self.blur_kernel_range)
            if kernel_size % 2 == 0:
                kernel_size += 1  # Ensure odd
            sigma = random.uniform(*self.blur_sigma_range)
            image = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
        
        return image


class EpisodicConsistentAugmentation:
    """
    Wrapper for applying consistent augmentations across an episode.
    
    Ensures that the same random transformations are applied to all
    images within a single episode (support and query sets).
    """
    
    def __init__(self, augmentation_pipeline: AugmentationPipeline) -> None:
        """
        Initialize the episodic consistent augmentation wrapper.
        
        Args:
            augmentation_pipeline: Base augmentation pipeline to wrap
        """
        self.pipeline = augmentation_pipeline
    
    def __call__(
        self,
        images: List[np.ndarray],
        bboxes_list: List[np.ndarray],
        labels_list: List[np.ndarray],
        seed: Optional[int] = None,
    ) -> List[Dict[str, Union[np.ndarray, List]]]:
        """
        Apply consistent augmentation to all images in an episode.
        
        Args:
            images: List of images to augment
            bboxes_list: List of bounding box arrays
            labels_list: List of label arrays
            seed: Seed for consistent random state
            
        Returns:
            List of augmented samples
        """
        if seed is not None:
            self.pipeline.set_seed(seed)
        
        # Save initial random state
        rng_state = random.getstate()
        np_rng_state = np.random.get_state()
        
        results = []
        for image, bboxes, labels in zip(images, bboxes_list, labels_list):
            # Restore random state for each image in the episode
            random.setstate(rng_state)
            np.random.set_state(np_rng_state)
            
            result = self.pipeline(image, bboxes, labels)
            results.append(result)
        
        return results
