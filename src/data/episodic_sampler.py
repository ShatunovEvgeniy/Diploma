# === FILE: src/data/episodic_sampler.py ===
"""
Episodic Batch Sampler for Few-Shot Learning.

This module provides the EpisodeBatchSampler class that generates N-way K-shot
episodes for meta-learning in few-shot object detection.
"""

import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Sampler


class EpisodeBatchSampler(Sampler):
    """
    Episodic batch sampler for N-way K-shot few-shot learning.
    
    On each iteration, forms an episode by:
    1. Randomly selecting N classes from available classes
    2. For each class, selecting K support examples and Q query examples
    3. Ensuring support and query sets don't overlap for the same class
    
    Attributes:
        dataset: The dataset to sample from
        n_way: Number of classes per episode (N)
        k_shot: Number of support examples per class (K)
        q_query: Number of query examples per class (Q)
        episodes_per_epoch: Number of episodes to generate per epoch
    """
    
    def __init__(
        self,
        dataset,
        n_way: int = 2,
        k_shot: int = 5,
        q_query: int = 15,
        episodes_per_epoch: int = 100,
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize the episodic batch sampler.
        
        Args:
            dataset: Dataset with annotations containing class information
            n_way: Number of classes per episode
            k_shot: Number of support examples per class
            q_query: Number of query examples per class
            episodes_per_epoch: Number of episodes to generate per epoch
            seed: Random seed for reproducibility
        """
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.episodes_per_epoch = episodes_per_epoch
        self.seed = seed
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        # Build index mapping: class_id -> list of image indices containing that class
        self.class_to_indices: Dict[int, List[int]] = defaultdict(list)
        self._build_class_index()
        
        # Validate that we have enough samples per class
        self._validate_sample_counts()
    
    def _build_class_index(self) -> None:
        """Build mapping from class IDs to image indices."""
        for idx, ann in enumerate(self.dataset.annotations):
            labels = ann["labels"]
            for label in labels:
                class_id = int(label)
                self.class_to_indices[class_id].append(idx)
    
    def _validate_sample_counts(self) -> None:
        """Validate that each class has enough samples for K-shot learning."""
        min_required = self.k_shot + self.q_query
        for class_id, indices in self.class_to_indices.items():
            if len(indices) < min_required:
                raise ValueError(
                    f"Class {class_id} has only {len(indices)} samples, "
                    f"but need at least {min_required} (k_shot={self.k_shot} + q_query={self.q_query})"
                )
    
    def __iter__(self):
        """Generate episodes."""
        for _ in range(self.episodes_per_epoch):
            yield self._sample_episode()
    
    def __len__(self) -> int:
        """Return number of episodes per epoch."""
        return self.episodes_per_epoch
    
    def _sample_episode(self) -> Dict[str, List[int]]:
        """
        Sample a single N-way K-shot episode.
        
        Returns:
            Dictionary containing:
                - support_indices: List of image indices for support set
                - query_indices: List of image indices for query set
                - class_ids: List of class IDs in this episode
                - support_labels: Labels for support examples
                - query_labels: Labels for query examples
        """
        # Get available classes
        available_classes = list(self.class_to_indices.keys())
        
        if len(available_classes) < self.n_way:
            raise ValueError(
                f"Not enough classes available: {len(available_classes)} < n_way={self.n_way}"
            )
        
        # Randomly select N classes
        selected_classes = random.sample(available_classes, self.n_way)
        
        support_indices = []
        query_indices = []
        support_labels = []
        query_labels = []
        
        for class_id in selected_classes:
            # Get all indices for this class
            class_indices = self.class_to_indices[class_id].copy()
            
            # Randomly shuffle and split into support and query
            random.shuffle(class_indices)
            
            # Select K support and Q query samples
            support_idx = class_indices[:self.k_shot]
            query_idx = class_indices[self.k_shot:self.k_shot + self.q_query]
            
            # Ensure no overlap
            assert len(set(support_idx) & set(query_idx)) == 0, \
                "Support and query sets overlap!"
            
            support_indices.extend(support_idx)
            query_indices.extend(query_idx)
            
            # Create labels
            support_labels.extend([class_id] * len(support_idx))
            query_labels.extend([class_id] * len(query_idx))
        
        return {
            "support_indices": support_indices,
            "query_indices": query_indices,
            "class_ids": selected_classes,
            "support_labels": support_labels,
            "query_labels": query_labels,
        }
    
    def set_episode_params(self, n_way: Optional[int] = None, k_shot: Optional[int] = None) -> None:
        """
        Update episode parameters dynamically.
        
        Args:
            n_way: New number of classes per episode
            k_shot: New number of support examples per class
        """
        if n_way is not None:
            self.n_way = n_way
        if k_shot is not None:
            self.k_shot = k_shot
            self._validate_sample_counts()
    
    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducibility."""
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)


class EpisodicBatchCollator:
    """
    Collator for creating batched episodes from sampled indices.
    
    This collator takes episode indices and creates properly structured
    batches for few-shot learning with separate support and query sets.
    """
    
    def __init__(self, dataset, device: str = "cpu") -> None:
        """
        Initialize the collator.
        
        Args:
            dataset: Dataset to fetch samples from
            device: Device to put tensors on
        """
        self.dataset = dataset
        self.device = device
    
    def __call__(self, episode_dict: Dict[str, List[int]]) -> Dict[str, torch.Tensor]:
        """
        Collate episode indices into batched tensors.
        
        Args:
            episode_dict: Dictionary from EpisodeBatchSampler containing indices
            
        Returns:
            Dictionary containing:
                - support_imgs: Tensor[B_s, C, H, W] - Support images
                - support_bboxes: List[Tensor[N_i, 4]] - Support bounding boxes
                - support_labels: Tensor[B_s] - Support class labels
                - query_imgs: Tensor[B_q, C, H, W] - Query images
                - query_bboxes: List[Tensor[N_i, 4]] - Query bounding boxes
                - query_labels: Tensor[B_q] - Query class labels
                - class_ids: List[int] - Class IDs in episode
        """
        support_indices = episode_dict["support_indices"]
        query_indices = episode_dict["query_indices"]
        
        # Fetch support samples
        support_samples = [self.dataset[idx] for idx in support_indices]
        support_imgs = torch.stack([s["img"] for s in support_samples]).to(self.device)
        support_bboxes = [s["bboxes"].to(self.device) for s in support_samples]
        support_labels = torch.tensor(episode_dict["support_labels"], dtype=torch.long).to(self.device)
        
        # Fetch query samples
        query_samples = [self.dataset[idx] for idx in query_indices]
        query_imgs = torch.stack([s["img"] for s in query_samples]).to(self.device)
        query_bboxes = [s["bboxes"].to(self.device) for s in query_samples]
        query_labels = torch.tensor(episode_dict["query_labels"], dtype=torch.long).to(self.device)
        
        return {
            "support_imgs": support_imgs,
            "support_bboxes": support_bboxes,
            "support_labels": support_labels,
            "query_imgs": query_imgs,
            "query_bboxes": query_bboxes,
            "query_labels": query_labels,
            "class_ids": episode_dict["class_ids"],
        }
