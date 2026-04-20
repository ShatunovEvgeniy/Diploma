# === FILE: src/models/proto_head.py ===
"""
Prototype-based Classification Head for Few-Shot Object Detection.

This module implements the prototype classification head that:
1. Computes class prototypes from support set embeddings
2. Classifies query embeddings based on distance to prototypes
3. Supports batched inference with vectorized distance computation
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProtoHead(nn.Module):
    """
    Prototype-based classification head for few-shot learning.
    
    Computes class prototypes from support embeddings and classifies
    query embeddings based on Euclidean distance to prototypes.
    
    The classification probability is computed as:
        p(y=k|x) = exp(-d(z, c_k)) / Σ_j exp(-d(z, c_j))
    
    where d(z, c_k) = ||z - c_k||_2 is the Euclidean distance.
    """
    
    def __init__(
        self,
        feature_dim: int = 256,
        temperature: float = 1.0,
        normalize_embeddings: bool = True,
    ) -> None:
        """
        Initialize the prototype head.
        
        Args:
            feature_dim: Dimension of input embeddings
            temperature: Temperature scaling for softmax
            normalize_embeddings: Whether to L2-normalize embeddings
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.temperature = temperature
        self.normalize_embeddings = normalize_embeddings
    
    def compute_prototypes(
        self,
        support_embeddings: torch.Tensor,
        support_labels: torch.Tensor,
        num_classes: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute class prototypes from support set embeddings.
        
        Args:
            support_embeddings: Tensor[B_s, feature_dim] - Support set embeddings
            support_labels: Tensor[B_s] - Support set class labels
            num_classes: Number of classes (if None, inferred from labels)
            
        Returns:
            Tensor[N_classes, feature_dim] - Class prototypes
        """
        if num_classes is None:
            num_classes = support_labels.max().item() + 1
        
        device = support_embeddings.device
        prototypes = []
        
        for class_id in range(num_classes):
            # Get embeddings for this class
            mask = support_labels == class_id
            class_embeddings = support_embeddings[mask]
            
            if len(class_embeddings) == 0:
                # If no samples for a class, use zero vector
                proto = torch.zeros(self.feature_dim, device=device)
            else:
                # Compute mean embedding (prototype)
                proto = class_embeddings.mean(dim=0)
            
            prototypes.append(proto)
        
        prototypes = torch.stack(prototypes, dim=0)  # [N_classes, feature_dim]
        
        # L2 normalize prototypes
        if self.normalize_embeddings:
            prototypes = F.normalize(prototypes, p=2, dim=1)
        
        return prototypes
    
    def classify(
        self,
        query_embeddings: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Classify query embeddings based on distance to prototypes.
        
        Args:
            query_embeddings: Tensor[B_q, feature_dim] - Query embeddings
            prototypes: Tensor[N_classes, feature_dim] - Class prototypes
            
        Returns:
            Tuple of:
                - probs: Tensor[B_q, N_classes] - Class probabilities
                - preds: Tensor[B_q] - Predicted class labels
        """
        # L2 normalize query embeddings
        if self.normalize_embeddings:
            query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
        
        # Compute Euclidean distances: d(z, c_k) = ||z - c_k||_2
        # Using vectorized computation: ||a - b||^2 = ||a||^2 + ||b||^2 - 2*a·b
        query_norm = (query_embeddings ** 2).sum(dim=1, keepdim=True)  # [B_q, 1]
        proto_norm = (prototypes ** 2).sum(dim=1, keepdim=True)  # [N_classes, 1]
        
        # Distances: [B_q, N_classes]
        distances = query_norm + proto_norm.t() - 2 * query_embeddings @ prototypes.t()
        distances = torch.clamp(distances, min=0)  # Ensure non-negative due to numerical errors
        distances = torch.sqrt(distances + 1e-8)  # Add epsilon for numerical stability
        
        # Convert distances to probabilities using negative exponential
        # p(y=k|x) = exp(-d) / Σ exp(-d)
        neg_distances = -distances / self.temperature
        probs = F.softmax(neg_distances, dim=1)
        
        # Get predictions
        preds = probs.argmax(dim=1)
        
        return probs, preds
    
    def forward(
        self,
        query_embeddings: torch.Tensor,
        support_embeddings: torch.Tensor,
        support_labels: torch.Tensor,
        num_classes: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass: compute prototypes and classify queries.
        
        Args:
            query_embeddings: Tensor[B_q, feature_dim] - Query embeddings
            support_embeddings: Tensor[B_s, feature_dim] - Support embeddings
            support_labels: Tensor[B_s] - Support labels
            num_classes: Number of classes
            
        Returns:
            Dictionary containing:
                - prototypes: Tensor[N_classes, feature_dim]
                - probs: Tensor[B_q, N_classes]
                - preds: Tensor[B_q]
                - distances: Tensor[B_q, N_classes]
        """
        # Compute prototypes
        prototypes = self.compute_prototypes(support_embeddings, support_labels, num_classes)
        
        # L2 normalize query embeddings
        if self.normalize_embeddings:
            query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
        
        # Compute distances
        query_norm = (query_embeddings ** 2).sum(dim=1, keepdim=True)
        proto_norm = (prototypes ** 2).sum(dim=1, keepdim=True)
        distances = query_norm + proto_norm.t() - 2 * query_embeddings @ prototypes.t()
        distances = torch.clamp(distances, min=0)
        distances = torch.sqrt(distances + 1e-8)
        
        # Convert to probabilities
        neg_distances = -distances / self.temperature
        probs = F.softmax(neg_distances, dim=1)
        preds = probs.argmax(dim=1)
        
        return {
            "prototypes": prototypes,
            "probs": probs,
            "preds": preds,
            "distances": distances,
        }
    
    def compute_loss(
        self,
        query_probs: torch.Tensor,
        query_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute negative log-likelihood loss for query predictions.
        
        Args:
            query_probs: Tensor[B_q, N_classes] - Predicted probabilities
            query_labels: Tensor[B_q] - Ground truth labels
            
        Returns:
            Scalar loss tensor
        """
        # Negative log-likelihood: -log(p[y])
        nll = -torch.log(query_probs.gather(1, query_labels.unsqueeze(1)).squeeze(1) + 1e-8)
        return nll.mean()


class EpisodicProtoClassifier:
    """
    Utility class for episodic prototype-based classification.
    
    Handles the full episode workflow:
    1. Extract embeddings from support and query images
    2. Compute prototypes from support embeddings
    3. Classify query embeddings
    4. Combine with YOLO detections for final predictions
    """
    
    def __init__(
        self,
        model: nn.Module,
        proto_head: ProtoHead,
        obj_threshold: float = 0.25,
        device: str = "cuda",
    ) -> None:
        """
        Initialize the episodic classifier.
        
        Args:
            model: YOLOv5DualHead model for feature extraction
            proto_head: ProtoHead for classification
            obj_threshold: Objectness threshold for filtering detections
            device: Device to run inference on
        """
        self.model = model
        self.proto_head = proto_head
        self.obj_threshold = obj_threshold
        self.device = device
    
    def classify_episode(
        self,
        support_imgs: torch.Tensor,
        support_labels: torch.Tensor,
        query_imgs: torch.Tensor,
        class_ids: List[int],
    ) -> Dict[str, torch.Tensor]:
        """
        Classify objects in query images using support set.
        
        Args:
            support_imgs: Tensor[B_s, C, H, W] - Support images
            support_labels: Tensor[B_s] - Support labels
            query_imgs: Tensor[B_q, C, H, W] - Query images
            class_ids: List[int] - Class IDs in the episode
            
        Returns:
            Dictionary containing classification results
        """
        self.model.eval()
        
        with torch.no_grad():
            # Extract embeddings
            _, support_embeddings = self.model.extract_features(support_imgs)
            _, query_embeddings = self.model.extract_features(query_imgs)
            
            # Map support labels to episode indices (0 to N-1)
            label_to_idx = {cls_id: idx for idx, cls_id in enumerate(class_ids)}
            mapped_support_labels = torch.tensor(
                [label_to_idx[l.item()] for l in support_labels],
                dtype=torch.long,
                device=self.device,
            )
            
            # Classify
            result = self.proto_head(
                query_embeddings,
                support_embeddings,
                mapped_support_labels,
                num_classes=len(class_ids),
            )
        
        return result
    
    def combine_with_detections(
        self,
        yolo_detections: List[Dict[str, torch.Tensor]],
        proto_probs: torch.Tensor,
        proto_preds: torch.Tensor,
        class_ids: List[int],
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Combine YOLO detections with prototype classifications.
        
        Final class is determined by proto_head only if obj_score > threshold.
        
        Args:
            yolo_detections: List of YOLO detection dicts per image
            proto_probs: Tensor[B_q, N_classes] - Prototype probabilities
            proto_preds: Tensor[B_q] - Prototype predictions
            class_ids: List[int] - Class IDs in episode
            
        Returns:
            List of detection dicts with updated class labels
        """
        results = []
        
        for i, det in enumerate(yolo_detections):
            bboxes = det["bboxes"]
            scores = det["scores"]
            
            # Filter by objectness threshold
            valid_mask = scores > self.obj_threshold
            
            if valid_mask.sum() == 0:
                results.append({
                    "bboxes": torch.zeros(0, 4),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long),
                })
                continue
            
            # Get prototype prediction for this image
            pred_class_idx = proto_preds[i].item()
            pred_class_id = class_ids[pred_class_idx]
            pred_prob = proto_probs[i, pred_class_idx].item()
            
            # Update labels with prototype predictions
            valid_bboxes = bboxes[valid_mask]
            valid_scores = scores[valid_mask]
            valid_labels = torch.full_like(valid_scores, pred_class_id, dtype=torch.long)
            
            results.append({
                "bboxes": valid_bboxes,
                "scores": valid_scores,
                "labels": valid_labels,
                "proto_prob": pred_prob,
            })
        
        return results
