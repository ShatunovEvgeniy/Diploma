# === FILE: src/models/losses.py ===
"""
Loss Functions for Few-Shot Object Detection.

This module implements:
1. CIoU Loss - Complete IoU loss for bounding box regression
2. BCEWithLogitsLoss - Binary cross-entropy for objectness
3. CrossEntropyLoss - For standard classification
4. CombinedLossStandard - Combined loss for standard training
5. CombinedLossFSL - Combined loss for few-shot meta-training
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_iou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute Intersection over Union between predicted and target boxes.
    
    Args:
        pred_boxes: Tensor[N, 4] in (x_c, y_c, w, h) format
        target_boxes: Tensor[N, 4] in (x_c, y_c, w, h) format
        
    Returns:
        Tensor[N] - IoU values
    """
    # Convert to (x_min, y_min, x_max, y_max)
    pred_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
    pred_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
    pred_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
    pred_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2
    
    target_x1 = target_boxes[:, 0] - target_boxes[:, 2] / 2
    target_y1 = target_boxes[:, 1] - target_boxes[:, 3] / 2
    target_x2 = target_boxes[:, 0] + target_boxes[:, 2] / 2
    target_y2 = target_boxes[:, 1] + target_boxes[:, 3] / 2
    
    # Intersection
    inter_x1 = torch.max(pred_x1, target_x1)
    inter_y1 = torch.max(pred_y1, target_y1)
    inter_x2 = torch.min(pred_x2, target_x2)
    inter_y2 = torch.min(pred_y2, target_y2)
    
    inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
    inter_area = inter_w * inter_h
    
    # Union
    pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
    target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
    union_area = pred_area + target_area - inter_area
    
    # IoU
    iou = inter_area / (union_area + 1e-8)
    
    return iou


class CIoULoss(nn.Module):
    """
    Complete IoU (CIoU) Loss for bounding box regression.
    
    CIoU considers three factors:
    1. Overlap area (IoU)
    2. Center point distance
    3. Aspect ratio consistency
    
    Formula:
        CIoU = IoU - ρ²(b,b_gt)/c² - α·v
    
    where:
        - ρ is Euclidean distance between centers
        - c is diagonal of smallest enclosing box
        - v measures aspect ratio consistency
        - α = v / (1 - IoU + v)
    """
    
    def __init__(self, eps: float = 1e-7) -> None:
        """
        Initialize CIoU loss.
        
        Args:
            eps: Small constant for numerical stability
        """
        super().__init__()
        self.eps = eps
    
    def forward(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute CIoU loss.
        
        Args:
            pred_boxes: Tensor[N, 4] in (x_c, y_c, w, h) format
            target_boxes: Tensor[N, 4] in (x_c, y_c, w, h) format
            
        Returns:
            Scalar loss tensor
        """
        # Get IoU
        iou = compute_iou(pred_boxes, target_boxes)
        
        # Get center points
        pred_cx = pred_boxes[:, 0]
        pred_cy = pred_boxes[:, 1]
        target_cx = target_boxes[:, 0]
        target_cy = target_boxes[:, 1]
        
        # Center point distance squared
        center_dist_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2
        
        # Smallest enclosing box
        enc_x1 = torch.min(pred_boxes[:, 0] - pred_boxes[:, 2] / 2, 
                          target_boxes[:, 0] - target_boxes[:, 2] / 2)
        enc_y1 = torch.min(pred_boxes[:, 1] - pred_boxes[:, 3] / 2,
                          target_boxes[:, 1] - target_boxes[:, 3] / 2)
        enc_x2 = torch.max(pred_boxes[:, 0] + pred_boxes[:, 2] / 2,
                          target_boxes[:, 0] + target_boxes[:, 2] / 2)
        enc_y2 = torch.max(pred_boxes[:, 1] + pred_boxes[:, 3] / 2,
                          target_boxes[:, 1] + target_boxes[:, 3] / 2)
        
        # Diagonal of enclosing box squared
        enc_diag_sq = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2
        
        # Center point distance penalty
        rho_term = center_dist_sq / (enc_diag_sq + self.eps)
        
        # Aspect ratio consistency
        pred_ar = pred_boxes[:, 2] / (pred_boxes[:, 3] + self.eps)
        target_ar = target_boxes[:, 2] / (target_boxes[:, 3] + self.eps)
        
        v = (4 / (torch.pi ** 2)) * (torch.atan(pred_ar) - torch.atan(target_ar)) ** 2
        
        # Alpha weight for aspect ratio
        alpha = v / (1 - iou + v + self.eps)
        
        # CIoU
        ciou = iou - rho_term - alpha * v
        
        # Loss is 1 - CIoU (to minimize)
        loss = (1 - ciou).mean()
        
        return loss


class BCEWithLogitsLoss(nn.Module):
    """
    Binary Cross-Entropy loss with logits for objectness prediction.
    
    Includes optional positive/negative weighting for handling class imbalance.
    """
    
    def __init__(
        self,
        pos_weight: float = 1.0,
        neg_weight: float = 1.0,
        reduction: str = "mean",
    ) -> None:
        """
        Initialize BCE loss.
        
        Args:
            pos_weight: Weight for positive samples
            neg_weight: Weight for negative samples
            reduction: Reduction method ('mean', 'sum', or 'none')
        """
        super().__init__()
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight
        self.reduction = reduction
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute BCE loss.
        
        Args:
            logits: Tensor of raw logits
            targets: Tensor of binary targets (0 or 1)
            
        Returns:
            Loss tensor
        """
        # Apply weights
        weights = torch.where(targets == 1, self.pos_weight, self.neg_weight)
        
        # BCE with logits
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        
        # Apply weights
        weighted_bce = bce * weights
        
        # Reduce
        if self.reduction == "mean":
            return weighted_bce.mean()
        elif self.reduction == "sum":
            return weighted_bce.sum()
        else:
            return weighted_bce


class CombinedLossStandard(nn.Module):
    """
    Combined loss for standard YOLOv5 training.
    
    L_standard = λ1*L_obj + λ2*L_cls + λ3*L_box
    
    where:
        - L_obj: Objectness loss (BCE)
        - L_cls: Classification loss (CrossEntropy)
        - L_box: Box regression loss (CIoU)
    """
    
    def __init__(
        self,
        lambda_obj: float = 1.0,
        lambda_cls: float = 1.0,
        lambda_box: float = 1.0,
        num_classes: int = 4,
    ) -> None:
        """
        Initialize combined loss.
        
        Args:
            lambda_obj: Weight for objectness loss
            lambda_cls: Weight for classification loss
            lambda_box: Weight for box loss
            num_classes: Number of object classes
        """
        super().__init__()
        
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls
        self.lambda_box = lambda_box
        
        self.obj_loss_fn = BCEWithLogitsLoss(pos_weight=1.0, neg_weight=0.25)
        self.cls_loss_fn = nn.CrossEntropyLoss()
        self.box_loss_fn = CIoULoss()
        
        self.num_classes = num_classes
    
    def forward(
        self,
        detections: List[torch.Tensor],
        target_bboxes: List[torch.Tensor],
        target_labels: List[torch.Tensor],
        obj_targets: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            detections: List of detection tensors from model
            target_bboxes: List of target boxes per image
            target_labels: List of target labels per image
            obj_targets: List of objectness targets per anchor
            
        Returns:
            Dictionary containing:
                - total_loss: Combined loss
                - obj_loss: Objectness loss component
                - cls_loss: Classification loss component
                - box_loss: Box regression loss component
        """
        total_obj_loss = 0
        total_cls_loss = 0
        total_box_loss = 0
        n_samples = len(detections)
        
        for scale_idx, det in enumerate(detections):
            B, _, H, W = det.shape
            
            # Reshape predictions
            det = det.permute(0, 2, 3, 1).reshape(B, -1, 5 + self.num_classes)
            
            pred_boxes = det[..., :4]  # [B, N, 4]
            pred_obj = det[..., 4]     # [B, N]
            pred_cls = det[..., 5:]    # [B, N, num_classes]
            
            # Get targets for this scale (simplified - in practice need anchor matching)
            # This is a simplified version; full implementation needs proper anchor assignment
            
            # For demonstration, compute loss on positive samples only
            if scale_idx < len(obj_targets):
                obj_tgt = obj_targets[scale_idx]
                
                # Objectness loss
                if obj_tgt.numel() > 0:
                    obj_loss = self.obj_loss_fn(pred_obj.flatten(), obj_tgt.flatten())
                    total_obj_loss += obj_loss
                
                # Box and classification loss for positive samples
                pos_mask = obj_tgt > 0.5
                if pos_mask.sum() > 0 and scale_idx < len(target_bboxes):
                    # Get positive predictions
                    pos_pred_boxes = pred_boxes[pos_mask]
                    pos_pred_cls = pred_cls[pos_mask]
                    
                    # Match with targets (simplified)
                    if len(target_bboxes[scale_idx]) > 0:
                        tgt_boxes = target_bboxes[scale_idx].to(pred_boxes.device)
                        tgt_labels = target_labels[scale_idx].to(pred_cls.device)
                        
                        # Repeat targets to match predictions (simplified matching)
                        n_pos = pos_pred_boxes.size(0)
                        if n_pos > 0 and len(tgt_boxes) > 0:
                            # Assign targets cyclically
                            tgt_idx = torch.arange(n_pos, device=pos_pred_boxes.device) % len(tgt_boxes)
                            matched_boxes = tgt_boxes[tgt_idx]
                            matched_labels = tgt_labels[tgt_idx]
                            
                            # Box loss
                            box_loss = self.box_loss_fn(pos_pred_boxes, matched_boxes)
                            total_box_loss += box_loss
                            
                            # Classification loss
                            cls_loss = self.cls_loss_fn(pos_pred_cls, matched_labels)
                            total_cls_loss += cls_loss
        
        # Combine losses
        total_loss = (
            self.lambda_obj * total_obj_loss +
            self.lambda_cls * total_cls_loss +
            self.lambda_box * total_box_loss
        )
        
        return {
            "total_loss": total_loss,
            "obj_loss": total_obj_loss,
            "cls_loss": total_cls_loss,
            "box_loss": total_box_loss,
        }


class CombinedLossFSL(nn.Module):
    """
    Combined loss for Few-Shot meta-training.
    
    L_fsl = λ1*L_obj + λ2*L_box + λ3*L_proto
    
    where:
        - L_obj: Objectness loss (BCE)
        - L_box: Box regression loss (CIoU)
        - L_proto: Prototype classification loss (NLL)
    """
    
    def __init__(
        self,
        lambda_obj: float = 1.0,
        lambda_box: float = 1.0,
        lambda_proto: float = 0.5,
        proto_temperature: float = 1.0,
    ) -> None:
        """
        Initialize FSL combined loss.
        
        Args:
            lambda_obj: Weight for objectness loss
            lambda_box: Weight for box loss
            lambda_proto: Weight for prototype loss
            proto_temperature: Temperature for prototype softmax
        """
        super().__init__()
        
        self.lambda_obj = lambda_obj
        self.lambda_box = lambda_box
        self.lambda_proto = lambda_proto
        
        self.obj_loss_fn = BCEWithLogitsLoss(pos_weight=1.0, neg_weight=0.25)
        self.box_loss_fn = CIoULoss()
        self.proto_temperature = proto_temperature
    
    def forward(
        self,
        detections: List[torch.Tensor],
        target_bboxes: List[torch.Tensor],
        target_labels: List[torch.Tensor],
        obj_targets: List[torch.Tensor],
        query_probs: Optional[torch.Tensor] = None,
        query_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined FSL loss.
        
        Args:
            detections: List of detection tensors from model
            target_bboxes: List of target boxes per image
            target_labels: List of target labels per image
            obj_targets: List of objectness targets
            query_probs: Query class probabilities from proto head
            query_labels: Query ground truth labels
            
        Returns:
            Dictionary containing:
                - total_loss: Combined loss
                - obj_loss: Objectness loss
                - box_loss: Box loss
                - proto_loss: Prototype classification loss
        """
        # Compute localization losses (same as standard)
        loc_losses = self._compute_localization_losses(
            detections, target_bboxes, target_labels, obj_targets
        )
        
        # Compute prototype loss
        proto_loss = torch.tensor(0.0, device=detections[0].device)
        if query_probs is not None and query_labels is not None:
            # Negative log-likelihood: -log(p[y])
            nll = -torch.log(
                query_probs.gather(1, query_labels.unsqueeze(1)).squeeze(1) + 1e-8
            )
            proto_loss = nll.mean()
        
        # Combine losses
        total_loss = (
            self.lambda_obj * loc_losses["obj_loss"] +
            self.lambda_box * loc_losses["box_loss"] +
            self.lambda_proto * proto_loss
        )
        
        return {
            "total_loss": total_loss,
            "obj_loss": loc_losses["obj_loss"],
            "box_loss": loc_losses["box_loss"],
            "proto_loss": proto_loss,
        }
    
    def _compute_localization_losses(
        self,
        detections: List[torch.Tensor],
        target_bboxes: List[torch.Tensor],
        target_labels: List[torch.Tensor],
        obj_targets: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute objectness and box losses."""
        total_obj_loss = 0
        total_box_loss = 0
        
        for scale_idx, det in enumerate(detections):
            B, _, H, W = det.shape
            
            # Reshape predictions
            det = det.permute(0, 2, 3, 1).reshape(B, -1, 5)  # Only need boxes and obj
            pred_boxes = det[..., :4]
            pred_obj = det[..., 4]
            
            # Objectness loss
            if scale_idx < len(obj_targets):
                obj_tgt = obj_targets[scale_idx]
                if obj_tgt.numel() > 0:
                    obj_loss = self.obj_loss_fn(pred_obj.flatten(), obj_tgt.flatten())
                    total_obj_loss += obj_loss
                
                # Box loss for positive samples
                pos_mask = obj_tgt > 0.5
                if pos_mask.sum() > 0 and scale_idx < len(target_bboxes):
                    pos_pred_boxes = pred_boxes[pos_mask]
                    tgt_boxes = target_bboxes[scale_idx].to(pred_boxes.device)
                    
                    if len(tgt_boxes) > 0:
                        n_pos = pos_pred_boxes.size(0)
                        tgt_idx = torch.arange(n_pos, device=pos_pred_boxes.device) % len(tgt_boxes)
                        matched_boxes = tgt_boxes[tgt_idx]
                        
                        box_loss = self.box_loss_fn(pos_pred_boxes, matched_boxes)
                        total_box_loss += box_loss
        
        return {
            "obj_loss": total_obj_loss,
            "box_loss": total_box_loss,
        }
