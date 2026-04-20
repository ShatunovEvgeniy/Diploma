# === FILE: src/evaluation/visualizer.py ===
"""
Visualization Tools for Few-Shot Object Detection.

This module provides visualization functions for:
- PR curves
- mAP vs K-shot saturation curves
- Confusion matrices
- t-SNE feature projections
- Detection visualizations
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def plot_pr_curves(
    predictions: List[Dict],
    ground_truth: List[Dict],
    num_classes: int,
    class_names: List[str],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot Precision-Recall curves for each class.
    
    Args:
        predictions: List of prediction dicts
        ground_truth: List of ground truth dicts
        num_classes: Number of classes
        class_names: Names of classes
        output_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    from src.evaluation.metrics import compute_iou_matrix
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    
    for class_id in range(num_classes):
        ax = axes[class_id]
        
        # Collect predictions and GT for this class
        all_scores = []
        all_tp = []
        gt_matched = [set() for _ in range(len(ground_truth))]
        
        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truth)):
            pred_mask = pred["labels"] == class_id
            pred_bboxes = pred["bboxes"][pred_mask].cpu().numpy() if isinstance(pred["bboxes"], torch.Tensor) else pred["bboxes"][pred_mask]
            pred_scores = pred["scores"][pred_mask].cpu().numpy() if isinstance(pred["scores"], torch.Tensor) else pred["scores"][pred_mask]
            
            gt_mask = gt["labels"] == class_id
            gt_bboxes = gt["bboxes"][gt_mask].cpu().numpy() if isinstance(gt["bboxes"], torch.Tensor) else gt["bboxes"][gt_mask]
            
            sorted_indices = np.argsort(-pred_scores)
            
            for idx in sorted_indices:
                bbox = pred_bboxes[idx:idx+1]
                score = pred_scores[idx]
                all_scores.append(score)
                
                if len(gt_bboxes) == 0:
                    all_tp.append(0)
                    continue
                
                ious = compute_iou_matrix(bbox, gt_bboxes)[0]
                best_iou = ious.max()
                best_gt_idx = ious.argmax()
                
                if best_iou >= 0.5 and best_gt_idx not in gt_matched[img_idx]:
                    all_tp.append(1)
                    gt_matched[img_idx].add(best_gt_idx)
                else:
                    all_tp.append(0)
        
        if len(all_scores) > 0:
            all_scores = np.array(all_scores)
            all_tp = np.array(all_tp)
            sorted_indices = np.argsort(-all_scores)
            all_tp = all_tp[sorted_indices]
            
            n_pos = all_tp.sum()
            if n_pos > 0:
                tp_cumsum = np.cumsum(all_tp)
                precision = tp_cumsum / np.arange(1, len(all_tp) + 1)
                recall = tp_cumsum / n_pos
                
                ax.plot(recall, precision, color=colors[class_id], linewidth=2, label=f"{class_names[class_id]}")
                ax.fill_between(recall, precision, alpha=0.3, color=colors[class_id])
        
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title(f"PR Curve - {class_names[class_id]}", fontsize=14)
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1.05])
        ax.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"PR curves saved to {output_path}")
    
    return fig


def plot_shot_saturation_curve(
    shot_results: Dict[int, List[float]],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot mAP vs number of shots (saturation curve).
    
    Args:
        shot_results: Dictionary mapping shot count -> list of mAP values
        output_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    shots = sorted(shot_results.keys())
    means = [np.mean(shot_results[s]) for s in shots]
    stds = [np.std(shot_results[s]) for s in shots]
    
    ax.errorbar(shots, means, yerr=stds, marker='o', markersize=8, 
                capsize=5, linestyle='-', linewidth=2, color='steelblue')
    ax.fill_between(shots, 
                    np.array(means) - np.array(stds),
                    np.array(means) + np.array(stds),
                    alpha=0.3, color='steelblue')
    
    ax.set_xlabel("Number of Shots (K)", fontsize=14)
    ax.set_ylabel("mAP@0.5", fontsize=14)
    ax.set_title("Few-Shot Performance vs Support Set Size", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(shots)
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saturation curve saved to {output_path}")
    
    return fig


def plot_confusion_matrix(
    predictions: List[Dict],
    ground_truth: List[Dict],
    class_names: List[str],
    iou_threshold: float = 0.5,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot confusion matrix for classification results.
    
    Args:
        predictions: List of prediction dicts
        ground_truth: List of ground truth dicts
        class_names: Names of classes
        iou_threshold: IoU threshold for matching
        output_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    from src.evaluation.metrics import compute_iou_matrix
    
    num_classes = len(class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int32)
    
    for pred, gt in zip(predictions, ground_truth):
        pred_bboxes = pred["bboxes"].cpu().numpy() if isinstance(pred["bboxes"], torch.Tensor) else pred["bboxes"]
        pred_labels = pred["labels"].cpu().numpy() if isinstance(pred["labels"], torch.Tensor) else pred["labels"]
        gt_bboxes = gt["bboxes"].cpu().numpy() if isinstance(gt["bboxes"], torch.Tensor) else gt["bboxes"]
        gt_labels = gt["labels"].cpu().numpy() if isinstance(gt["labels"], torch.Tensor) else gt["labels"]
        
        if len(pred_bboxes) == 0 or len(gt_bboxes) == 0:
            continue
        
        ious = compute_iou_matrix(pred_bboxes, gt_bboxes)
        matched_gt = set()
        
        for pred_idx in range(len(pred_bboxes)):
            best_iou = ious[pred_idx].max()
            best_gt_idx = ious[pred_idx].argmax()
            
            if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
                pred_cls = pred_labels[pred_idx]
                gt_cls = gt_labels[best_gt_idx]
                if pred_cls < num_classes and gt_cls < num_classes:
                    confusion[gt_cls, pred_cls] += 1
                matched_gt.add(best_gt_idx)
    
    # Normalize by rows
    row_sums = confusion.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    confusion_norm = confusion.astype(float) / row_sums
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(confusion_norm, cmap=plt.cm.Blues)
    
    # Add colorbar
    plt.colorbar(im, ax=ax, label="Proportion")
    
    # Set ticks and labels
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    
    # Add text annotations
    for i in range(num_classes):
        for j in range(num_classes):
            text = f"{confusion[i, j]}\n({confusion_norm[i, j]:.2f})"
            ax.text(j, i, text, ha="center", va="center", 
                   color="white" if confusion_norm[i, j] > 0.5 else "black")
    
    ax.set_xlabel("Predicted Class", fontsize=12)
    ax.set_ylabel("True Class", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Confusion matrix saved to {output_path}")
    
    return fig


def plot_tsne_projection(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
    prototypes: Optional[torch.Tensor] = None,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot t-SNE projection of embeddings with prototypes.
    
    Args:
        embeddings: Tensor [N, D] of embeddings
        labels: Tensor [N] of class labels
        class_names: Names of classes
        prototypes: Optional tensor [C, D] of class prototypes
        output_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("scikit-learn required for t-SNE. Install with: pip install scikit-learn")
        return None
    
    # Convert to numpy
    embeddings_np = embeddings.cpu().numpy()
    labels_np = labels.cpu().numpy()
    
    # Run t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings_np) - 1))
    embeddings_2d = tsne.fit_transform(embeddings_np)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    num_classes = len(class_names)
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    
    for class_id in range(num_classes):
        mask = labels_np == class_id
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                  c=[colors[class_id]], label=class_names[class_id],
                  alpha=0.6, s=50, edgecolors='w', linewidth=0.5)
    
    # Plot prototypes if provided
    if prototypes is not None:
        prototypes_np = prototypes.cpu().numpy()
        prototypes_2d = tsne.fit_transform(prototypes_np)
        ax.scatter(prototypes_2d[:, 0], prototypes_2d[:, 1],
                  c='red', marker='X', s=200, label='Prototypes',
                  edgecolors='black', linewidth=2)
    
    ax.legend(loc="best", fontsize=10)
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
    ax.set_title("t-SNE Projection of Feature Embeddings", fontsize=14)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"t-SNE plot saved to {output_path}")
    
    return fig


def visualize_detections(
    image: np.ndarray,
    detections: Dict,
    ground_truth: Optional[Dict] = None,
    class_names: Optional[List[str]] = None,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Visualize detections on an image.
    
    Args:
        image: Image array (H, W, C) in RGB
        detections: Detection dict with bboxes, scores, labels
        ground_truth: Optional ground truth dict
        class_names: Optional class names
        output_path: Optional path to save image
        
    Returns:
        Image with visualized detections
    """
    import cv2
    
    vis_image = image.copy()
    h, w = vis_image.shape[:2]
    
    class_names = class_names or ["airplane", "helicopter", "drone", "bird"]
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    
    # Draw ground truth (green)
    if ground_truth is not None:
        gt_bboxes = ground_truth["bboxes"].cpu().numpy() if isinstance(ground_truth["bboxes"], torch.Tensor) else ground_truth["bboxes"]
        gt_labels = ground_truth["labels"].cpu().numpy() if isinstance(ground_truth["labels"], torch.Tensor) else ground_truth["labels"]
        
        for bbox, label in zip(gt_bboxes, gt_labels):
            x_min, y_min, x_max, y_max = bbox * np.array([w, h, w, h])
            x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])
            
            cv2.rectangle(vis_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.putText(vis_image, f"GT: {class_names[label]}", (x_min, y_min - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Draw predictions (red/blue based on confidence)
    det_bboxes = detections["bboxes"].cpu().numpy() if isinstance(detections["bboxes"], torch.Tensor) else detections["bboxes"]
    det_scores = detections["scores"].cpu().numpy() if isinstance(detections["scores"], torch.Tensor) else detections["scores"]
    det_labels = detections["labels"].cpu().numpy() if isinstance(detections["labels"], torch.Tensor) else detections["labels"]
    
    for bbox, score, label in zip(det_bboxes, det_scores, det_labels):
        x_min, y_min, x_max, y_max = bbox * np.array([w, h, w, h])
        x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])
        
        color = tuple(map(int, np.array(colors[label % len(colors)])[:3] * 255))
        cv2.rectangle(vis_image, (x_min, y_min), (x_max, y_max), color, 2)
        cv2.putText(vis_image, f"{class_names[label]}: {score:.2f}", (x_min, y_min - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
        print(f"Detection visualization saved to {output_path}")
    
    return vis_image
