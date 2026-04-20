# === FILE: src/evaluation/metrics.py ===
"""
Evaluation Metrics for Few-Shot Object Detection.

This module implements comprehensive metrics including:
- mAP@0.5 and mAP@0.5:0.95 (COCO protocol)
- Precision, Recall, F1-score
- Drop ratio, Adaptation gain, Stability index
- Adaptivity Cost (AC)
- Statistical significance tests
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import stats


def compute_iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """
    Compute IoU matrix between predicted and ground truth boxes.
    
    Args:
        pred_boxes: Array [N, 4] in (x_min, y_min, x_max, y_max) format
        gt_boxes: Array [M, 4] in same format
        
    Returns:
        IoU matrix [N, M]
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)))
    
    # Expand dimensions for broadcasting
    pred_x1 = pred_boxes[:, 0:1]
    pred_y1 = pred_boxes[:, 1:2]
    pred_x2 = pred_boxes[:, 2:3]
    pred_y2 = pred_boxes[:, 3:4]
    
    gt_x1 = gt_boxes[:, 0:1].T
    gt_y1 = gt_boxes[:, 1:2].T
    gt_x2 = gt_boxes[:, 2:3].T
    gt_y2 = gt_boxes[:, 3:4].T
    
    # Intersection
    inter_x1 = np.maximum(pred_x1, gt_x1)
    inter_y1 = np.maximum(pred_y1, gt_y1)
    inter_x2 = np.minimum(pred_x2, gt_x2)
    inter_y2 = np.minimum(pred_y2, gt_y2)
    
    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter_area = inter_w * inter_h
    
    # Union
    pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
    gt_area = (gt_x2 - gt_x1) * (gt_y2 - gt_y1)
    union_area = pred_area + gt_area - inter_area
    
    # IoU
    iou = inter_area / (union_area + 1e-8)
    
    return iou


def compute_ap_at_iou(
    predictions: List[Dict],
    ground_truth: List[Dict],
    iou_threshold: float,
    num_classes: int,
) -> Dict[int, float]:
    """
    Compute Average Precision at a specific IoU threshold.
    
    Args:
        predictions: List of prediction dicts per image
        ground_truth: List of ground truth dicts per image
        iou_threshold: IoU threshold for matching
        num_classes: Number of classes
        
    Returns:
        Dictionary mapping class_id -> AP
    """
    ap_per_class = {}
    
    for class_id in range(num_classes):
        # Collect all predictions and ground truths for this class
        all_scores = []
        all_tp = []
        
        gt_matched = [set() for _ in range(len(ground_truth))]
        
        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truth)):
            # Get predictions for this class
            pred_mask = pred["labels"] == class_id
            pred_bboxes = pred["bboxes"][pred_mask].cpu().numpy() if isinstance(pred["bboxes"], torch.Tensor) else pred["bboxes"][pred_mask]
            pred_scores = pred["scores"][pred_mask].cpu().numpy() if isinstance(pred["scores"], torch.Tensor) else pred["scores"][pred_mask]
            
            # Get ground truth for this class
            gt_mask = gt["labels"] == class_id
            gt_bboxes = gt["bboxes"][gt_mask].cpu().numpy() if isinstance(gt["bboxes"], torch.Tensor) else gt["bboxes"][gt_mask]
            
            # Sort predictions by score descending
            sorted_indices = np.argsort(-pred_scores)
            
            for idx in sorted_indices:
                bbox = pred_bboxes[idx:idx+1]
                score = pred_scores[idx]
                
                all_scores.append(score)
                
                if len(gt_bboxes) == 0:
                    all_tp.append(0)
                    continue
                
                # Compute IoU with all GT boxes
                ious = compute_iou_matrix(bbox, gt_bboxes)[0]
                best_iou = ious.max()
                best_gt_idx = ious.argmax()
                
                if best_iou >= iou_threshold and best_gt_idx not in gt_matched[img_idx]:
                    all_tp.append(1)
                    gt_matched[img_idx].add(best_gt_idx)
                else:
                    all_tp.append(0)
        
        if len(all_scores) == 0:
            ap_per_class[class_id] = 0.0
            continue
        
        # Sort by score
        all_scores = np.array(all_scores)
        all_tp = np.array(all_tp)
        sorted_indices = np.argsort(-all_scores)
        all_tp = all_tp[sorted_indices]
        
        # Compute precision-recall curve
        n_pos = all_tp.sum()
        if n_pos == 0:
            ap_per_class[class_id] = 0.0
            continue
        
        tp_cumsum = np.cumsum(all_tp)
        precision = tp_cumsum / np.arange(1, len(all_tp) + 1)
        recall = tp_cumsum / n_pos
        
        # Compute AP using 11-point interpolation (VOC style)
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11
        
        ap_per_class[class_id] = ap
    
    return ap_per_class


def compute_map(
    predictions: List[Dict],
    ground_truth: List[Dict],
    num_classes: int,
    iou_thresholds: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute mAP metrics.
    
    Args:
        predictions: List of prediction dicts
        ground_truth: List of ground truth dicts
        num_classes: Number of classes
        iou_thresholds: List of IoU thresholds (default: COCO thresholds)
        
    Returns:
        Dictionary with mAP metrics
    """
    if iou_thresholds is None:
        iou_thresholds = list(np.arange(0.5, 0.96, 0.05))
    
    results = {}
    
    # mAP@0.5
    ap_at_50 = compute_ap_at_iou(predictions, ground_truth, 0.5, num_classes)
    results["mAP@0.5"] = np.mean(list(ap_at_50.values()))
    
    # mAP@0.5:0.95 (COCO)
    all_aps = []
    for iou_thresh in iou_thresholds:
        ap_dict = compute_ap_at_iou(predictions, ground_truth, iou_thresh, num_classes)
        all_aps.extend(ap_dict.values())
    
    results["mAP@0.5:0.95"] = np.mean(all_aps)
    
    # Per-class mAP@0.5
    for class_id, ap in ap_at_50.items():
        results[f"AP@0.5_class{class_id}"] = ap
    
    return results


def compute_precision_recall_f1(
    predictions: List[Dict],
    ground_truth: List[Dict],
    num_classes: int,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute Precision, Recall, and F1-score.
    
    Args:
        predictions: List of prediction dicts
        ground_truth: List of ground truth dicts
        num_classes: Number of classes
        iou_threshold: IoU threshold for matching
        
    Returns:
        Dictionary with P/R/F1 metrics
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for pred, gt in zip(predictions, ground_truth):
        pred_bboxes = pred["bboxes"].cpu().numpy() if isinstance(pred["bboxes"], torch.Tensor) else pred["bboxes"]
        gt_bboxes = gt["bboxes"].cpu().numpy() if isinstance(gt["bboxes"], torch.Tensor) else gt["bboxes"]
        
        if len(pred_bboxes) == 0 and len(gt_bboxes) == 0:
            continue
        
        if len(pred_bboxes) == 0:
            total_fn += len(gt_bboxes)
            continue
        
        if len(gt_bboxes) == 0:
            total_fp += len(pred_bboxes)
            continue
        
        # Compute IoU matrix
        ious = compute_iou_matrix(pred_bboxes, gt_bboxes)
        
        # Match predictions to ground truth
        matched_gt = set()
        for pred_idx in range(len(pred_bboxes)):
            if len(matched_gt) == len(gt_bboxes):
                break
            
            best_iou = ious[pred_idx].max()
            best_gt_idx = ious[pred_idx].argmax()
            
            if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
                total_tp += 1
                matched_gt.add(best_gt_idx)
            else:
                total_fp += 1
        
        total_fn += len(gt_bboxes) - len(matched_gt)
    
    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def compute_drop_ratio(map_standard: float, map_fsl: float) -> float:
    """
    Compute Drop Ratio between standard and FSL models.
    
    Drop ratio = (mAP_std - mAP_FSL) / mAP_std × 100%
    
    Args:
        map_standard: mAP of standard model
        map_fsl: mAP of FSL model
        
    Returns:
        Drop ratio percentage
    """
    if map_standard == 0:
        return 0.0
    return ((map_standard - map_fsl) / map_standard) * 100


def compute_adaptation_gain(
    map_fsl: float,
    map_rand: float,
    map_oracle: float,
) -> float:
    """
    Compute Adaptation Gain metric.
    
    Adaptation gain = (mAP_FSL - mAP_rand) / (mAP_oracle - mAP_rand) × 100%
    
    Args:
        map_fsl: mAP of FSL model
        map_rand: mAP of random baseline
        map_oracle: mAP of oracle (fully supervised) baseline
        
    Returns:
        Adaptation gain percentage
    """
    denominator = map_oracle - map_rand
    if denominator == 0:
        return 0.0
    return ((map_fsl - map_rand) / denominator) * 100


def compute_stability_index(map_runs: List[float]) -> float:
    """
    Compute Stability Index (standard deviation across runs).
    
    Args:
        map_runs: List of mAP values from multiple runs
        
    Returns:
        Standard deviation of mAP
    """
    return np.std(map_runs)


def compute_adaptivity_cost(
    delta_map_base: float,
    delta_map_novel: float,
) -> float:
    """
    Compute Adaptivity Cost (AC).
    
    AC = (ΔmAP_base / ΔmAP_novel) × 100%
    
    Measures the trade-off between base class performance drop
    and novel class performance gain.
    
    Args:
        delta_map_base: Change in base class mAP
        delta_map_novel: Change in novel class mAP
        
    Returns:
        Adaptivity Cost percentage
    """
    if delta_map_novel == 0:
        return float('inf') if delta_map_base > 0 else 0.0
    return (delta_map_base / delta_map_novel) * 100


def statistical_test(
    scores_method_a: List[float],
    scores_method_b: List[float],
    test_type: str = "paired",
) -> Dict[str, float]:
    """
    Perform statistical significance test between two methods.
    
    Args:
        scores_method_a: Scores from method A
        scores_method_b: Scores from method B
        test_type: Type of test ('paired' or 'unpaired')
        
    Returns:
        Dictionary with test statistics and p-value
    """
    if len(scores_method_a) != len(scores_method_b):
        raise ValueError("Score lists must have same length")
    
    if test_type == "paired":
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(scores_method_a, scores_method_b)
    else:
        # Independent t-test
        t_stat, p_value = stats.ttest_ind(scores_method_a, scores_method_b)
    
    # Also compute Wilcoxon signed-rank test (non-parametric)
    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(scores_method_a, scores_method_b)
    
    return {
        "t_statistic": t_stat,
        "p_value_ttest": p_value,
        "wilcoxon_statistic": wilcoxon_stat,
        "p_value_wilcoxon": wilcoxon_p,
        "significant_at_0.05": p_value < 0.05,
        "significant_at_0.01": p_value < 0.01,
    }


def compute_inference_time(
    model,
    input_tensor: torch.Tensor,
    n_runs: int = 100,
    warmup: int = 10,
) -> Dict[str, float]:
    """
    Measure model inference time.
    
    Args:
        model: Model to benchmark
        input_tensor: Input tensor for inference
        n_runs: Number of timing runs
        warmup: Number of warmup runs
        
    Returns:
        Dictionary with timing statistics
    """
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    
    # Warmup
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        # Timing runs
        times = []
        for _ in range(n_runs):
            start = time.time()
            _ = model(input_tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.time()
            times.append((end - start) * 1000)  # Convert to ms
    
    return {
        "mean_ms": np.mean(times),
        "std_ms": np.std(times),
        "min_ms": np.min(times),
        "max_ms": np.max(times),
        "fps": 1000 / np.mean(times),
    }


def count_model_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Estimate model size in MB (assuming float32)
    model_size_mb = total_params * 4 / (1024 ** 2)
    
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "model_size_mb": model_size_mb,
    }


import time
import torch.nn as nn
