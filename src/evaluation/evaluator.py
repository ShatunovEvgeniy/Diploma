# === FILE: src/evaluation/evaluator.py ===
"""
Evaluation Manager for Few-Shot Object Detection.

This module provides comprehensive evaluation across multiple runs
with statistical analysis and result aggregation.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.evaluation.metrics import (
    compute_map,
    compute_precision_recall_f1,
    compute_drop_ratio,
    compute_adaptation_gain,
    compute_stability_index,
    compute_adaptivity_cost,
    statistical_test,
)


class EvaluationManager:
    """
    Manages evaluation of standard and FSL models.
    
    Supports:
    - Multiple evaluation runs for statistical validity
    - Comparison between standard and FSL approaches
    - Comprehensive metric computation
    - Result export to DataFrame and CSV
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.num_classes = num_classes
        self.class_names = class_names or ["airplane", "helicopter", "drone", "bird"]
        
        self.results: Dict[str, Any] = {}
    
    def evaluate_model(
        self,
        model_name: str,
        predictions: List[Dict],
        ground_truth: List[Dict],
    ) -> Dict[str, float]:
        """
        Evaluate a single model.
        
        Args:
            model_name: Name identifier for the model
            predictions: List of prediction dicts
            ground_truth: List of ground truth dicts
            
        Returns:
            Dictionary of metrics
        """
        # Compute mAP
        map_metrics = compute_map(
            predictions, ground_truth, self.num_classes
        )
        
        # Compute P/R/F1
        prf_metrics = compute_precision_recall_f1(
            predictions, ground_truth, self.num_classes
        )
        
        results = {
            "model": model_name,
            **map_metrics,
            **prf_metrics,
        }
        
        self.results[model_name] = results
        return results
    
    def run_multiple_evaluations(
        self,
        model_name: str,
        predictions_list: List[List[Dict]],
        ground_truth: List[Dict],
    ) -> Dict[str, Any]:
        """
        Run evaluation multiple times for statistical analysis.
        
        Args:
            model_name: Model identifier
            predictions_list: List of prediction sets (one per run)
            ground_truth: Ground truth (same for all runs)
            
        Returns:
            Dictionary with aggregated metrics
        """
        all_maps_50 = []
        all_maps_coco = []
        
        for i, predictions in enumerate(predictions_list):
            metrics = self.evaluate_model(f"{model_name}_run{i}", predictions, ground_truth)
            all_maps_50.append(metrics["mAP@0.5"])
            all_maps_coco.append(metrics["mAP@0.95"] if "mAP@0.95" in metrics else metrics["mAP@0.5:0.95"])
        
        # Aggregate statistics
        results = {
            "model": model_name,
            "mAP@0.5_mean": np.mean(all_maps_50),
            "mAP@0.5_std": np.std(all_maps_50),
            "mAP@0.5_min": np.min(all_maps_50),
            "mAP@0.5_max": np.max(all_maps_50),
            "stability_index": compute_stability_index(all_maps_50),
            "n_runs": len(predictions_list),
        }
        
        self.results[f"{model_name}_aggregate"] = results
        return results
    
    def compare_models(
        self,
        standard_results: Dict[str, List[float]],
        fsl_results: Dict[str, List[float]],
        oracle_results: Optional[Dict[str, List[float]]] = None,
        random_results: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Compare standard and FSL models with advanced metrics.
        
        Args:
            standard_results: Results from standard model (per-run mAP values)
            fsl_results: Results from FSL model
            oracle_results: Optional oracle baseline results
            random_results: Optional random baseline results
            
        Returns:
            Comparison metrics dictionary
        """
        std_maps = standard_results.get("mAP_runs", [])
        fsl_maps = fsl_results.get("mAP_runs", [])
        
        comparison = {
            "standard_mAP_mean": np.mean(std_maps),
            "standard_mAP_std": np.std(std_maps),
            "fsl_mAP_mean": np.mean(fsl_maps),
            "fsl_mAP_std": np.std(fsl_maps),
        }
        
        # Drop ratio
        comparison["drop_ratio"] = compute_drop_ratio(
            comparison["standard_mAP_mean"],
            comparison["fsl_mAP_mean"],
        )
        
        # Adaptation gain (if baselines provided)
        if oracle_results and random_results:
            oracle_map = np.mean(oracle_results.get("mAP_runs", [0]))
            random_map = np.mean(random_results.get("mAP_runs", [0]))
            
            comparison["adaptation_gain"] = compute_adaptation_gain(
                comparison["fsl_mAP_mean"],
                random_map,
                oracle_map,
            )
        
        # Statistical test
        if len(std_maps) == len(fsl_maps):
            stats = statistical_test(std_maps, fsl_maps)
            comparison.update(stats)
        
        self.results["comparison"] = comparison
        return comparison
    
    def compute_shot_analysis(
        self,
        shot_results: Dict[int, List[float]],
    ) -> pd.DataFrame:
        """
        Analyze performance across different shot counts.
        
        Args:
            shot_results: Dictionary mapping shot count -> list of mAP values
            
        Returns:
            DataFrame with shot analysis
        """
        data = []
        for n_shots, maps in sorted(shot_results.items()):
            data.append({
                "shots": n_shots,
                "mAP_mean": np.mean(maps),
                "mAP_std": np.std(maps),
                "mAP_min": np.min(maps),
                "mAP_max": np.max(maps),
                "stability": compute_stability_index(maps),
            })
        
        return pd.DataFrame(data)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert all results to a single DataFrame."""
        rows = []
        for name, metrics in self.results.items():
            row = {"name": name}
            row.update(metrics)
            rows.append(row)
        return pd.DataFrame(rows)
    
    def save_results(self, output_path: str) -> None:
        """Save results to CSV."""
        df = self.to_dataframe()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")
    
    def generate_report(self) -> str:
        """Generate a text report of results."""
        lines = ["=" * 60, "EVALUATION REPORT", "=" * 60, ""]
        
        for name, metrics in self.results.items():
            lines.append(f"Model: {name}")
            lines.append("-" * 40)
            for key, value in sorted(metrics.items()):
                if isinstance(value, float):
                    lines.append(f"  {key}: {value:.4f}")
                else:
                    lines.append(f"  {key}: {value}")
            lines.append("")
        
        lines.append("=" * 60)
        return "\n".join(lines)
