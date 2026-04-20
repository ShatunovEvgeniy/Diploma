# === FILE: src/utils/config.py ===
"""
Configuration Management for Few-Shot Object Detection.

This module provides configuration loading and validation using OmegaConf
and Pydantic for type-safe configuration management.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Dictionary containing configuration parameters
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file is invalid YAML
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        
        if config is None:
            config = {}
        
        return config
    
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in config file: {e}")


def load_configs(config_paths: List[str]) -> Dict[str, Any]:
    """
    Load and merge multiple configuration files.
    
    Later configs override earlier ones.
    
    Args:
        config_paths: List of paths to YAML configuration files
        
    Returns:
        Merged dictionary containing all configuration parameters
    """
    merged_config = {}
    
    for path in config_paths:
        config = load_config(path)
        merged_config = deep_merge(merged_config, config)
    
    return merged_config


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge two dictionaries.
    
    Args:
        base: Base dictionary
        override: Dictionary with values to override
        
    Returns:
        Merged dictionary
    """
    result = base.copy()
    
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result


def validate_config(config: Dict[str, Any], schema: Optional[Dict[str, Any]] = None) -> bool:
    """
    Validate configuration against a schema or basic rules.
    
    Args:
        config: Configuration dictionary to validate
        schema: Optional schema dictionary specifying required fields and types
        
    Returns:
        True if validation passes
        
    Raises:
        ValueError: If validation fails
    """
    # Basic validation rules
    required_fields = {
        "standard_train": ["optimizer", "training", "model"],
        "fsl_meta_train": ["episodic", "optimizer", "training"],
        "fsl_adaptation": ["adaptation", "model"],
    }
    
    # Check for common required fields based on config type detection
    if "episodic" in config:
        # FSL meta-training config
        if "ways" not in config.get("episodic", {}):
            raise ValueError("FSL config must specify 'episodic.ways'")
        if "shots" not in config.get("episodic", {}):
            raise ValueError("FSL config must specify 'episodic.shots'")
    
    if "optimizer" in config:
        opt = config["optimizer"]
        if "lr" not in opt:
            raise ValueError("Optimizer must specify learning rate 'lr'")
        if opt["lr"] <= 0:
            raise ValueError("Learning rate must be positive")
    
    if "training" in config:
        train = config["training"]
        if "batch_size" in train and train["batch_size"] <= 0:
            raise ValueError("Batch size must be positive")
        if "epochs" in train and train["epochs"] <= 0:
            raise ValueError("Number of epochs must be positive")
    
    if "model" in config:
        model = config["model"]
        if "feature_dim" in model and model["feature_dim"] <= 0:
            raise ValueError("Feature dimension must be positive")
    
    # Validate augmentation config if present
    if "augmentations" in config:
        aug = config["augmentations"]
        if isinstance(aug, dict):
            if "config_file" in aug:
                aug_config_path = Path(aug["config_file"])
                if not aug_config_path.exists():
                    raise ValueError(f"Augmentation config not found: {aug_config_path}")
    
    return True


def get_config_defaults() -> Dict[str, Any]:
    """
    Get default configuration values.
    
    Returns:
        Dictionary with default configuration
    """
    return {
        "experiment_name": "default_experiment",
        "seed": 42,
        "device": "cuda",
        "mixed_precision": True,
        
        "dataset": {
            "root_dir": "./data/AOD4",
            "input_size": 640,
            "classes": ["airplane", "helicopter", "drone", "bird"],
        },
        
        "model": {
            "backbone": "yolov5m",
            "feature_dim": 256,
            "pretrained": True,
        },
        
        "optimizer": {
            "type": "AdamW",
            "lr": 0.001,
            "weight_decay": 5e-4,
            "betas": [0.9, 0.999],
        },
        
        "training": {
            "batch_size": 16,
            "epochs": 100,
            "num_workers": 8,
        },
        
        "loss": {
            "lambda_obj": 1.0,
            "lambda_cls": 1.0,
            "lambda_box": 1.0,
        },
    }


def save_config(config: Dict[str, Any], output_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        output_path: Path to save configuration file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print(f"Configuration saved to: {output_path}")


def config_to_dict(config: Union[DictConfig, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Convert OmegaConf DictConfig to regular dictionary.
    
    Args:
        config: Configuration (DictConfig or dict)
        
    Returns:
        Regular Python dictionary
    """
    if isinstance(config, DictConfig):
        return OmegaConf.to_container(config, resolve=True)
    return config
