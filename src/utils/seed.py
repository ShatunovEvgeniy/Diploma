# === FILE: src/utils/seed.py ===
"""
Random Seed Management for Reproducibility.

This module provides comprehensive seed setting for all random number
generators used in the project to ensure reproducible experiments.
"""

import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(
    seed: int = 42,
    deterministic: bool = True,
    benchmark: bool = False,
) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    This function sets seeds for:
    - Python's built-in random module
    - NumPy's random number generator
    - PyTorch's CPU and CUDA random number generators
    - CUDA cuDNN backend (optional deterministic mode)
    
    Args:
        seed: Random seed value (default: 42)
        deterministic: Whether to enable deterministic algorithms in cuDNN
        benchmark: Whether to enable cuDNN auto-tuner (faster but non-deterministic)
        
    Note:
        Setting deterministic=True may impact performance but ensures
        reproducible results across runs. Setting benchmark=True enables
        cuDNN's auto-tuner for better performance but sacrifices
        determinism.
    """
    # Set Python random seed
    random.seed(seed)
    
    # Set NumPy random seed
    np.random.seed(seed)
    
    # Set PyTorch random seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU
    
    # Set environment variable for additional RNG control
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    # Configure CUDA behavior
    if torch.cuda.is_available():
        if deterministic:
            # Enable deterministic algorithms
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.backends.cudnn.deterministic = False
        
        if benchmark and not deterministic:
            # Enable cuDNN auto-tuner for better performance
            torch.backends.cudnn.benchmark = True
        else:
            torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed}")
    print(f"  - Python random: {seed}")
    print(f"  - NumPy random: {seed}")
    print(f"  - PyTorch CPU: {seed}")
    print(f"  - PyTorch CUDA: {seed}")
    print(f"  - cuDNN deterministic: {deterministic}")
    print(f"  - cuDNN benchmark: {benchmark and not deterministic}")


def get_rng_states() -> dict:
    """
    Get current random number generator states.
    
    Useful for saving state before an operation and restoring later.
    
    Returns:
        Dictionary containing RNG states for all libraries
    """
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state()
        states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    
    return states


def set_rng_states(states: dict) -> None:
    """
    Restore random number generator states.
    
    Args:
        states: Dictionary of RNG states from get_rng_states()
    """
    if "python" in states:
        random.setstate(states["python"])
    
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    
    if "torch_cpu" in states:
        torch.set_rng_state(states["torch_cpu"])
    
    if torch.cuda.is_available():
        if "torch_cuda" in states:
            torch.cuda.set_rng_state(states["torch_cuda"])
        if "torch_cuda_all" in states:
            torch.cuda.set_rng_state_all(states["torch_cuda_all"])


class SeedContext:
    """
    Context manager for temporary seed setting.
    
    Saves RNG states on entry and restores them on exit.
    Useful for operations that need reproducible randomness
    without affecting the global RNG state.
    
    Example:
        >>> with SeedContext(42):
        ...     # Operations here use seed 42
        ...     result = generate_random_data()
        >>> # Global RNG state is restored
    """
    
    def __init__(self, seed: int = 42) -> None:
        """
        Initialize context manager.
        
        Args:
            seed: Random seed to use within context
        """
        self.seed = seed
        self.saved_states = None
    
    def __enter__(self) -> "SeedContext":
        """Save current RNG states and set new seed."""
        self.saved_states = get_rng_states()
        set_seed(self.seed)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Restore saved RNG states."""
        if self.saved_states is not None:
            set_rng_states(self.saved_states)
