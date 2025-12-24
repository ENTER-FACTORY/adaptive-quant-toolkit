"""
Activation Observer Module

Provides hooks for observing and recording activation statistics
during model forward passes. Used by ACDM for computing centroids
and sample distances.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class ActivationObserver:
    """
    Activation value observer for computing layer-wise statistics.
    
    Registers forward hooks on Linear layers to capture:
    - Mean activation values
    - Standard deviation of activations
    - Absolute maximum values
    
    Used for:
    - Computing evaluation set centroids
    - Measuring sample distances via ACDM
    """
    
    def __init__(self, name: str = ""):
        """
        Initialize activation observer.
        
        Args:
            name: Optional name for identification
        """
        self.name = name
        self.layer_stats: Dict[str, Dict[str, List[float]]] = {}
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
    
    def register_hooks(
        self,
        model: nn.Module,
        target_modules: Optional[List[str]] = None,
    ):
        """
        Register forward hooks on model layers.
        
        Args:
            model: PyTorch model
            target_modules: Optional list of module types to hook
                           (defaults to Linear layers)
        """
        def create_hook(layer_name: str):
            def hook(module, input, output):
                self._record_activation(layer_name, output)
            return hook
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hook = module.register_forward_hook(create_hook(name))
                self.hooks.append(hook)
    
    def _record_activation(self, layer_name: str, output):
        """Record activation statistics for a layer."""
        # Handle tuple outputs
        if isinstance(output, tuple):
            output = output[0]
        
        # Ensure we have a tensor
        if not isinstance(output, torch.Tensor):
            return
        
        # Detach and move to CPU
        act = output.detach().float().cpu()
        
        # Skip batch sizes > 1 (we process one sample at a time for ACDM)
        if act.shape[0] != 1:
            return
        
        # Flatten
        act = act.squeeze(0)
        act_flat = act.reshape(-1)
        
        # Initialize layer stats if needed
        if layer_name not in self.layer_stats:
            self.layer_stats[layer_name] = {
                "mean_list": [],
                "std_list": [],
                "abs_max_list": [],
            }
        
        # Compute and record statistics
        mean_val = act_flat.mean().item()
        std_val = act_flat.std().item()
        abs_max_val = act_flat.abs().max().item()
        
        self.layer_stats[layer_name]["mean_list"].append(mean_val)
        self.layer_stats[layer_name]["std_list"].append(std_val)
        self.layer_stats[layer_name]["abs_max_list"].append(abs_max_val)
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def get_centroids(self) -> Dict[str, Dict[str, float]]:
        """
        Compute centroids from recorded statistics.
        
        Returns:
            Dictionary mapping layer names to centroid statistics:
            {
                "layer_name": {
                    "mean": float,  # Average of mean activations
                    "std": float,   # Average of std deviations
                    "abs_max": float,  # Average of abs max values
                    "sample_count": int,
                }
            }
        """
        centroids = {}
        
        for layer_name, stats in self.layer_stats.items():
            mean_list = stats["mean_list"]
            std_list = stats["std_list"]
            abs_max_list = stats["abs_max_list"]
            
            if len(mean_list) > 0:
                centroids[layer_name] = {
                    "mean": float(np.mean(mean_list)),
                    "std": float(np.mean(std_list)),
                    "abs_max": float(np.mean(abs_max_list)),
                    "sample_count": len(mean_list),
                }
        
        return centroids
    
    def get_current_stats(self) -> Dict[str, Dict[str, float]]:
        """
        Get statistics from most recent forward pass.
        
        Returns:
            Dictionary mapping layer names to current statistics
        """
        current = {}
        
        for layer_name, stats in self.layer_stats.items():
            if stats["mean_list"]:
                current[layer_name] = {
                    "mean": stats["mean_list"][-1],
                    "std": stats["std_list"][-1],
                    "abs_max": stats["abs_max_list"][-1],
                }
        
        return current
    
    def clear(self):
        """Clear all recorded statistics."""
        self.layer_stats = {}
    
    def get_layer_count(self) -> int:
        """Get number of observed layers."""
        return len(self.layer_stats)
    
    def get_sample_count(self) -> int:
        """Get number of samples observed."""
        if not self.layer_stats:
            return 0
        
        first_layer = next(iter(self.layer_stats.values()))
        return len(first_layer["mean_list"])
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()
        return False


class SingleSampleObserver:
    """
    Lightweight observer for single sample statistics.
    
    Optimized for ACDM distance computation where we only need
    the statistics from one sample at a time.
    """
    
    def __init__(self):
        self.layer_stats: Dict[str, Dict[str, float]] = {}
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
    
    def register_hooks(self, model: nn.Module):
        """Register hooks on Linear layers."""
        def create_hook(layer_name: str):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    output = output[0]
                
                if not isinstance(output, torch.Tensor):
                    return
                
                act = output.detach().float().cpu()
                if act.shape[0] != 1:
                    return
                
                act_flat = act.squeeze(0).reshape(-1)
                
                self.layer_stats[layer_name] = {
                    "mean": act_flat.mean().item(),
                    "std": act_flat.std().item(),
                }
            return hook
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hook = module.register_forward_hook(create_hook(name))
                self.hooks.append(hook)
    
    def remove_hooks(self):
        """Remove all hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def clear(self):
        """Clear current statistics."""
        self.layer_stats = {}
    
    def get_stats(self) -> Dict[str, Dict[str, float]]:
        """Get current sample statistics."""
        return self.layer_stats.copy()
