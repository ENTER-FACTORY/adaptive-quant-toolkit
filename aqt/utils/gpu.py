"""
GPU Utility Functions

Provides utilities for GPU memory management and cleanup
during quantization experiments.
"""

import gc
import time
from typing import Dict, List, Optional

import torch


def cleanup_gpu(device_id: Optional[int] = None, verbose: bool = False):
    """
    Thoroughly clean up GPU memory.
    
    Args:
        device_id: Specific GPU device ID (cleans all if None)
        verbose: Print cleanup messages
    """
    try:
        if verbose:
            prefix = f"[GPU {device_id}]" if device_id is not None else "[GPU]"
            print(f"{prefix} Starting memory cleanup...")
        
        # Python garbage collection
        gc.collect()
        
        if torch.cuda.is_available():
            # Empty CUDA cache
            torch.cuda.empty_cache()
            
            # Synchronize
            if device_id is not None:
                torch.cuda.synchronize(device_id)
            else:
                torch.cuda.synchronize()
            
            # Reset memory stats
            if device_id is not None:
                torch.cuda.reset_peak_memory_stats(device_id)
                torch.cuda.reset_accumulated_memory_stats(device_id)
            else:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.reset_accumulated_memory_stats()
        
        # Final garbage collection
        gc.collect()
        
        # Small delay to allow cleanup to complete
        time.sleep(0.5)
        
        if verbose:
            print(f"{prefix} Memory cleanup complete")
            
    except Exception as e:
        if verbose:
            print(f"GPU cleanup warning: {e}")


def get_gpu_memory_info(device_id: int = 0) -> Dict[str, float]:
    """
    Get GPU memory information.
    
    Args:
        device_id: GPU device ID
        
    Returns:
        Dictionary with memory info in GB
    """
    if not torch.cuda.is_available():
        return {"error": "CUDA not available"}
    
    try:
        props = torch.cuda.get_device_properties(device_id)
        total = props.total_memory / (1024 ** 3)
        
        allocated = torch.cuda.memory_allocated(device_id) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 3)
        free = total - reserved
        
        return {
            "device_name": props.name,
            "total_gb": round(total, 2),
            "allocated_gb": round(allocated, 2),
            "reserved_gb": round(reserved, 2),
            "free_gb": round(free, 2),
            "utilization_pct": round((allocated / total) * 100, 1),
        }
    except Exception as e:
        return {"error": str(e)}


def get_available_gpus() -> List[int]:
    """
    Get list of available GPU device IDs.
    
    Returns:
        List of GPU device IDs
    """
    if not torch.cuda.is_available():
        return []
    
    return list(range(torch.cuda.device_count()))


def select_best_gpu() -> int:
    """
    Select GPU with most free memory.
    
    Returns:
        Device ID of best GPU
    """
    gpus = get_available_gpus()
    if not gpus:
        raise RuntimeError("No GPUs available")
    
    if len(gpus) == 1:
        return gpus[0]
    
    best_gpu = 0
    best_free = 0
    
    for gpu_id in gpus:
        info = get_gpu_memory_info(gpu_id)
        free = info.get("free_gb", 0)
        if free > best_free:
            best_free = free
            best_gpu = gpu_id
    
    return best_gpu


def estimate_model_memory(num_params: int, dtype: str = "float16") -> float:
    """
    Estimate GPU memory required for model.
    
    Args:
        num_params: Number of model parameters
        dtype: Data type (float16, float32, int8, int4)
        
    Returns:
        Estimated memory in GB
    """
    bytes_per_param = {
        "float32": 4,
        "float16": 2,
        "bfloat16": 2,
        "int8": 1,
        "int4": 0.5,
    }
    
    bpp = bytes_per_param.get(dtype, 2)
    model_gb = (num_params * bpp) / (1024 ** 3)
    
    # Add overhead for optimizer states, activations, etc.
    overhead_factor = 1.3
    
    return round(model_gb * overhead_factor, 2)


def check_memory_for_model(
    num_params: int,
    device_id: int = 0,
    dtype: str = "float16",
) -> Dict[str, any]:
    """
    Check if GPU has enough memory for model.
    
    Args:
        num_params: Number of model parameters
        device_id: GPU device ID
        dtype: Target data type
        
    Returns:
        Dictionary with memory check results
    """
    required = estimate_model_memory(num_params, dtype)
    info = get_gpu_memory_info(device_id)
    
    available = info.get("free_gb", 0)
    can_fit = available >= required
    
    return {
        "required_gb": required,
        "available_gb": available,
        "can_fit": can_fit,
        "margin_gb": round(available - required, 2),
        "device_info": info,
    }


class GPUMemoryTracker:
    """
    Context manager for tracking GPU memory usage.
    """
    
    def __init__(self, device_id: int = 0, name: str = ""):
        self.device_id = device_id
        self.name = name
        self.start_memory = 0
        self.peak_memory = 0
    
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device_id)
            self.start_memory = torch.cuda.memory_allocated(self.device_id)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if torch.cuda.is_available():
            self.peak_memory = torch.cuda.max_memory_allocated(self.device_id)
        return False
    
    def get_stats(self) -> Dict[str, float]:
        """Get memory usage statistics."""
        if not torch.cuda.is_available():
            return {}
        
        return {
            "start_gb": round(self.start_memory / (1024 ** 3), 3),
            "peak_gb": round(self.peak_memory / (1024 ** 3), 3),
            "delta_gb": round((self.peak_memory - self.start_memory) / (1024 ** 3), 3),
        }
