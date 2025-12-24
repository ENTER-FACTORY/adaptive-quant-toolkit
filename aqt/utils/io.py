"""
I/O Utility Functions

Provides utilities for file operations, configuration loading,
and result saving during quantization experiments.
"""

import json
import os
import yaml
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union


def save_json(
    data: Any,
    filepath: Union[str, Path],
    indent: int = 2,
    ensure_ascii: bool = False,
):
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Output file path
        indent: JSON indentation
        ensure_ascii: Whether to escape non-ASCII characters
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii, default=str)


def load_json(filepath: Union[str, Path]) -> Any:
    """
    Load data from JSON file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded data
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_yaml(
    data: Any,
    filepath: Union[str, Path],
    default_flow_style: bool = False,
):
    """
    Save data to YAML file.
    
    Args:
        data: Data to save
        filepath: Output file path
        default_flow_style: YAML flow style
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=default_flow_style, allow_unicode=True)


def load_yaml(filepath: Union[str, Path]) -> Any:
    """
    Load data from YAML file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded data
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(
    filepath: Union[str, Path],
    defaults: Optional[Dict] = None,
) -> Dict:
    """
    Load configuration from YAML or JSON file.
    
    Args:
        filepath: Configuration file path
        defaults: Default values to merge
        
    Returns:
        Configuration dictionary
    """
    filepath = Path(filepath)
    
    if filepath.suffix in [".yaml", ".yml"]:
        config = load_yaml(filepath)
    elif filepath.suffix == ".json":
        config = load_json(filepath)
    else:
        raise ValueError(f"Unsupported config format: {filepath.suffix}")
    
    if defaults:
        merged = defaults.copy()
        merged.update(config or {})
        return merged
    
    return config or {}


def create_experiment_dir(
    base_dir: Union[str, Path],
    experiment_name: str,
    timestamp: bool = True,
) -> Path:
    """
    Create directory for experiment outputs.
    
    Args:
        base_dir: Base output directory
        experiment_name: Name of experiment
        timestamp: Add timestamp to directory name
        
    Returns:
        Path to created directory
    """
    base_dir = Path(base_dir)
    
    if timestamp:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"{experiment_name}_{ts}"
    else:
        dir_name = experiment_name
    
    experiment_dir = base_dir / dir_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    return experiment_dir


def save_experiment_results(
    output_dir: Union[str, Path],
    results: Dict,
    config: Optional[Dict] = None,
    metadata: Optional[Dict] = None,
):
    """
    Save experiment results with config and metadata.
    
    Args:
        output_dir: Output directory
        results: Experiment results
        config: Experiment configuration
        metadata: Additional metadata
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save results
    save_json(results, output_dir / "results.json")
    
    # Save config if provided
    if config:
        save_yaml(config, output_dir / "config.yaml")
    
    # Save metadata
    full_metadata = {
        "timestamp": datetime.now().isoformat(),
        "output_dir": str(output_dir),
    }
    if metadata:
        full_metadata.update(metadata)
    
    save_json(full_metadata, output_dir / "metadata.json")


def get_model_save_name(
    model_name: str,
    algorithm: str,
    format: str,
    **kwargs,
) -> str:
    """
    Generate standardized model save name.
    
    Args:
        model_name: Base model name
        algorithm: Quantization algorithm
        format: Quantization format (e.g., w4a16)
        **kwargs: Additional parameters to include
        
    Returns:
        Formatted save name
    """
    # Clean model name
    clean_name = model_name.replace("/", "_").replace("-", "_")
    
    parts = [clean_name, "quantized", algorithm, format]
    
    # Add optional parameters
    if kwargs.get("symmetric") is not None:
        parts.append("sym" if kwargs["symmetric"] else "asym")
    
    if kwargs.get("group_size") is not None:
        gs = kwargs["group_size"]
        parts.append(f"gs{gs}" if gs != -1 else "gs_channel")
    
    if kwargs.get("num_samples") is not None:
        parts.append(f"samples{kwargs['num_samples']}")
    
    if kwargs.get("seq_length") is not None:
        parts.append(f"seqlen{kwargs['seq_length']}")
    
    if kwargs.get("run") is not None:
        parts.append(f"run{kwargs['run']}")
    
    return "_".join(parts)


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if needed.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_files(
    directory: Union[str, Path],
    pattern: str = "*",
    recursive: bool = True,
) -> list:
    """
    Find files matching pattern in directory.
    
    Args:
        directory: Directory to search
        pattern: Glob pattern
        recursive: Search recursively
        
    Returns:
        List of matching file paths
    """
    directory = Path(directory)
    
    if recursive:
        return list(directory.rglob(pattern))
    else:
        return list(directory.glob(pattern))
