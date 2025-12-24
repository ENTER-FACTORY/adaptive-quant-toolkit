"""
AWQ (Activation-aware Weight Quantization) Implementation

AWQ is prioritized for general-purpose models due to its:
- 4.2% average advantage in low-bit regimes (w4a16)
- Robustness to distribution shifts
- Effectiveness with ACDM-selected calibration data
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from aqt.utils.gpu import cleanup_gpu


@dataclass
class AWQConfig:
    """AWQ quantization configuration."""
    num_bits: int = 4
    group_size: int = 128
    symmetric: bool = True
    targets: List[str] = None
    ignore: List[str] = None
    duo_scaling: bool = True
    
    def __post_init__(self):
        if self.targets is None:
            self.targets = ["Linear"]
        if self.ignore is None:
            self.ignore = ["lm_head"]


@dataclass
class AWQResult:
    """Result of AWQ quantization."""
    output_dir: str
    status: str
    config: Dict
    duration: float = 0
    error: Optional[str] = None


class AWQQuantizer:
    """
    AWQ Quantizer for general-purpose models.
    
    AWQ (Activation-aware Weight Quantization) preserves salient weights
    based on activation patterns, making it ideal for general models
    where diverse capability preservation is important.
    
    Recommended for:
    - General-purpose chat/instruction models
    - Models requiring robustness to distribution shifts
    - W4A16 quantization format
    
    Best Practices:
    - Use with ACDM-selected calibration data
    - Apply multi-source mixing for diversity preservation
    - group_size=128 recommended for balance of quality and speed
    """
    
    def __init__(
        self,
        model_path: str,
        config: Optional[AWQConfig] = None,
    ):
        """
        Initialize AWQ quantizer.
        
        Args:
            model_path: Path to model or HuggingFace model ID
            config: AWQ configuration
        """
        self.model_path = model_path
        self.config = config or AWQConfig()
        self._model = None
        self._tokenizer = None
    
    def quantize(
        self,
        calibration_data: Dataset,
        output_dir: str,
        num_samples: Optional[int] = None,
        max_seq_length: int = 1024,
        device: str = "cuda:0",
    ) -> AWQResult:
        """
        Perform AWQ quantization.
        
        Args:
            calibration_data: Calibration dataset
            output_dir: Output directory for quantized model
            num_samples: Number of calibration samples to use
            max_seq_length: Maximum sequence length
            device: Target device
            
        Returns:
            AWQResult with quantization status
        """
        import time
        start_time = time.time()
        
        try:
            # Import llmcompressor components
            from llmcompressor import oneshot
            from llmcompressor.modifiers.awq import AWQModifier
            
            print(f"\n{'='*60}")
            print(f"AWQ Quantization")
            print(f"{'='*60}")
            print(f"Model: {self.model_path}")
            print(f"Output: {output_dir}")
            print(f"Config: {self.config.num_bits}bit, gs{self.config.group_size}")
            
            # Load model
            print("\nLoading model...")
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype="auto",
                trust_remote_code=True,
                device_map=device,
            )
            
            # Create recipe
            recipe = self._create_recipe()
            
            # Determine sample count
            if num_samples is None:
                num_samples = min(len(calibration_data), 256)
            
            print(f"\nStarting quantization with {num_samples} samples...")
            
            # Run quantization
            oneshot(
                model=model,
                dataset=calibration_data,
                recipe=recipe,
                output_dir=output_dir,
                num_calibration_samples=num_samples,
                max_seq_length=max_seq_length,
                save_compressed=True,
            )
            
            duration = time.time() - start_time
            print(f"\n✓ Quantization complete in {duration:.1f}s")
            
            # Cleanup
            del model
            cleanup_gpu()
            
            return AWQResult(
                output_dir=output_dir,
                status="success",
                config=self._get_config_dict(),
                duration=duration,
            )
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"\n✗ Quantization failed: {e}")
            
            cleanup_gpu()
            
            return AWQResult(
                output_dir=output_dir,
                status="failed",
                config=self._get_config_dict(),
                duration=duration,
                error=str(e),
            )
    
    def _create_recipe(self) -> List:
        """Create AWQ modifier recipe."""
        from llmcompressor.modifiers.awq import AWQModifier
        
        # Determine strategy
        if self.config.group_size == -1:
            strategy = "channel"
            actual_group_size = None
        else:
            strategy = "group"
            actual_group_size = self.config.group_size
        
        awq_modifier = AWQModifier(
            targets=self.config.targets,
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "input_activations": None,
                    "output_activations": None,
                    "weights": {
                        "num_bits": self.config.num_bits,
                        "type": "int",
                        "symmetric": self.config.symmetric,
                        "strategy": strategy,
                        "group_size": actual_group_size,
                    },
                }
            },
            mappings=None,
            ignore=self.config.ignore,
            offload_device=None,
            duo_scaling=self.config.duo_scaling,
            sequential_targets=None,
        )
        
        return [awq_modifier]
    
    def _get_config_dict(self) -> Dict:
        """Get configuration as dictionary."""
        return {
            "algorithm": "AWQ",
            "num_bits": self.config.num_bits,
            "group_size": self.config.group_size,
            "symmetric": self.config.symmetric,
            "targets": self.config.targets,
            "ignore": self.config.ignore,
        }
    
    @classmethod
    def get_recommended_config(
        cls,
        format: str = "w4a16",
        quality_level: str = "balanced",
    ) -> AWQConfig:
        """
        Get recommended AWQ configuration.
        
        Args:
            format: Quantization format (w4a16, w8a16)
            quality_level: Quality level (fast, balanced, quality)
            
        Returns:
            Recommended AWQConfig
        """
        configs = {
            "w4a16": {
                "fast": AWQConfig(num_bits=4, group_size=128, symmetric=True),
                "balanced": AWQConfig(num_bits=4, group_size=128, symmetric=True),
                "quality": AWQConfig(num_bits=4, group_size=32, symmetric=True),
            },
            "w8a16": {
                "fast": AWQConfig(num_bits=8, group_size=128, symmetric=False),
                "balanced": AWQConfig(num_bits=8, group_size=64, symmetric=False),
                "quality": AWQConfig(num_bits=8, group_size=32, symmetric=False),
            },
        }
        
        format_configs = configs.get(format, configs["w4a16"])
        return format_configs.get(quality_level, format_configs["balanced"])
