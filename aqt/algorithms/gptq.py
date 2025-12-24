"""
GPTQ (Generative Pre-Training Quantization) Implementation

GPTQ is selected as the primary algorithm for domain-specialized models
due to its superior task-aligned performance when calibration data
mirrors deployment distribution.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from aqt.utils.gpu import cleanup_gpu


@dataclass
class GPTQConfig:
    """GPTQ quantization configuration."""
    format: str = "w4a16"  # w4a16, w8a16, w8a8
    num_bits: int = 4
    group_size: int = 128
    symmetric: bool = True
    block_size: int = 128
    dampening_frac: float = 0.01
    targets: str = "Linear"
    ignore: List[str] = None
    
    def __post_init__(self):
        if self.ignore is None:
            self.ignore = ["lm_head"]
        
        # Set num_bits based on format
        if self.format == "w4a16":
            self.num_bits = 4
        elif self.format in ["w8a16", "w8a8"]:
            self.num_bits = 8


@dataclass
class GPTQResult:
    """Result of GPTQ quantization."""
    output_dir: str
    status: str
    config: Dict
    duration: float = 0
    error: Optional[str] = None


class GPTQQuantizer:
    """
    GPTQ Quantizer for domain-specialized models.
    
    GPTQ performs weight reconstruction via second-order optimization,
    making it ideal for domain models where task-aligned calibration
    data ensures optimal weight preservation for specific tasks.
    
    Recommended for:
    - Code-specialized models (with S-code calibration)
    - Math-specialized models (with S-math calibration)
    - Any domain-tuned model with task-specific data
    
    Best Practices:
    - Use single-source domain data (no mixing)
    - Match calibration data to deployment distribution
    - group_size=32 for highest quality, 128 for speed
    """
    
    def __init__(
        self,
        model_path: str,
        config: Optional[GPTQConfig] = None,
    ):
        """
        Initialize GPTQ quantizer.
        
        Args:
            model_path: Path to model or HuggingFace model ID
            config: GPTQ configuration
        """
        self.model_path = model_path
        self.config = config or GPTQConfig()
    
    def quantize(
        self,
        calibration_data: Dataset,
        output_dir: str,
        num_samples: Optional[int] = None,
        max_seq_length: int = 2048,
        device: str = "cuda:0",
    ) -> GPTQResult:
        """
        Perform GPTQ quantization.
        
        Args:
            calibration_data: Calibration dataset
            output_dir: Output directory for quantized model
            num_samples: Number of calibration samples to use
            max_seq_length: Maximum sequence length
            device: Target device
            
        Returns:
            GPTQResult with quantization status
        """
        import time
        start_time = time.time()
        
        try:
            from llmcompressor import oneshot
            from llmcompressor.modifiers.quantization import GPTQModifier
            
            print(f"\n{'='*60}")
            print(f"GPTQ Quantization")
            print(f"{'='*60}")
            print(f"Model: {self.model_path}")
            print(f"Output: {output_dir}")
            print(f"Format: {self.config.format}")
            print(f"Config: gs{self.config.group_size}, {'sym' if self.config.symmetric else 'asym'}")
            
            # Load model
            print("\nLoading model...")
            
            # W8A8 requires float16
            if self.config.format == "w8a8":
                dtype = torch.float16
            else:
                dtype = "auto"
            
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=dtype,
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
            
            return GPTQResult(
                output_dir=output_dir,
                status="success",
                config=self._get_config_dict(),
                duration=duration,
            )
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"\n✗ Quantization failed: {e}")
            
            cleanup_gpu()
            
            return GPTQResult(
                output_dir=output_dir,
                status="failed",
                config=self._get_config_dict(),
                duration=duration,
                error=str(e),
            )
    
    def _create_recipe(self) -> List:
        """Create GPTQ modifier recipe."""
        from llmcompressor.modifiers.quantization import GPTQModifier
        
        # W8A8 uses simplified scheme
        if self.config.format == "w8a8":
            gptq_modifier = GPTQModifier(
                targets=self.config.targets,
                scheme="W8A8",
                ignore=self.config.ignore,
            )
            return [gptq_modifier]
        
        # Build weight config
        if self.config.group_size == -1:
            weight_strategy = "channel"
            actual_group_size = None
        else:
            weight_strategy = "group"
            actual_group_size = self.config.group_size
        
        weights_config = {
            "num_bits": self.config.num_bits,
            "type": "int",
            "symmetric": self.config.symmetric,
            "strategy": weight_strategy,
        }
        
        if actual_group_size is not None:
            weights_config["group_size"] = actual_group_size
        
        gptq_modifier = GPTQModifier(
            targets=self.config.targets,
            ignore=self.config.ignore,
            config_groups={
                "group_0": {
                    "targets": ["Linear"],
                    "input_activations": None,
                    "output_activations": None,
                    "weights": weights_config,
                }
            },
            block_size=self.config.block_size,
            dampening_frac=self.config.dampening_frac,
        )
        
        return [gptq_modifier]
    
    def _get_config_dict(self) -> Dict:
        """Get configuration as dictionary."""
        return {
            "algorithm": "GPTQ",
            "format": self.config.format,
            "num_bits": self.config.num_bits,
            "group_size": self.config.group_size,
            "symmetric": self.config.symmetric,
            "block_size": self.config.block_size,
            "dampening_frac": self.config.dampening_frac,
        }
    
    @classmethod
    def get_recommended_config(
        cls,
        format: str = "w4a16",
        quality_level: str = "balanced",
    ) -> GPTQConfig:
        """
        Get recommended GPTQ configuration.
        
        Based on empirical results:
        - W4A16: symmetric=True, group_size=32 achieves 0.7000 score
        - W8A16: asymmetric, group_size=64 achieves 0.7037 score
        - W8A8: per-channel asymmetric achieves 0.6872 score
        
        WARNING: Per-channel W4A16 causes catastrophic degradation (0.4959)
        
        Args:
            format: Quantization format (w4a16, w8a16, w8a8)
            quality_level: Quality level (fast, balanced, quality)
            
        Returns:
            Recommended GPTQConfig
        """
        configs = {
            "w4a16": {
                "fast": GPTQConfig(format="w4a16", group_size=128, symmetric=True),
                "balanced": GPTQConfig(format="w4a16", group_size=64, symmetric=True),
                "quality": GPTQConfig(format="w4a16", group_size=32, symmetric=True),
            },
            "w8a16": {
                "fast": GPTQConfig(format="w8a16", group_size=128, symmetric=False),
                "balanced": GPTQConfig(format="w8a16", group_size=64, symmetric=False),
                "quality": GPTQConfig(format="w8a16", group_size=32, symmetric=False),
            },
            "w8a8": {
                "fast": GPTQConfig(format="w8a8"),
                "balanced": GPTQConfig(format="w8a8"),
                "quality": GPTQConfig(format="w8a8"),
            },
        }
        
        format_configs = configs.get(format, configs["w4a16"])
        return format_configs.get(quality_level, format_configs["balanced"])
