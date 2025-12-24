"""
SmoothQuant + GPTQ Hybrid Implementation

Combines SmoothQuant's activation smoothing with GPTQ for
W8A8 quantization scenarios where both weights and activations
need to be quantized.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from aqt.utils.gpu import cleanup_gpu


@dataclass
class SmoothQuantGPTQConfig:
    """SmoothQuant + GPTQ configuration."""
    format: str = "w8a8"
    smooth_alpha: float = 0.8
    targets: str = "Linear"
    ignore: List[str] = None
    
    def __post_init__(self):
        if self.ignore is None:
            self.ignore = ["lm_head"]


@dataclass
class SmoothQuantGPTQResult:
    """Result of SmoothQuant+GPTQ quantization."""
    output_dir: str
    status: str
    config: Dict
    duration: float = 0
    error: Optional[str] = None


class SmoothQuantGPTQQuantizer:
    """
    SmoothQuant + GPTQ Hybrid Quantizer.
    
    SmoothQuant migrates quantization difficulty from activations to weights
    by applying a mathematically equivalent per-channel scaling transformation.
    Combined with GPTQ's weight reconstruction, this enables effective W8A8
    quantization.
    
    Key Parameters:
    - smooth_alpha: Controls migration strength (0.5-0.9 typical)
      - Higher alpha: More migration to weights (better for activation outliers)
      - Lower alpha: Less migration (preserves weight distribution)
    
    Recommended for:
    - W8A8 quantization requirements
    - Models with activation outliers
    - Deployment on int8-optimized hardware
    """
    
    def __init__(
        self,
        model_path: str,
        config: Optional[SmoothQuantGPTQConfig] = None,
    ):
        """
        Initialize SmoothQuant+GPTQ quantizer.
        
        Args:
            model_path: Path to model or HuggingFace model ID
            config: Configuration
        """
        self.model_path = model_path
        self.config = config or SmoothQuantGPTQConfig()
    
    def quantize(
        self,
        calibration_data: Dataset,
        output_dir: str,
        num_samples: Optional[int] = None,
        max_seq_length: int = 1024,
        device: str = "cuda:0",
    ) -> SmoothQuantGPTQResult:
        """
        Perform SmoothQuant+GPTQ quantization.
        
        Args:
            calibration_data: Calibration dataset
            output_dir: Output directory for quantized model
            num_samples: Number of calibration samples to use
            max_seq_length: Maximum sequence length
            device: Target device
            
        Returns:
            SmoothQuantGPTQResult with quantization status
        """
        import time
        start_time = time.time()
        
        try:
            from llmcompressor import oneshot
            from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
            from llmcompressor.modifiers.quantization import GPTQModifier
            
            print(f"\n{'='*60}")
            print(f"SmoothQuant + GPTQ Quantization")
            print(f"{'='*60}")
            print(f"Model: {self.model_path}")
            print(f"Output: {output_dir}")
            print(f"Format: {self.config.format}")
            print(f"Smooth Alpha: {self.config.smooth_alpha}")
            
            # Load model (requires float16 for SmoothQuant)
            print("\nLoading model...")
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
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
            
            return SmoothQuantGPTQResult(
                output_dir=output_dir,
                status="success",
                config=self._get_config_dict(),
                duration=duration,
            )
            
        except Exception as e:
            duration = time.time() - start_time
            print(f"\n✗ Quantization failed: {e}")
            
            cleanup_gpu()
            
            return SmoothQuantGPTQResult(
                output_dir=output_dir,
                status="failed",
                config=self._get_config_dict(),
                duration=duration,
                error=str(e),
            )
    
    def _create_recipe(self) -> List:
        """Create SmoothQuant + GPTQ recipe."""
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
        from llmcompressor.modifiers.quantization import GPTQModifier
        
        modifiers = []
        
        # SmoothQuant modifier
        modifiers.append(
            SmoothQuantModifier(smoothing_strength=self.config.smooth_alpha)
        )
        
        # GPTQ modifier with appropriate scheme
        format_to_scheme = {
            "w4a16": "W4A16",
            "w8a16": "W8A16",
            "w8a8": "W8A8",
        }
        
        scheme = format_to_scheme.get(self.config.format, "W8A8")
        
        modifiers.append(
            GPTQModifier(
                targets=self.config.targets,
                scheme=scheme,
                ignore=self.config.ignore,
            )
        )
        
        return modifiers
    
    def _get_config_dict(self) -> Dict:
        """Get configuration as dictionary."""
        return {
            "algorithm": "SmoothQuant+GPTQ",
            "format": self.config.format,
            "smooth_alpha": self.config.smooth_alpha,
            "targets": self.config.targets,
            "ignore": self.config.ignore,
        }
    
    @classmethod
    def get_recommended_config(
        cls,
        activation_outlier_level: str = "moderate",
    ) -> SmoothQuantGPTQConfig:
        """
        Get recommended configuration based on activation outlier level.
        
        Args:
            activation_outlier_level: Level of activation outliers
                                      (low, moderate, high)
            
        Returns:
            Recommended SmoothQuantGPTQConfig
        """
        alpha_map = {
            "low": 0.5,
            "moderate": 0.7,
            "high": 0.9,
        }
        
        alpha = alpha_map.get(activation_outlier_level, 0.8)
        
        return SmoothQuantGPTQConfig(
            format="w8a8",
            smooth_alpha=alpha,
        )
