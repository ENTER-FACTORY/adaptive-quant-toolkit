"""
Configuration Advisor Module

Provides stability-driven recommendations for sequence length, sample size,
and hyperparameters based on model type and user requirements.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

from aqt.core.classifier import ModelInfo, ModelType


class StabilityLevel(Enum):
    """Stability level for quantization."""
    HIGH = "high"      # σ < 0.005, production deployments
    MEDIUM = "medium"  # σ < 0.017, balanced
    LOW = "low"        # rapid prototyping


class QuantizationFormat(Enum):
    """Supported quantization formats."""
    W4A16 = "w4a16"
    W8A16 = "w8a16"
    W8A8 = "w8a8"


@dataclass
class DataVolumeConfig:
    """Configuration for calibration data volume."""
    sequence_length: int
    num_samples: int
    stability_level: StabilityLevel
    rationale: str


@dataclass
class HyperparamConfig:
    """Configuration for quantization hyperparameters."""
    symmetric: bool
    group_size: int
    format: QuantizationFormat
    algorithm: str
    expected_score: float
    rationale: str


@dataclass
class FullConfig:
    """Complete configuration recommendation."""
    data_volume: DataVolumeConfig
    hyperparams: HyperparamConfig
    model_info: ModelInfo
    warnings: list


class ConfigurationAdvisor:
    """
    Stability-driven configuration recommendation engine.
    
    Based on model type and user-specified stability requirements,
    this module recommends optimal calibration data volume configurations
    before algorithm selection.
    
    Key Findings:
    - For production deployments (σ < 0.005): seqlen >= 1024, 32-64 samples (AWQ) or 128-256 (GPTQ)
    - For rapid prototyping (σ < 0.017): 16 samples at seqlen=512 suffice
    - Sequence length dominates stability over sample count
    """
    
    # Stability-driven recommendations based on empirical findings
    STABILITY_CONFIGS = {
        StabilityLevel.HIGH: {
            "AWQ": {"seq_length": 1024, "num_samples": 64},
            "GPTQ": {"seq_length": 2048, "num_samples": 256},
        },
        StabilityLevel.MEDIUM: {
            "AWQ": {"seq_length": 512, "num_samples": 32},
            "GPTQ": {"seq_length": 1024, "num_samples": 128},
        },
        StabilityLevel.LOW: {
            "AWQ": {"seq_length": 256, "num_samples": 16},
            "GPTQ": {"seq_length": 512, "num_samples": 64},
        },
    }
    
    # Hyperparameter recommendations based on empirical results
    HYPERPARAM_CONFIGS = {
        QuantizationFormat.W4A16: {
            "GPTQ": {
                "symmetric": True,
                "group_size": 32,
                "expected_score": 0.7000,
            },
            "AWQ": {
                "symmetric": True,
                "group_size": 128,
                "expected_score": 0.6892,
            },
        },
        QuantizationFormat.W8A16: {
            "GPTQ": {
                "symmetric": False,
                "group_size": 64,
                "expected_score": 0.7037,
            },
            "AWQ": {
                "symmetric": False,
                "group_size": 64,
                "expected_score": 0.6950,
            },
        },
        QuantizationFormat.W8A8: {
            "GPTQ": {
                "symmetric": False,
                "group_size": -1,  # per-channel
                "expected_score": 0.6872,
            },
        },
    }
    
    # Performance warnings
    WARNINGS = {
        "per_channel_w4": "Per-channel quantization for W4A16 causes catastrophic degradation (0.4959 for GPTQ)",
        "low_stability": "Low stability setting may cause variance in production",
        "domain_mixing": "Data mixing is not recommended for domain models",
    }
    
    def __init__(self):
        pass
    
    def recommend_data_volume(
        self,
        model_info: ModelInfo,
        algorithm: str,
        stability_level: StabilityLevel = StabilityLevel.HIGH,
    ) -> DataVolumeConfig:
        """
        Recommend optimal sequence length and sample size.
        
        Args:
            model_info: Model classification information
            algorithm: Quantization algorithm (AWQ or GPTQ)
            stability_level: Required stability level
            
        Returns:
            DataVolumeConfig with recommended settings
        """
        # Get base config from stability level
        algo_key = algorithm.upper()
        if algo_key not in ["AWQ", "GPTQ"]:
            algo_key = "AWQ"  # default
        
        base_config = self.STABILITY_CONFIGS[stability_level][algo_key]
        
        # Model-adaptive adjustments
        if model_info.is_domain_model:
            # Domain models: conservative recommendations for task distribution coverage
            seq_length = base_config["seq_length"]
            num_samples = int(base_config["num_samples"] * 1.5)  # 50% more samples
            rationale = (
                f"Domain model ({model_info.domain.value}): increased sample count "
                f"to ensure task distribution coverage"
            )
        else:
            # General models: leverage ACDM filtering for quality with reduced samples
            seq_length = base_config["seq_length"]
            num_samples = base_config["num_samples"]
            rationale = (
                f"General model: ACDM filtering maintains quality with "
                f"standard sample count"
            )
        
        return DataVolumeConfig(
            sequence_length=seq_length,
            num_samples=num_samples,
            stability_level=stability_level,
            rationale=rationale,
        )
    
    def recommend_hyperparams(
        self,
        model_info: ModelInfo,
        algorithm: str,
        quant_format: QuantizationFormat = QuantizationFormat.W4A16,
    ) -> HyperparamConfig:
        """
        Recommend optimal hyperparameters for quantization.
        
        Args:
            model_info: Model classification information
            algorithm: Quantization algorithm
            quant_format: Target quantization format
            
        Returns:
            HyperparamConfig with recommended settings
        """
        algo_key = algorithm.upper()
        
        # Get format-specific config
        if quant_format not in self.HYPERPARAM_CONFIGS:
            quant_format = QuantizationFormat.W4A16
        
        format_configs = self.HYPERPARAM_CONFIGS[quant_format]
        
        if algo_key not in format_configs:
            algo_key = list(format_configs.keys())[0]
        
        config = format_configs[algo_key]
        
        rationale = (
            f"Based on empirical results: {quant_format.value} with "
            f"{'symmetric' if config['symmetric'] else 'asymmetric'} mode, "
            f"group_size={config['group_size']} achieves {config['expected_score']:.4f}"
        )
        
        return HyperparamConfig(
            symmetric=config["symmetric"],
            group_size=config["group_size"],
            format=quant_format,
            algorithm=algo_key,
            expected_score=config["expected_score"],
            rationale=rationale,
        )
    
    def get_full_recommendation(
        self,
        model_info: ModelInfo,
        stability_level: StabilityLevel = StabilityLevel.HIGH,
        quant_format: QuantizationFormat = QuantizationFormat.W4A16,
        algorithm: Optional[str] = None,
    ) -> FullConfig:
        """
        Get complete configuration recommendation.
        
        Args:
            model_info: Model classification information
            stability_level: Required stability level
            quant_format: Target quantization format
            algorithm: Optional algorithm override (auto-selected if None)
            
        Returns:
            FullConfig with all recommendations
        """
        # Auto-select algorithm based on model type
        if algorithm is None:
            algorithm = "GPTQ" if model_info.is_domain_model else "AWQ"
        
        # Get recommendations
        data_volume = self.recommend_data_volume(model_info, algorithm, stability_level)
        hyperparams = self.recommend_hyperparams(model_info, algorithm, quant_format)
        
        # Collect warnings
        warnings = []
        
        if hyperparams.group_size == -1 and quant_format == QuantizationFormat.W4A16:
            warnings.append(self.WARNINGS["per_channel_w4"])
        
        if stability_level == StabilityLevel.LOW:
            warnings.append(self.WARNINGS["low_stability"])
        
        return FullConfig(
            data_volume=data_volume,
            hyperparams=hyperparams,
            model_info=model_info,
            warnings=warnings,
        )
    
    def select_algorithm(self, model_info: ModelInfo) -> str:
        """
        Select optimal algorithm based on model type.
        
        Domain Model -> GPTQ (superior task-aligned performance)
        General Model -> AWQ (4.2% advantage in low-bit, robust to distribution shifts)
        """
        if model_info.is_domain_model:
            return "GPTQ"
        else:
            return "AWQ"
