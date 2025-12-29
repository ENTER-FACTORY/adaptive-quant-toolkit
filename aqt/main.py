"""
Adaptive Quantizer - Main Entry Point

High-level API that orchestrates the complete model-adaptive quantization pipeline:
1. Model classification (domain vs general)
2. Workflow routing (GPTQ vs AWQ)
3. Data selection (ACDM vs task-aligned)
4. Quantization execution
"""

import os
import yaml
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from datasets import Dataset
from transformers import AutoTokenizer

from aqt.core.classifier import ModelClassifier, ModelInfo, ModelType, DomainType
from aqt.core.advisor import (
    ConfigurationAdvisor,
    StabilityLevel,
    QuantizationFormat,
    FullConfig,
)
from aqt.core.router import WorkflowRouter, WorkflowConfig, WorkflowType
from aqt.data.acdm import ACDMSelector, ACDMConfig
from aqt.data.task_matcher import TaskAlignedMatcher, TaskMatchConfig
from aqt.data.mixer import DataMixer, MixingConfig
from aqt.algorithms.awq import AWQQuantizer, AWQConfig
from aqt.algorithms.gptq import GPTQQuantizer, GPTQConfig
from aqt.algorithms.smoothquant import SmoothQuantGPTQQuantizer, SmoothQuantGPTQConfig
from aqt.utils.io import save_json, create_experiment_dir, save_experiment_results
from aqt.utils.gpu import cleanup_gpu, get_gpu_memory_info


# Default config file path (relative to package)
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "default.yaml"


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, uses default config.
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        print(f"Warning: Config file not found at {config_path}, using defaults")
        return {}
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    return config or {}


def deep_merge(base: Dict, override: Dict) -> Dict:
    """
    Deep merge two dictionaries. Override values take precedence.
    
    Args:
        base: Base dictionary
        override: Override dictionary
        
    Returns:
        Merged dictionary
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass
class QuantizationResult:
    """Complete quantization result."""
    output_path: str
    status: str
    model_info: ModelInfo
    workflow_config: Dict
    quantization_config: Dict
    calibration_info: Dict
    duration: float
    timestamp: str
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "output_path": self.output_path,
            "status": self.status,
            "model_info": self.model_info.to_dict(),
            "workflow_config": self.workflow_config,
            "quantization_config": self.quantization_config,
            "calibration_info": self.calibration_info,
            "duration": self.duration,
            "timestamp": self.timestamp,
            "error": self.error,
        }


class AdaptiveQuantizer:
    """
    Model-Adaptive Quantization Toolkit.
    
    Automates the entire calibration pipeline from model profiling to
    configuration deployment. Emphasizes model adaptivity—tailoring
    calibration strategies based on model specialization.
    
    Key Features:
    - Automatic model type classification
    - Intelligent workflow routing
    - ACDM-based data selection for general models
    - Task-aligned matching for domain models
    - Production-ready configuration generation
    - YAML configuration file support
    
    Example:
        >>> # Using config file
        >>> quantizer = AdaptiveQuantizer(
        ...     model_path="/path/to/model",
        ...     config_path="./configs/my_config.yaml"
        ... )
        >>> result = quantizer.run()
        
        >>> # Override config with parameters
        >>> result = quantizer.run(model_type="domain", algorithm="GPTQ")
    """
    
    def __init__(
        self,
        model_path: str,
        config_path: Optional[Union[str, Path]] = None,
        output_dir: Optional[str] = None,
        device: Optional[str] = None,
        trust_remote_code: Optional[bool] = None,
    ):
        """
        Initialize adaptive quantizer.
        
        Args:
            model_path: Path to model or HuggingFace model ID
            config_path: Path to YAML config file (uses default if None)
            output_dir: Base output directory (overrides config)
            device: Target device for quantization (overrides config)
            trust_remote_code: Trust remote code in model configs (overrides config)
        """
        # Load configuration from file
        self.config = load_config(config_path)
        self.config_path = config_path
        
        # Model path (required)
        self.model_path = model_path
        
        # Apply config with parameter overrides
        self.output_dir = Path(
            output_dir 
            or self.config.get("output", {}).get("base_dir", "./quantized_output")
        )
        
        self.device = (
            device 
            or self.config.get("device", {}).get("target", "cuda:0")
        )
        
        self.trust_remote_code = (
            trust_remote_code 
            if trust_remote_code is not None 
            else self.config.get("model", {}).get("trust_remote_code", True)
        )
        
        # Initialize components
        self.classifier = ModelClassifier(trust_remote_code=self.trust_remote_code)
        self.advisor = ConfigurationAdvisor()
        self.router = WorkflowRouter(advisor=self.advisor)
        
        # Lazy-loaded components
        self._tokenizer = None
        self._model_info = None
        
        # Print loaded config info
        if config_path:
            print(f"Loaded configuration from: {config_path}")
    
    @property
    def tokenizer(self) -> AutoTokenizer:
        """Lazy load tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer
    
    def _get_config_value(self, *keys, default=None):
        """
        Get nested config value safely.
        
        Args:
            *keys: Sequence of keys to traverse
            default: Default value if not found
            
        Returns:
            Config value or default
        """
        value = self.config
        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return default
            if value is None:
                return default
        return value
    
    def run(
        self,
        model_type: Optional[str] = None,
        domain_hint: Optional[str] = None,
        stability_level: Optional[str] = None,
        quantization_format: Optional[str] = None,
        algorithm: Optional[str] = None,
        mixing_strategy: Optional[str] = None,
        custom_calibration_data: Optional[Dataset] = None,
        eval_datasets: Optional[List[str]] = None,
        experiment_name: Optional[str] = None,
    ) -> QuantizationResult:
        """
        Run complete adaptive quantization pipeline.
        
        All parameters are optional and will use values from config file if not provided.
        Parameters passed here will override config file values.
        
        Args:
            model_type: Model type ("auto", "domain", "general")
            domain_hint: Domain hint for classification ("code", "math", etc.)
            stability_level: Stability level ("high", "medium", "low")
            quantization_format: Target format ("w4a16", "w8a16", "w8a8")
            algorithm: Algorithm override ("AWQ", "GPTQ", "SmoothQuant+GPTQ")
            mixing_strategy: Mixing strategy name for general models
            custom_calibration_data: User-provided calibration dataset
            eval_datasets: Evaluation datasets for ACDM selection
            experiment_name: Optional experiment name
            
        Returns:
            QuantizationResult with complete status
        """
        import time
        start_time = time.time()
        timestamp = datetime.now().isoformat()
        
        # Apply config defaults with parameter overrides
        model_type = model_type or self._get_config_value("model", "type", default="auto")
        domain_hint = domain_hint or self._get_config_value("model", "domain")
        stability_level = stability_level or self._get_config_value("stability", "level", default="high")
        quantization_format = quantization_format or self._get_config_value("quantization", "format", default="w4a16")
        algorithm = algorithm or self._get_config_value("quantization", "algorithm")
        mixing_strategy = mixing_strategy or self._get_config_value("data", "mixing", "default_strategy")
        eval_datasets = eval_datasets or self._get_config_value("data", "acdm", "eval_datasets", default=["mmlu", "gsm8k", "humaneval"])
        
        try:
            print("\n" + "=" * 70)
            print("Adaptive Quantization Toolkit")
            print("=" * 70)
            print(f"Model: {self.model_path}")
            print(f"Output: {self.output_dir}")
            print(f"Device: {self.device}")
            if self.config_path:
                print(f"Config: {self.config_path}")
            
            # Step 1: Model Classification
            print("\n[Step 1/5] Classifying model...")
            model_info = self._classify_model(model_type, domain_hint)
            self._model_info = model_info
            
            print(f"  Type: {model_info.model_type.value}")
            print(f"  Domain: {model_info.domain.value}")
            print(f"  Confidence: {model_info.confidence:.1%}")
            
            # Step 2: Workflow Routing
            print("\n[Step 2/5] Determining workflow...")
            workflow_config = self._route_workflow(
                model_info,
                stability_level,
                quantization_format,
                algorithm,
                mixing_strategy,
            )
            
            print(f"  Workflow: {workflow_config.workflow_type.value}")
            print(f"  Algorithm: {workflow_config.algorithm}")
            print(f"  ACDM: {'Enabled' if workflow_config.use_acdm else 'Disabled'}")
            print(f"  Mixing: {'Enabled' if workflow_config.use_mixing else 'Disabled'}")
            
            # Step 3: Data Selection
            print("\n[Step 3/5] Preparing calibration data...")
            calibration_data, calib_info = self._prepare_calibration_data(
                workflow_config,
                custom_calibration_data,
                eval_datasets,
            )
            
            print(f"  Samples: {len(calibration_data)}")
            print(f"  Source: {calib_info.get('source', 'unknown')}")
            
            # Step 4: Create Output Directory
            print("\n[Step 4/5] Setting up output...")
            if experiment_name:
                exp_dir = self.output_dir / experiment_name
            else:
                exp_name = self._generate_experiment_name(model_info, workflow_config)
                exp_dir = create_experiment_dir(self.output_dir, exp_name, timestamp=True)
            
            exp_dir.mkdir(parents=True, exist_ok=True)
            
            # Step 5: Run Quantization
            print("\n[Step 5/5] Running quantization...")
            quant_result = self._run_quantization(
                workflow_config,
                calibration_data,
                str(exp_dir / "model"),
            )
            
            duration = time.time() - start_time
            
            # Compile results
            result = QuantizationResult(
                output_path=str(exp_dir),
                status=quant_result.status,
                model_info=model_info,
                workflow_config=workflow_config.to_dict(),
                quantization_config=quant_result.config,
                calibration_info=calib_info,
                duration=duration,
                timestamp=timestamp,
                error=quant_result.error,
            )
            
            # Save results
            save_experiment_results(
                exp_dir,
                results=result.to_dict(),
                config=workflow_config.to_dict(),
                metadata={
                    "model_path": self.model_path,
                    "config_file": str(self.config_path) if self.config_path else None,
                    "loaded_config": self.config,
                },
            )
            
            print("\n" + "=" * 70)
            if result.status == "success":
                print(f"✓ Quantization complete!")
                print(f"  Output: {result.output_path}")
                print(f"  Duration: {duration:.1f}s")
            else:
                print(f"✗ Quantization failed: {result.error}")
            print("=" * 70)
            
            return result
            
        except Exception as e:
            duration = time.time() - start_time
            
            return QuantizationResult(
                output_path=str(self.output_dir),
                status="failed",
                model_info=self._model_info or ModelInfo(
                    model_path=self.model_path,
                    model_type=ModelType.UNKNOWN,
                    domain=DomainType.UNKNOWN,
                    model_name="",
                    architecture="",
                    num_parameters=0,
                    confidence=0,
                ),
                workflow_config={},
                quantization_config={},
                calibration_info={},
                duration=duration,
                timestamp=timestamp,
                error=str(e),
            )
    
    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path],
        model_path: Optional[str] = None,
        **overrides,
    ) -> "AdaptiveQuantizer":
        """
        Create AdaptiveQuantizer from config file.
        
        Args:
            config_path: Path to YAML config file
            model_path: Model path (required if not in config)
            **overrides: Additional parameter overrides
            
        Returns:
            AdaptiveQuantizer instance
        """
        config = load_config(config_path)
        
        # Get model path from config or parameter
        final_model_path = model_path or config.get("model", {}).get("path")
        if not final_model_path:
            raise ValueError("model_path must be provided either as parameter or in config file")
        
        return cls(
            model_path=final_model_path,
            config_path=config_path,
            **overrides,
        )
    
    def _classify_model(
        self,
        model_type: str,
        domain_hint: Optional[str],
    ) -> ModelInfo:
        """Classify model type."""
        if model_type == "auto":
            return self.classifier.classify(
                self.model_path,
                domain_hint=domain_hint,
            )
        elif model_type == "domain":
            info = self.classifier.classify(
                self.model_path,
                domain_hint=domain_hint or "general",
            )
            # Override to domain
            info.model_type = ModelType.DOMAIN
            info.confidence = 0.95
            return info
        elif model_type == "general":
            info = self.classifier.classify(self.model_path)
            info.model_type = ModelType.GENERAL
            info.domain = DomainType.GENERAL
            info.confidence = 0.95
            return info
        else:
            return self.classifier.classify(self.model_path)
    
    def _route_workflow(
        self,
        model_info: ModelInfo,
        stability_level: str,
        quantization_format: str,
        algorithm: Optional[str],
        mixing_strategy: Optional[str],
    ) -> WorkflowConfig:
        """Route to appropriate workflow."""
        stability_map = {
            "high": StabilityLevel.HIGH,
            "medium": StabilityLevel.MEDIUM,
            "low": StabilityLevel.LOW,
        }
        
        format_map = {
            "w4a16": QuantizationFormat.W4A16,
            "w8a16": QuantizationFormat.W8A16,
            "w8a8": QuantizationFormat.W8A8,
        }
        
        return self.router.route(
            model_info=model_info,
            stability_level=stability_map.get(stability_level, StabilityLevel.HIGH),
            quant_format=format_map.get(quantization_format, QuantizationFormat.W4A16),
            algorithm_override=algorithm,
            mixing_strategy=mixing_strategy,
        )
    
    def _prepare_calibration_data(
        self,
        workflow_config: WorkflowConfig,
        custom_data: Optional[Dataset],
        eval_datasets: Optional[List[str]],
    ) -> tuple:
        """Prepare calibration data based on workflow."""
        calib_info = {
            "source": "custom" if custom_data else "auto",
            "workflow_type": workflow_config.workflow_type.value,
        }
        
        # Use custom data if provided
        if custom_data is not None:
            calib_info["samples"] = len(custom_data)
            return custom_data, calib_info
        
        full_config = workflow_config.full_config
        num_samples = full_config.data_volume.num_samples
        seq_length = full_config.data_volume.sequence_length
        
        # Override from YAML config if available
        acdm_config = self.config.get("data", {}).get("acdm", {})
        if acdm_config.get("candidate_pool_size"):
            candidate_pool_size = acdm_config["candidate_pool_size"]
        else:
            candidate_pool_size = 5000
        
        if workflow_config.workflow_type == WorkflowType.DOMAIN_GPTQ:
            # Task-aligned selection for domain models
            matcher = TaskAlignedMatcher(
                tokenizer=self.tokenizer,
                config=TaskMatchConfig(
                    max_samples=num_samples,
                    max_seq_length=seq_length,
                ),
            )
            
            model_info = self._model_info
            data = matcher.get_domain_data(
                domain=model_info.domain,
                num_samples=num_samples,
            )
            
            calib_info["source"] = "task_aligned"
            calib_info["domain"] = model_info.domain.value
            calib_info["samples"] = len(data)
            
            return data, calib_info
        
        else:
            # ACDM selection for general models
            acdm_selector = ACDMSelector(
                model_path=self.model_path,
                config=ACDMConfig(
                    eval_samples_per_dataset=acdm_config.get("eval_samples_per_dataset", 128),
                    selected_samples=num_samples,
                    max_seq_length=seq_length,
                    device=self.device,
                    gamma=acdm_config.get("gamma", 1.0),
                ),
                tokenizer=self.tokenizer,
            )
            
            # Compute centroids
            eval_list = eval_datasets or acdm_config.get("eval_datasets", ["mmlu", "gsm8k", "humaneval"])
            centroids = acdm_selector.compute_centroids(eval_datasets=eval_list)
            
            # Load candidate pool
            matcher = TaskAlignedMatcher(
                tokenizer=self.tokenizer,
                config=TaskMatchConfig(
                    max_samples=candidate_pool_size,
                    max_seq_length=seq_length,
                ),
            )
            
            candidate_pool = matcher.get_domain_data(
                domain=DomainType.GENERAL,
                num_samples=candidate_pool_size,
            )
            
            # Select via ACDM
            data, scored = acdm_selector.select_samples(
                candidate_pool,
                centroids=centroids,
                num_samples=num_samples,
            )
            
            calib_info["source"] = "acdm"
            calib_info["eval_datasets"] = eval_list
            calib_info["samples"] = len(data)
            calib_info["distance_range"] = {
                "min": scored[0].distance if scored else 0,
                "max": scored[-1].distance if scored else 0,
            }
            
            # Apply mixing if enabled
            if workflow_config.use_mixing and workflow_config.mixing_ratios:
                mixer = DataMixer()
                calib_info["mixing"] = workflow_config.mixing_ratios
            
            return data, calib_info
    
    def _run_quantization(
        self,
        workflow_config: WorkflowConfig,
        calibration_data: Dataset,
        output_dir: str,
    ):
        """Run quantization with appropriate algorithm."""
        full_config = workflow_config.full_config
        algorithm = workflow_config.algorithm
        
        seq_length = full_config.data_volume.sequence_length
        num_samples = min(len(calibration_data), full_config.data_volume.num_samples)
        
        # Get algorithm-specific config from YAML
        quant_config = self.config.get("quantization", {})
        
        if algorithm == "AWQ":
            awq_config = quant_config.get("awq", {})
            quantizer = AWQQuantizer(
                model_path=self.model_path,
                config=AWQConfig(
                    num_bits=4 if "w4" in full_config.hyperparams.format.value else 8,
                    group_size=quant_config.get("group_size", full_config.hyperparams.group_size),
                    symmetric=quant_config.get("symmetric", full_config.hyperparams.symmetric),
                    duo_scaling=awq_config.get("duo_scaling", True),
                ),
            )
            
            return quantizer.quantize(
                calibration_data=calibration_data,
                output_dir=output_dir,
                num_samples=num_samples,
                max_seq_length=seq_length,
                device=self.device,
            )
        
        elif algorithm == "GPTQ":
            gptq_config = quant_config.get("gptq", {})
            quantizer = GPTQQuantizer(
                model_path=self.model_path,
                config=GPTQConfig(
                    format=full_config.hyperparams.format.value,
                    group_size=quant_config.get("group_size", full_config.hyperparams.group_size),
                    symmetric=quant_config.get("symmetric", full_config.hyperparams.symmetric),
                    block_size=gptq_config.get("block_size", 128),
                    dampening_frac=gptq_config.get("dampening_frac", 0.01),
                ),
            )
            
            return quantizer.quantize(
                calibration_data=calibration_data,
                output_dir=output_dir,
                num_samples=num_samples,
                max_seq_length=seq_length,
                device=self.device,
            )
        
        elif algorithm in ["SmoothQuant+GPTQ", "SmoothQuant"]:
            sq_config = quant_config.get("smoothquant", {})
            quantizer = SmoothQuantGPTQQuantizer(
                model_path=self.model_path,
                config=SmoothQuantGPTQConfig(
                    format=full_config.hyperparams.format.value,
                    smooth_alpha=sq_config.get("alpha", 0.8),
                ),
            )
            
            return quantizer.quantize(
                calibration_data=calibration_data,
                output_dir=output_dir,
                num_samples=num_samples,
                max_seq_length=seq_length,
                device=self.device,
            )
        
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    
    def _generate_experiment_name(
        self,
        model_info: ModelInfo,
        workflow_config: WorkflowConfig,
    ) -> str:
        """Generate experiment name."""
        model_name = model_info.model_name.replace("/", "_")[:30]
        algorithm = workflow_config.algorithm
        fmt = workflow_config.full_config.hyperparams.format.value
        
        return f"{model_name}_{algorithm}_{fmt}"
    
    def get_workflow_summary(
        self,
        model_type: Optional[str] = None,
        domain_hint: Optional[str] = None,
        stability_level: Optional[str] = None,
        quantization_format: Optional[str] = None,
    ) -> str:
        """
        Get workflow summary without running quantization.
        
        Useful for previewing what the toolkit will do.
        """
        # Apply config defaults
        model_type = model_type or self._get_config_value("model", "type", default="auto")
        stability_level = stability_level or self._get_config_value("stability", "level", default="high")
        quantization_format = quantization_format or self._get_config_value("quantization", "format", default="w4a16")
        
        model_info = self._classify_model(model_type, domain_hint)
        
        stability_map = {
            "high": StabilityLevel.HIGH,
            "medium": StabilityLevel.MEDIUM,
            "low": StabilityLevel.LOW,
        }
        
        format_map = {
            "w4a16": QuantizationFormat.W4A16,
            "w8a16": QuantizationFormat.W8A16,
            "w8a8": QuantizationFormat.W8A8,
        }
        
        workflow_config = self.router.route(
            model_info=model_info,
            stability_level=stability_map.get(stability_level, StabilityLevel.HIGH),
            quant_format=format_map.get(quantization_format, QuantizationFormat.W4A16),
        )
        
        return self.router.get_workflow_summary(workflow_config)
    
    def print_config(self) -> None:
        """Print current loaded configuration."""
        import json
        print("\n" + "=" * 50)
        print("Loaded Configuration")
        print("=" * 50)
        print(json.dumps(self.config, indent=2, default=str))
        print("=" * 50)
