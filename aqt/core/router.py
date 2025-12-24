"""
Workflow Router Module

Routes to specialized calibration pipelines based on model classification
and quantization precision requirements.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from aqt.core.classifier import ModelInfo, ModelType, DomainType
from aqt.core.advisor import (
    ConfigurationAdvisor,
    StabilityLevel,
    QuantizationFormat,
    FullConfig,
)


class WorkflowType(Enum):
    """Workflow type enumeration."""
    DOMAIN_GPTQ = "domain_gptq"
    GENERAL_AWQ = "general_awq"
    HYBRID = "hybrid"


@dataclass
class WorkflowConfig:
    """Complete workflow configuration."""
    workflow_type: WorkflowType
    algorithm: str
    use_acdm: bool
    use_mixing: bool
    task_aligned: bool
    data_sources: List[str]
    mixing_ratios: Optional[Dict[str, float]]
    full_config: FullConfig
    
    def to_dict(self) -> Dict:
        return {
            "workflow_type": self.workflow_type.value,
            "algorithm": self.algorithm,
            "use_acdm": self.use_acdm,
            "use_mixing": self.use_mixing,
            "task_aligned": self.task_aligned,
            "data_sources": self.data_sources,
            "mixing_ratios": self.mixing_ratios,
            "sequence_length": self.full_config.data_volume.sequence_length,
            "num_samples": self.full_config.data_volume.num_samples,
            "symmetric": self.full_config.hyperparams.symmetric,
            "group_size": self.full_config.hyperparams.group_size,
            "format": self.full_config.hyperparams.format.value,
        }


class WorkflowRouter:
    """
    Workflow router for model-adaptive quantization.
    
    Routes to specialized pipelines based on model classification:
    
    Domain Model Workflow (GPTQ):
    - Selected for specialized models due to superior task-aligned performance
    - Proceeds directly to task-specific data matching without mixing
    - Preserves domain fidelity
    
    General Model Workflow (AWQ):
    - Prioritized for general-purpose models (4.2% average advantage in w4a16)
    - Robust to distribution shifts
    - Activates ACDM-based data curation and multi-source mixing
    """
    
    # Domain-specific data source mapping
    DOMAIN_DATA_SOURCES = {
        DomainType.CODE: ["S-code"],
        DomainType.MATH: ["S-math"],
        DomainType.BIOMEDICAL: ["S-bio"],
        DomainType.LEGAL: ["S-legal"],
        DomainType.FINANCE: ["S-finance"],
        DomainType.GENERAL: ["G"],
    }
    
    # Default mixing strategies for general models
    DEFAULT_MIXING_STRATEGIES = {
        "balanced": {"S-math": 0.3, "G": 0.7},
        "code_focused": {"S-code": 0.5, "G": 0.5},
        "math_focused": {"S-math": 0.5, "G": 0.5},
        "diverse": {"S-code": 0.3, "S-math": 0.3, "G": 0.4},
    }
    
    def __init__(self, advisor: Optional[ConfigurationAdvisor] = None):
        """
        Initialize workflow router.
        
        Args:
            advisor: Configuration advisor instance
        """
        self.advisor = advisor or ConfigurationAdvisor()
    
    def route(
        self,
        model_info: ModelInfo,
        stability_level: StabilityLevel = StabilityLevel.HIGH,
        quant_format: QuantizationFormat = QuantizationFormat.W4A16,
        algorithm_override: Optional[str] = None,
        mixing_strategy: Optional[str] = None,
        custom_mixing: Optional[Dict[str, float]] = None,
    ) -> WorkflowConfig:
        """
        Route to appropriate workflow based on model type.
        
        Args:
            model_info: Model classification information
            stability_level: Required stability level
            quant_format: Target quantization format
            algorithm_override: Optional algorithm override
            mixing_strategy: Preset mixing strategy name
            custom_mixing: Custom mixing ratios
            
        Returns:
            WorkflowConfig with complete workflow specification
        """
        # Determine algorithm
        if algorithm_override:
            algorithm = algorithm_override.upper()
        else:
            algorithm = self.advisor.select_algorithm(model_info)
        
        # Get full configuration
        full_config = self.advisor.get_full_recommendation(
            model_info=model_info,
            stability_level=stability_level,
            quant_format=quant_format,
            algorithm=algorithm,
        )
        
        # Route based on model type
        if model_info.is_domain_model:
            return self._create_domain_workflow(
                model_info, algorithm, full_config
            )
        else:
            return self._create_general_workflow(
                model_info, algorithm, full_config,
                mixing_strategy, custom_mixing
            )
    
    def _create_domain_workflow(
        self,
        model_info: ModelInfo,
        algorithm: str,
        full_config: FullConfig,
    ) -> WorkflowConfig:
        """
        Create domain model workflow (GPTQ-based).
        
        For domain-specialized models using GPTQ:
        - Bypasses distribution-based selection in favor of direct task alignment
        - No mixing policy: avoids multi-source mixing to prevent distribution dilution
        - Single-source domain data outperforms mixed strategies
        """
        # Get domain-specific data sources
        domain = model_info.domain
        if domain in self.DOMAIN_DATA_SOURCES:
            data_sources = self.DOMAIN_DATA_SOURCES[domain]
        else:
            data_sources = ["G"]  # fallback to general
        
        return WorkflowConfig(
            workflow_type=WorkflowType.DOMAIN_GPTQ,
            algorithm=algorithm,
            use_acdm=False,  # No ACDM for domain models
            use_mixing=False,  # No mixing for domain models
            task_aligned=True,
            data_sources=data_sources,
            mixing_ratios=None,
            full_config=full_config,
        )
    
    def _create_general_workflow(
        self,
        model_info: ModelInfo,
        algorithm: str,
        full_config: FullConfig,
        mixing_strategy: Optional[str],
        custom_mixing: Optional[Dict[str, float]],
    ) -> WorkflowConfig:
        """
        Create general model workflow (AWQ-based).
        
        For general-purpose models using AWQ:
        - Activates ACDM-based data curation for diversity-preserving selection
        - Multi-source mixing to construct diversity-preserving calibration sets
        - Default: S-math+G (3:7) mixture for 9.8% improvement over single-source
        """
        # Determine mixing ratios
        if custom_mixing:
            mixing_ratios = custom_mixing
        elif mixing_strategy and mixing_strategy in self.DEFAULT_MIXING_STRATEGIES:
            mixing_ratios = self.DEFAULT_MIXING_STRATEGIES[mixing_strategy]
        else:
            # Default: S-math+G (3:7) based on experimental results
            mixing_ratios = {"S-math": 0.3, "G": 0.7}
        
        data_sources = list(mixing_ratios.keys())
        
        return WorkflowConfig(
            workflow_type=WorkflowType.GENERAL_AWQ,
            algorithm=algorithm,
            use_acdm=True,
            use_mixing=True,
            task_aligned=False,
            data_sources=data_sources,
            mixing_ratios=mixing_ratios,
            full_config=full_config,
        )
    
    def get_workflow_summary(self, workflow_config: WorkflowConfig) -> str:
        """Get human-readable workflow summary."""
        lines = [
            f"Workflow Type: {workflow_config.workflow_type.value}",
            f"Algorithm: {workflow_config.algorithm}",
            f"",
            "Data Configuration:",
            f"  - ACDM Selection: {'Enabled' if workflow_config.use_acdm else 'Disabled'}",
            f"  - Multi-Source Mixing: {'Enabled' if workflow_config.use_mixing else 'Disabled'}",
            f"  - Task Aligned: {'Yes' if workflow_config.task_aligned else 'No'}",
            f"  - Data Sources: {', '.join(workflow_config.data_sources)}",
        ]
        
        if workflow_config.mixing_ratios:
            lines.append(f"  - Mixing Ratios: {workflow_config.mixing_ratios}")
        
        lines.extend([
            f"",
            "Quantization Parameters:",
            f"  - Sequence Length: {workflow_config.full_config.data_volume.sequence_length}",
            f"  - Sample Count: {workflow_config.full_config.data_volume.num_samples}",
            f"  - Format: {workflow_config.full_config.hyperparams.format.value}",
            f"  - Symmetric: {workflow_config.full_config.hyperparams.symmetric}",
            f"  - Group Size: {workflow_config.full_config.hyperparams.group_size}",
        ])
        
        if workflow_config.full_config.warnings:
            lines.extend([f"", "Warnings:"])
            for warning in workflow_config.full_config.warnings:
                lines.append(f"  ⚠️ {warning}")
        
        return "\n".join(lines)
