"""
Model Type Classification Module

Analyzes target model characteristics to determine specialization level.
This classification drives all downstream decisions in the calibration pipeline.
"""

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
from transformers import AutoConfig, AutoTokenizer


class ModelType(Enum):
    """Model type enumeration."""
    DOMAIN = "domain"
    GENERAL = "general"
    UNKNOWN = "unknown"


class DomainType(Enum):
    """Domain type for specialized models."""
    CODE = "code"
    MATH = "math"
    BIOMEDICAL = "biomedical"
    LEGAL = "legal"
    FINANCE = "finance"
    GENERAL = "general"
    UNKNOWN = "unknown"


@dataclass
class ModelInfo:
    """Container for model classification results."""
    model_path: str
    model_type: ModelType
    domain: DomainType
    model_name: str
    architecture: str
    num_parameters: int
    confidence: float
    metadata: Dict = field(default_factory=dict)
    
    @property
    def is_domain_model(self) -> bool:
        return self.model_type == ModelType.DOMAIN
    
    @property
    def is_general_model(self) -> bool:
        return self.model_type == ModelType.GENERAL
    
    def to_dict(self) -> Dict:
        return {
            "model_path": self.model_path,
            "model_type": self.model_type.value,
            "domain": self.domain.value,
            "model_name": self.model_name,
            "architecture": self.architecture,
            "num_parameters": self.num_parameters,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


class ModelClassifier:
    """
    Model type classifier for determining domain-specialized vs general-purpose models.
    
    Classification Logic:
    - Users specify the model's intended domain or provide representative evaluation samples
    - For domain-specific models: routes to task-aligned GPTQ workflows
    - For general-purpose models: activates ACDM-based data curation and mixture strategies
    
    Rationale:
    - Domain models benefit from precise task alignment where calibration data mirrors deployment
    - General models require diversity-preserving calibration to prevent distribution collapse
    """
    
    # Known domain model patterns
    DOMAIN_PATTERNS = {
        DomainType.CODE: [
            "code", "coder", "codellama", "starcoder", "wizardcoder", 
            "deepseek-coder", "codegen", "santacoder", "replit"
        ],
        DomainType.MATH: [
            "math", "mathcoder", "wizardmath", "metamath", "llemma",
            "deepseek-math", "mammoth", "mathstral"
        ],
        DomainType.BIOMEDICAL: [
            "bio", "med", "clinical", "pubmed", "biogpt", "meditron",
            "biomistral", "medllama"
        ],
        DomainType.LEGAL: [
            "legal", "law", "saul", "lexlm"
        ],
        DomainType.FINANCE: [
            "finance", "finma", "bloombergpt", "fingpt"
        ],
    }
    
    # General model patterns
    GENERAL_PATTERNS = [
        "instruct", "chat", "base", "llama", "mistral", "qwen", 
        "phi", "gemma", "falcon", "mpt", "pythia", "opt", "bloom"
    ]
    
    def __init__(
        self,
        trust_remote_code: bool = True,
        device: str = "cpu",
    ):
        """
        Initialize the model classifier.
        
        Args:
            trust_remote_code: Whether to trust remote code in model configs
            device: Device for any model loading operations
        """
        self.trust_remote_code = trust_remote_code
        self.device = device
    
    def classify(
        self,
        model_path: str,
        domain_hint: Optional[str] = None,
        evaluation_samples: Optional[List[str]] = None,
    ) -> ModelInfo:
        """
        Classify model type based on various signals.
        
        Args:
            model_path: Path to the model or HuggingFace model ID
            domain_hint: Optional domain hint from user (code, math, etc.)
            evaluation_samples: Optional representative evaluation samples
            
        Returns:
            ModelInfo containing classification results
        """
        # Load model config
        config = self._load_config(model_path)
        model_name = self._extract_model_name(model_path)
        
        # Classification priority:
        # 1. User-specified domain hint
        # 2. Model name pattern matching
        # 3. Config analysis
        # 4. Evaluation sample analysis (if provided)
        
        model_type = ModelType.UNKNOWN
        domain = DomainType.UNKNOWN
        confidence = 0.0
        metadata = {}
        
        # Priority 1: User domain hint
        if domain_hint:
            domain = self._parse_domain_hint(domain_hint)
            if domain != DomainType.UNKNOWN:
                model_type = ModelType.DOMAIN if domain != DomainType.GENERAL else ModelType.GENERAL
                confidence = 0.95
                metadata["classification_source"] = "user_hint"
        
        # Priority 2: Model name pattern matching
        if model_type == ModelType.UNKNOWN:
            detected_domain = self._detect_domain_from_name(model_name)
            if detected_domain != DomainType.UNKNOWN:
                domain = detected_domain
                model_type = ModelType.DOMAIN
                confidence = 0.85
                metadata["classification_source"] = "name_pattern"
            elif self._is_general_model_name(model_name):
                domain = DomainType.GENERAL
                model_type = ModelType.GENERAL
                confidence = 0.80
                metadata["classification_source"] = "name_pattern"
        
        # Priority 3: Config analysis
        if model_type == ModelType.UNKNOWN:
            config_analysis = self._analyze_config(config)
            if config_analysis.get("is_domain"):
                domain = config_analysis.get("domain", DomainType.UNKNOWN)
                model_type = ModelType.DOMAIN
                confidence = 0.70
            else:
                domain = DomainType.GENERAL
                model_type = ModelType.GENERAL
                confidence = 0.60
            metadata["classification_source"] = "config_analysis"
            metadata["config_hints"] = config_analysis
        
        # Calculate model size
        num_params = self._estimate_parameters(config)
        
        return ModelInfo(
            model_path=model_path,
            model_type=model_type,
            domain=domain,
            model_name=model_name,
            architecture=getattr(config, "model_type", "unknown"),
            num_parameters=num_params,
            confidence=confidence,
            metadata=metadata,
        )
    
    def _load_config(self, model_path: str):
        """Load model configuration."""
        try:
            return AutoConfig.from_pretrained(
                model_path, 
                trust_remote_code=self.trust_remote_code
            )
        except Exception as e:
            raise ValueError(f"Failed to load model config from {model_path}: {e}")
    
    def _extract_model_name(self, model_path: str) -> str:
        """Extract model name from path."""
        path = Path(model_path)
        return path.name.lower() if path.exists() else model_path.split("/")[-1].lower()
    
    def _parse_domain_hint(self, hint: str) -> DomainType:
        """Parse user-provided domain hint."""
        hint_lower = hint.lower().strip()
        domain_map = {
            "code": DomainType.CODE,
            "coding": DomainType.CODE,
            "programming": DomainType.CODE,
            "math": DomainType.MATH,
            "mathematics": DomainType.MATH,
            "mathematical": DomainType.MATH,
            "bio": DomainType.BIOMEDICAL,
            "biomedical": DomainType.BIOMEDICAL,
            "medical": DomainType.BIOMEDICAL,
            "clinical": DomainType.BIOMEDICAL,
            "legal": DomainType.LEGAL,
            "law": DomainType.LEGAL,
            "finance": DomainType.FINANCE,
            "financial": DomainType.FINANCE,
            "general": DomainType.GENERAL,
            "chat": DomainType.GENERAL,
            "instruct": DomainType.GENERAL,
        }
        return domain_map.get(hint_lower, DomainType.UNKNOWN)
    
    def _detect_domain_from_name(self, model_name: str) -> DomainType:
        """Detect domain from model name patterns."""
        name_lower = model_name.lower()
        
        for domain, patterns in self.DOMAIN_PATTERNS.items():
            for pattern in patterns:
                if pattern in name_lower:
                    return domain
        
        return DomainType.UNKNOWN
    
    def _is_general_model_name(self, model_name: str) -> bool:
        """Check if model name suggests general-purpose model."""
        name_lower = model_name.lower()
        
        # Check for general patterns
        for pattern in self.GENERAL_PATTERNS:
            if pattern in name_lower:
                # Make sure it's not a domain model
                for domain_patterns in self.DOMAIN_PATTERNS.values():
                    for dp in domain_patterns:
                        if dp in name_lower:
                            return False
                return True
        
        return False
    
    def _analyze_config(self, config) -> Dict:
        """Analyze model config for domain hints."""
        hints = {
            "is_domain": False,
            "domain": DomainType.UNKNOWN,
            "indicators": [],
        }
        
        # Check for domain-specific vocab sizes (rough heuristics)
        vocab_size = getattr(config, "vocab_size", 0)
        
        # Code models often have larger vocab for code tokens
        if vocab_size > 100000:
            hints["indicators"].append("large_vocab")
        
        # Check for special config attributes
        if hasattr(config, "task_specific_params"):
            hints["indicators"].append("task_specific_params")
            hints["is_domain"] = True
        
        return hints
    
    def _estimate_parameters(self, config) -> int:
        """Estimate model parameter count from config."""
        try:
            hidden_size = getattr(config, "hidden_size", 4096)
            num_layers = getattr(config, "num_hidden_layers", 32)
            vocab_size = getattr(config, "vocab_size", 32000)
            intermediate_size = getattr(config, "intermediate_size", hidden_size * 4)
            
            # Rough estimation
            embedding_params = vocab_size * hidden_size
            attention_params = num_layers * 4 * hidden_size * hidden_size
            ffn_params = num_layers * 2 * hidden_size * intermediate_size
            
            total = embedding_params + attention_params + ffn_params
            return int(total)
        except:
            return 0
    
    def analyze(self, model_path: str, **kwargs) -> ModelInfo:
        """Alias for classify method."""
        return self.classify(model_path, **kwargs)
