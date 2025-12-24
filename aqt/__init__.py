"""
Adaptive Quantization Toolkit (AQT)
===================================

Model-adaptive LLM quantization with intelligent calibration data selection.

Main Components:
- AdaptiveQuantizer: High-level API for automated quantization
- ModelClassifier: Model type classification (domain vs general)
- DataSelector: ACDM-based and task-aligned data selection
- QuantizationEngine: AWQ/GPTQ quantization execution

Example:
    >>> from aqt import AdaptiveQuantizer
    >>> quantizer = AdaptiveQuantizer(model_path="path/to/model")
    >>> result = quantizer.run(model_type="auto")
"""

from aqt.core.classifier import ModelClassifier
from aqt.core.advisor import ConfigurationAdvisor
from aqt.core.router import WorkflowRouter
from aqt.data.acdm import ACDMSelector
from aqt.data.task_matcher import TaskAlignedMatcher
from aqt.data.mixer import DataMixer
from aqt.algorithms.awq import AWQQuantizer
from aqt.algorithms.gptq import GPTQQuantizer
from aqt.main import AdaptiveQuantizer

__version__ = "0.1.0"
__author__ = "Your Name"

__all__ = [
    "AdaptiveQuantizer",
    "ModelClassifier",
    "ConfigurationAdvisor",
    "WorkflowRouter",
    "ACDMSelector",
    "TaskAlignedMatcher",
    "DataMixer",
    "AWQQuantizer",
    "GPTQQuantizer",
]
