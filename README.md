# Adaptive Quantization Toolkit

<p align="center">
  <img src="docs/logo.png" alt="AQT Logo" width="200"/>
</p>

<p align="center">
  <strong>Model-Adaptive LLM Quantization with Intelligent Calibration Data Selection</strong>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#documentation">Documentation</a> •
  <a href="#citation">Citation</a>
</p>

---

## Overview

**Adaptive Quantization Toolkit (AQT)** is a comprehensive model-adaptive toolkit that automates the entire calibration pipeline from model profiling to configuration deployment. The toolkit emphasizes *model adaptivity*—tailoring calibration strategies based on whether the target model is domain-specialized or general-purpose.

### Key Design Philosophy

- **Model-Adaptive Routing**: Automatically classifies models and routes to optimal quantization workflows
- **ACDM-Based Selection**: Uses Activation Centroid Distance Metric for intelligent calibration data curation
- **Stability-Driven Configuration**: Recommends optimal sequence length and sample size based on stability requirements
- **Production-Ready**: Generates deployment-ready configurations and curated calibration datasets

## Features

### 🎯 Model Type Classification
- Automatic detection of domain-specialized vs. general-purpose models
- Task-aligned routing for optimal quantization strategies

### 📊 Intelligent Data Selection
- **ACDM (Activation Centroid Distance Metric)**: Automatic calibration dataset filtering based on activation space similarity
- **Multi-Source Mixing**: Diversity-preserving calibration for general models
- **Task-Aligned Matching**: Direct domain alignment for specialized models

### ⚙️ Algorithm Support
- **AWQ**: Activation-aware Weight Quantization (recommended for general models)
- **GPTQ**: Post-Training Quantization (recommended for domain models)
- **SmoothQuant+GPTQ**: Hybrid approach for W8A8 quantization

### 📈 Hyperparameter Optimization
- Automatic group size selection
- Symmetric/Asymmetric mode recommendation
- Per-channel vs. group quantization guidance

## Installation

### Prerequisites

- Python >= 3.9
- CUDA >= 11.8
- PyTorch >= 2.0

### Install from Source

```bash
git clone https://github.com/yourusername/adaptive-quant-toolkit.git
cd adaptive-quant-toolkit
pip install -e .
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Basic Usage (CLI)

```bash
# Analyze and quantize a model
aqt quantize --model /path/to/model --output ./quantized_model

# With explicit model type
aqt quantize --model /path/to/model --model-type domain --domain code

# General model with ACDM selection
aqt quantize --model /path/to/model --model-type general --use-acdm
```

### 2. Python API

```python
from aqt import AdaptiveQuantizer

# Initialize the toolkit
quantizer = AdaptiveQuantizer(
    model_path="/path/to/your/model",
    output_dir="./quantized_output"
)

# Run the full pipeline
result = quantizer.run(
    model_type="auto",  # auto, domain, general
    stability_level="high",  # high, medium, low
    quantization_format="w4a16"
)

print(f"Quantized model saved to: {result.output_path}")
```

### 3. Step-by-Step Pipeline

```python
from aqt import ModelClassifier, DataSelector, QuantizationEngine

# Step 1: Classify model type
classifier = ModelClassifier()
model_info = classifier.analyze("/path/to/model")
print(f"Model Type: {model_info.type}")  # 'domain' or 'general'

# Step 2: Select calibration data
selector = DataSelector(model_info)
if model_info.type == "domain":
    calib_data = selector.task_aligned_selection(domain="code")
else:
    calib_data = selector.acdm_selection(
        eval_datasets=["mmlu", "gsm8k", "humaneval"],
        num_samples=256
    )

# Step 3: Run quantization
engine = QuantizationEngine(model_info)
result = engine.quantize(
    algorithm="AWQ" if model_info.type == "general" else "GPTQ",
    calibration_data=calib_data,
    config={"format": "w4a16", "group_size": 128}
)
```

## Project Structure

```
adaptive-quant-toolkit/
├── aqt/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── classifier.py      # Model type classification
│   │   ├── advisor.py         # Configuration recommendation
│   │   └── router.py          # Workflow routing
│   ├── data/
│   │   ├── __init__.py
│   │   ├── acdm.py            # ACDM-based selection
│   │   ├── task_matcher.py    # Task-aligned matching
│   │   ├── mixer.py           # Multi-source mixing
│   │   └── preprocessor.py    # Dataset preprocessing
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── awq.py             # AWQ implementation
│   │   ├── gptq.py            # GPTQ implementation
│   │   └── smoothquant.py     # SmoothQuant implementation
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── activation.py      # Activation observers
│   │   ├── gpu.py             # GPU utilities
│   │   └── io.py              # I/O utilities
│   └── cli.py                 # Command-line interface
├── configs/
│   ├── default.yaml           # Default configurations
│   ├── domain_presets/        # Domain-specific presets
│   └── hyperparams/           # Hyperparameter configs
├── scripts/
│   ├── preprocess_datasets.py # Dataset preprocessing
│   ├── compute_centroids.py   # Centroid computation
│   └── batch_quantize.py      # Batch quantization
├── tests/
│   ├── test_classifier.py
│   ├── test_acdm.py
│   └── test_quantization.py
├── docs/
│   ├── getting_started.md
│   ├── api_reference.md
│   └── tutorials/
├── examples/
│   ├── basic_usage.py
│   ├── domain_model.py
│   └── custom_pipeline.py
├── requirements.txt
├── setup.py
├── pyproject.toml
└── README.md
```

## Documentation

### Model Classification

The toolkit automatically classifies models based on:
- Fine-tuning history and training data distribution
- Capability profile breadth
- User-specified domain hints

| Model Type | Characteristics | Recommended Algorithm |
|------------|-----------------|----------------------|
| Domain | Fine-tuned on specialized corpora | GPTQ |
| General | Broad capability profile | AWQ |

### ACDM (Activation Centroid Distance Metric)

For general-purpose models, ACDM ranks calibration candidates by distributional proximity to evaluation benchmarks:

$$D_{\text{layer}}^{(l)}(\mathcal{C}, s) = \|\mu_\mathcal{C}^{(l)} - \mu_s^{(l)}\|^2 + \gamma \|\sigma_\mathcal{C}^{(l)} - \sigma_s^{(l)}\|^2$$

where $\mu^{(l)}$ and $\sigma^{(l)}$ denote mean and standard deviation of activations.

### Stability-Driven Recommendations

| Stability Level | Sequence Length | Sample Size (AWQ) | Sample Size (GPTQ) |
|-----------------|-----------------|-------------------|-------------------|
| High (σ < 0.005) | ≥ 1024 | 32-64 | 128-256 |
| Medium (σ < 0.017) | 512 | 16 | 64 |
| Low (prototyping) | 256 | 8 | 32 |

### Hyperparameter Recommendations

| Format | Mode | Group Size | GPTQ Score | AWQ Score |
|--------|------|------------|------------|-----------|
| W4A16 | Symmetric | 32 | 0.7000 | 0.6892 |
| W8A16 | Asymmetric | 64 | 0.7037 | - |
| W8A8 | Per-channel Asym | - | 0.6872 | - |

## Configuration

### Default Configuration (YAML)

```yaml
model:
  type: auto  # auto, domain, general
  domain: null  # code, math, biomedical, legal, etc.

data:
  acdm:
    enabled: true
    gamma: 1.0
    eval_datasets:
      - mmlu
      - gsm8k
      - humaneval
  mixing:
    enabled: true
    strategy: "math+general"
    ratio: [0.3, 0.7]

quantization:
  algorithm: auto  # auto, AWQ, GPTQ
  format: w4a16
  symmetric: true
  group_size: 128

stability:
  level: high  # high, medium, low
  seq_length: 1024
  num_samples: 64
```

## Examples

### Domain Model (Code)

```python
from aqt import AdaptiveQuantizer

quantizer = AdaptiveQuantizer(
    model_path="/path/to/code-llm",
    output_dir="./quantized"
)

# Domain models use GPTQ with task-aligned data
result = quantizer.run(
    model_type="domain",
    domain="code",
    quantization_format="w4a16"
)
```

### General Model with Custom Mixing

```python
from aqt import AdaptiveQuantizer

quantizer = AdaptiveQuantizer(
    model_path="/path/to/general-llm",
    output_dir="./quantized"
)

# General models use AWQ with ACDM selection and mixing
result = quantizer.run(
    model_type="general",
    mixing_strategy={
        "datasets": ["S-math", "G"],
        "ratios": [0.3, 0.7]
    },
    quantization_format="w4a16"
)
```

## Benchmarks

Performance on Qwen2.5-7B-Instruct:

| Method | Calibration | MMLU | GSM8K | HumanEval | Avg |
|--------|-------------|------|-------|-----------|-----|
| AWQ | Random | 68.2 | 71.5 | 62.1 | 67.3 |
| AWQ | ACDM | 70.1 | 74.3 | 65.8 | 70.1 |
| AWQ | ACDM+Mix | 71.8 | 76.2 | 67.4 | 71.8 |
| GPTQ | Task-Aligned | 69.5 | 75.1 | 68.2 | 70.9 |

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Development Setup

```bash
git clone https://github.com/yourusername/adaptive-quant-toolkit.git
cd adaptive-quant-toolkit
pip install -e ".[dev]"
pytest tests/
```

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{adaptive_quant_toolkit,
  title = {Model-Adaptive Calibration for Post-Training Quantization: Data Characteristics and Hyperparameter Optimization},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/ENTER-FACTORY/adaptive-quant-toolkit}
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [llm-compressor](https://github.com/vllm-project/llm-compressor) for quantization backends
- [Transformers](https://github.com/huggingface/transformers) for model loading
- [Datasets](https://github.com/huggingface/datasets) for data handling
