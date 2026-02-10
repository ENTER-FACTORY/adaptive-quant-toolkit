Adaptive Quantization Toolkit

⚠️ Anonymous GitHub Project Notice ⚠️

This is an anonymous open-source project. All author information, contact emails and personal identifiers have been hidden for technical exchange and research purposes only.

Model-Adaptive LLM Quantization with Intelligent Calibration Data Selection

Features •
      Installation •
      Quick Start •
      Documentation •
      Citation


---
Overview

Adaptive Quantization Toolkit (AQT) is a comprehensive model-adaptive toolkit that automates the entire calibration pipeline from model profiling to configuration deployment. The toolkit emphasizes model adaptivity—tailoring calibration strategies based on whether the target model is domain-specialized or general-purpose.

Key Design Philosophy

- Model-Adaptive Routing: Automatically classifies models and routes to optimal quantization workflows

- ACDM-Based Selection: Uses Activation Centroid Distance Metric for intelligent calibration data curation

- Stability-Driven Configuration: Recommends optimal sequence length and sample size based on stability requirements

- Production-Ready: Generates deployment-ready configurations and curated calibration datasets

Features

🎯 Model Type Classification

- Automatic detection of domain-specialized vs. general-purpose models

- Task-aligned routing for optimal quantization strategies

📊 Intelligent Data Selection

- ACDM (Activation Centroid Distance Metric): Automatic calibration dataset filtering based on activation space similarity

- Multi-Source Mixing: Diversity-preserving calibration for general models

- Task-Aligned Matching: Direct domain alignment for specialized models

⚙️ Algorithm Support

- AWQ: Activation-aware Weight Quantization (recommended for general models)

- GPTQ: Post-Training Quantization (recommended for domain models)

- SmoothQuant+GPTQ: Hybrid approach for W8A8 quantization

📈 Hyperparameter Optimization

- Automatic group size selection

- Symmetric/Asymmetric mode recommendation

- Per-channel vs. group quantization guidance

Installation

Prerequisites

- Python >= 3.9

- CUDA >= 11.8

- PyTorch >= 2.0

Install from Source

git clone https://github.com/yourusername/adaptive-quant-toolkit.git
cd adaptive-quant-toolkit
pip install -e .

Install Dependencies

pip install -r requirements.txt

Quick Start

1. Basic Usage (CLI)

# Analyze and quantize a model
aqt quantize --model /path/to/model --output ./quantized_model

# With explicit model type
aqt quantize --model /path/to/model --model-type domain --domain code

# General model with ACDM selection
aqt quantize --model /path/to/model --model-type general --use-acdm

2. Python API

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

3. Step-by-Step Pipeline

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

Project Structure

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
│   │   ├── activation
