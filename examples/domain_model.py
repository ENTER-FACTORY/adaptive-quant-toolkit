"""
Domain Model Quantization Example

This example demonstrates how to quantize domain-specialized models
(code, math, etc.) using task-aligned calibration data.

Key points:
- Domain models use GPTQ for superior task-aligned performance
- Task-aligned data matching from domain-specific sources
- No data mixing to prevent capability dilution
"""

from aqt import AdaptiveQuantizer
from aqt.core.classifier import ModelClassifier


def quantize_code_model():
    """Quantize a code-specialized model."""
    print("=" * 60)
    print("Quantizing Code Model")
    print("=" * 60)
    
    # Initialize quantizer
    quantizer = AdaptiveQuantizer(
        model_path="deepseek-ai/deepseek-coder-6.7b-instruct",
        output_dir="./quantized_models/code",
    )
    
    # Quantize with domain hint
    result = quantizer.run(
        model_type="domain",
        domain_hint="code",
        stability_level="high",
        quantization_format="w4a16",
        # GPTQ will be auto-selected for domain models
    )
    
    print_result(result)
    return result


def quantize_math_model():
    """Quantize a math-specialized model."""
    print("=" * 60)
    print("Quantizing Math Model")
    print("=" * 60)
    
    quantizer = AdaptiveQuantizer(
        model_path="deepseek-ai/deepseek-math-7b-instruct",
        output_dir="./quantized_models/math",
    )
    
    result = quantizer.run(
        model_type="domain",
        domain_hint="math",
        stability_level="high",
        quantization_format="w4a16",
    )
    
    print_result(result)
    return result


def auto_detect_domain():
    """Let the toolkit auto-detect domain from model name."""
    print("=" * 60)
    print("Auto-detecting Domain")
    print("=" * 60)
    
    # The classifier will detect "coder" in the name
    classifier = ModelClassifier()
    model_info = classifier.classify("deepseek-ai/deepseek-coder-6.7b-instruct")
    
    print(f"Model Type: {model_info.model_type.value}")
    print(f"Detected Domain: {model_info.domain.value}")
    print(f"Confidence: {model_info.confidence:.1%}")
    
    return model_info


def quantize_with_custom_data():
    """Quantize using custom domain-specific calibration data."""
    from datasets import Dataset
    
    print("=" * 60)
    print("Quantizing with Custom Data")
    print("=" * 60)
    
    # Prepare custom code samples
    code_samples = [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        "class BinaryTree:\n    def __init__(self, value):\n        self.value = value\n        self.left = None\n        self.right = None",
        # Add more domain-specific samples...
    ]
    
    # Create dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-6.7b-instruct")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    samples = []
    for text in code_samples:
        tokens = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
        samples.append({
            "input_ids": tokens["input_ids"][0].tolist(),
            "attention_mask": tokens["attention_mask"][0].tolist(),
            "text": text,
        })
    
    custom_data = Dataset.from_list(samples)
    
    # Quantize with custom data
    quantizer = AdaptiveQuantizer(
        model_path="deepseek-ai/deepseek-coder-6.7b-instruct",
        output_dir="./quantized_models/custom",
    )
    
    result = quantizer.run(
        model_type="domain",
        domain_hint="code",
        custom_calibration_data=custom_data,
    )
    
    print_result(result)
    return result


def print_result(result):
    """Print quantization result."""
    print("\n" + "-" * 40)
    if result.status == "success":
        print(f"✓ Status: Success")
        print(f"  Output: {result.output_path}")
        print(f"  Algorithm: {result.workflow_config.get('algorithm', 'unknown')}")
        print(f"  Duration: {result.duration:.1f}s")
    else:
        print(f"✗ Status: Failed")
        print(f"  Error: {result.error}")
    print("-" * 40 + "\n")


if __name__ == "__main__":
    # First, demonstrate auto-detection
    auto_detect_domain()
    
    print("\n")
    
    # Then show quantization examples
    # Uncomment to actually run:
    # quantize_code_model()
    # quantize_math_model()
    
    print("To run quantization, uncomment the function calls above.")
