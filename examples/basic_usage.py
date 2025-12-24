"""
Basic Usage Example for Adaptive Quantization Toolkit

This example demonstrates the simplest way to use the toolkit
for quantizing a model with automatic configuration.
"""

from aqt import AdaptiveQuantizer


def main():
    # Initialize the quantizer
    quantizer = AdaptiveQuantizer(
        model_path="Qwen/Qwen2.5-7B-Instruct",  # HuggingFace model ID
        output_dir="./quantized_models",
    )
    
    # Run with automatic model type detection
    result = quantizer.run(
        model_type="auto",  # Will auto-detect domain vs general
        stability_level="high",  # Production-grade stability
        quantization_format="w4a16",  # 4-bit weights, 16-bit activations
    )
    
    # Check result
    if result.status == "success":
        print(f"✓ Model quantized successfully!")
        print(f"  Output: {result.output_path}")
        print(f"  Algorithm: {result.workflow_config.get('algorithm', 'unknown')}")
        print(f"  Duration: {result.duration:.1f} seconds")
    else:
        print(f"✗ Quantization failed: {result.error}")
    
    return result


def preview_workflow():
    """Preview what the toolkit will do without actually running quantization."""
    quantizer = AdaptiveQuantizer(
        model_path="Qwen/Qwen2.5-7B-Instruct",
        output_dir="./preview",
    )
    
    # Get workflow summary without running
    summary = quantizer.get_workflow_summary(
        model_type="auto",
        stability_level="high",
        quantization_format="w4a16",
    )
    
    print("Workflow Preview:")
    print("=" * 50)
    print(summary)
    print("=" * 50)


if __name__ == "__main__":
    # Preview first
    print("=== Workflow Preview ===\n")
    preview_workflow()
    
    # Then run
    print("\n=== Running Quantization ===\n")
    main()
