"""
Command Line Interface for Adaptive Quantization Toolkit
"""

import argparse
import sys
from pathlib import Path


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="aqt",
        description="Adaptive Quantization Toolkit - Model-adaptive LLM quantization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect model type and quantize
  aqt quantize --model /path/to/model --output ./quantized
  
  # Quantize a code model with GPTQ
  aqt quantize --model /path/to/code-model --model-type domain --domain code
  
  # Quantize a general model with ACDM selection
  aqt quantize --model /path/to/general-model --model-type general --use-acdm
  
  # Preview workflow without running
  aqt preview --model /path/to/model
  
  # Preprocess calibration datasets
  aqt preprocess --output ./preprocessed_data
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Quantize command
    quant_parser = subparsers.add_parser("quantize", help="Quantize a model")
    quant_parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Path to model or HuggingFace model ID"
    )
    quant_parser.add_argument(
        "--output", "-o",
        type=str,
        default="./quantized_output",
        help="Output directory"
    )
    quant_parser.add_argument(
        "--model-type",
        type=str,
        choices=["auto", "domain", "general"],
        default="auto",
        help="Model type (auto-detected if not specified)"
    )
    quant_parser.add_argument(
        "--domain",
        type=str,
        choices=["code", "math", "biomedical", "legal", "finance"],
        help="Domain hint for classification"
    )
    quant_parser.add_argument(
        "--algorithm",
        type=str,
        choices=["AWQ", "GPTQ", "SmoothQuant+GPTQ"],
        help="Quantization algorithm (auto-selected if not specified)"
    )
    quant_parser.add_argument(
        "--format",
        type=str,
        choices=["w4a16", "w8a16", "w8a8"],
        default="w4a16",
        help="Quantization format"
    )
    quant_parser.add_argument(
        "--stability",
        type=str,
        choices=["high", "medium", "low"],
        default="high",
        help="Stability level"
    )
    quant_parser.add_argument(
        "--mixing-strategy",
        type=str,
        choices=["balanced", "code_focused", "math_focused", "diverse"],
        help="Data mixing strategy for general models"
    )
    quant_parser.add_argument(
        "--use-acdm",
        action="store_true",
        help="Enable ACDM-based data selection"
    )
    quant_parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Target device"
    )
    quant_parser.add_argument(
        "--experiment-name",
        type=str,
        help="Custom experiment name"
    )
    
    # Preview command
    preview_parser = subparsers.add_parser("preview", help="Preview workflow without running")
    preview_parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Path to model"
    )
    preview_parser.add_argument(
        "--model-type",
        type=str,
        choices=["auto", "domain", "general"],
        default="auto",
        help="Model type"
    )
    preview_parser.add_argument(
        "--domain",
        type=str,
        help="Domain hint"
    )
    preview_parser.add_argument(
        "--format",
        type=str,
        choices=["w4a16", "w8a16", "w8a8"],
        default="w4a16",
        help="Quantization format"
    )
    preview_parser.add_argument(
        "--stability",
        type=str,
        choices=["high", "medium", "low"],
        default="high",
        help="Stability level"
    )
    
    # Preprocess command
    preprocess_parser = subparsers.add_parser("preprocess", help="Preprocess calibration datasets")
    preprocess_parser.add_argument(
        "--output", "-o",
        type=str,
        default="./preprocessed_datasets",
        help="Output directory for preprocessed datasets"
    )
    preprocess_parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Model path for tokenizer"
    )
    preprocess_parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["G", "S-code", "S-math"],
        help="Datasets to preprocess"
    )
    preprocess_parser.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        default=[64, 128, 256, 512, 1024, 2048],
        help="Token length buckets"
    )
    
    # Classify command
    classify_parser = subparsers.add_parser("classify", help="Classify model type")
    classify_parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Path to model"
    )
    classify_parser.add_argument(
        "--domain",
        type=str,
        help="Domain hint"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return 0
    
    # Execute command
    if args.command == "quantize":
        return cmd_quantize(args)
    elif args.command == "preview":
        return cmd_preview(args)
    elif args.command == "preprocess":
        return cmd_preprocess(args)
    elif args.command == "classify":
        return cmd_classify(args)
    else:
        parser.print_help()
        return 1


def cmd_quantize(args):
    """Execute quantize command."""
    from aqt import AdaptiveQuantizer
    
    quantizer = AdaptiveQuantizer(
        model_path=args.model,
        output_dir=args.output,
        device=args.device,
    )
    
    result = quantizer.run(
        model_type=args.model_type,
        domain_hint=args.domain,
        stability_level=args.stability,
        quantization_format=args.format,
        algorithm=args.algorithm,
        mixing_strategy=args.mixing_strategy,
        experiment_name=args.experiment_name,
    )
    
    if result.status == "success":
        print(f"\n✓ Quantized model saved to: {result.output_path}")
        return 0
    else:
        print(f"\n✗ Quantization failed: {result.error}")
        return 1


def cmd_preview(args):
    """Execute preview command."""
    from aqt import AdaptiveQuantizer
    
    quantizer = AdaptiveQuantizer(
        model_path=args.model,
        output_dir="./preview",
    )
    
    summary = quantizer.get_workflow_summary(
        model_type=args.model_type,
        domain_hint=args.domain,
        stability_level=args.stability,
        quantization_format=args.format,
    )
    
    print("\n" + "=" * 60)
    print("Workflow Preview")
    print("=" * 60)
    print(summary)
    print("=" * 60)
    
    return 0


def cmd_preprocess(args):
    """Execute preprocess command."""
    from transformers import AutoTokenizer
    from aqt.data.preprocessor import DatasetPreprocessor, PreprocessConfig
    
    print(f"Loading tokenizer from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    config = PreprocessConfig(
        buckets=args.buckets,
        output_dir=args.output,
    )
    
    preprocessor = DatasetPreprocessor(tokenizer=tokenizer, config=config)
    
    print(f"\nPreprocessing datasets: {args.datasets}")
    print(f"Output directory: {args.output}")
    print(f"Buckets: {args.buckets}")
    
    for dataset_key in args.datasets:
        try:
            preprocessor.preprocess_dataset(dataset_key)
        except Exception as e:
            print(f"Failed to preprocess {dataset_key}: {e}")
    
    print("\n✓ Preprocessing complete!")
    return 0


def cmd_classify(args):
    """Execute classify command."""
    from aqt.core.classifier import ModelClassifier
    
    classifier = ModelClassifier()
    model_info = classifier.classify(
        args.model,
        domain_hint=args.domain,
    )
    
    print("\n" + "=" * 60)
    print("Model Classification Results")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Type: {model_info.model_type.value}")
    print(f"Domain: {model_info.domain.value}")
    print(f"Confidence: {model_info.confidence:.1%}")
    print(f"Architecture: {model_info.architecture}")
    print(f"Parameters: {model_info.num_parameters:,}")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
