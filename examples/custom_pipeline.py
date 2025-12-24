"""
Custom Pipeline Example

This example demonstrates how to use individual components
of the toolkit to build custom quantization pipelines.

Use cases:
- Fine-grained control over each step
- Custom data selection strategies
- Integration with existing workflows
"""

from aqt.core.classifier import ModelClassifier, DomainType
from aqt.core.advisor import ConfigurationAdvisor, StabilityLevel, QuantizationFormat
from aqt.core.router import WorkflowRouter
from aqt.data.acdm import ACDMSelector, ACDMConfig
from aqt.data.task_matcher import TaskAlignedMatcher, TaskMatchConfig
from aqt.data.mixer import DataMixer
from aqt.algorithms.awq import AWQQuantizer, AWQConfig
from aqt.algorithms.gptq import GPTQQuantizer, GPTQConfig

from transformers import AutoTokenizer


def step_by_step_pipeline():
    """
    Build a quantization pipeline step by step.
    
    This gives you full control over each component.
    """
    model_path = "Qwen/Qwen2.5-7B-Instruct"
    output_dir = "./custom_quantized"
    
    print("=" * 60)
    print("Step-by-Step Quantization Pipeline")
    print("=" * 60)
    
    # =========================================
    # Step 1: Classify Model
    # =========================================
    print("\n[Step 1] Classifying model...")
    
    classifier = ModelClassifier()
    model_info = classifier.classify(model_path)
    
    print(f"  Type: {model_info.model_type.value}")
    print(f"  Domain: {model_info.domain.value}")
    print(f"  Architecture: {model_info.architecture}")
    
    # =========================================
    # Step 2: Get Configuration Recommendations
    # =========================================
    print("\n[Step 2] Getting configuration recommendations...")
    
    advisor = ConfigurationAdvisor()
    
    # Get algorithm recommendation
    algorithm = advisor.select_algorithm(model_info)
    print(f"  Recommended algorithm: {algorithm}")
    
    # Get data volume recommendation
    data_config = advisor.recommend_data_volume(
        model_info, 
        algorithm,
        StabilityLevel.HIGH
    )
    print(f"  Sequence length: {data_config.sequence_length}")
    print(f"  Sample count: {data_config.num_samples}")
    
    # Get hyperparameter recommendation
    hyperparam_config = advisor.recommend_hyperparams(
        model_info,
        algorithm,
        QuantizationFormat.W4A16
    )
    print(f"  Group size: {hyperparam_config.group_size}")
    print(f"  Symmetric: {hyperparam_config.symmetric}")
    
    # =========================================
    # Step 3: Prepare Calibration Data
    # =========================================
    print("\n[Step 3] Preparing calibration data...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if model_info.is_domain_model:
        # Task-aligned selection
        matcher = TaskAlignedMatcher(
            tokenizer=tokenizer,
            config=TaskMatchConfig(
                max_samples=data_config.num_samples,
                max_seq_length=data_config.sequence_length,
            )
        )
        
        calibration_data = matcher.get_domain_data(
            domain=model_info.domain,
            num_samples=data_config.num_samples,
        )
        print(f"  Using task-aligned data: {len(calibration_data)} samples")
    
    else:
        # ACDM selection for general models
        acdm_selector = ACDMSelector(
            model_path=model_path,
            config=ACDMConfig(
                selected_samples=data_config.num_samples,
                max_seq_length=data_config.sequence_length,
            ),
            tokenizer=tokenizer,
        )
        
        # Compute centroids
        print("  Computing evaluation centroids...")
        centroids = acdm_selector.compute_centroids(
            eval_datasets=["mmlu", "gsm8k", "humaneval"]
        )
        
        # Load candidate pool
        matcher = TaskAlignedMatcher(
            tokenizer=tokenizer,
            config=TaskMatchConfig(max_samples=5000)
        )
        candidates = matcher.get_domain_data(
            domain=DomainType.GENERAL,
            num_samples=5000
        )
        
        # Select best samples
        print("  Selecting samples via ACDM...")
        calibration_data, scores = acdm_selector.select_samples(
            candidates,
            centroids=centroids,
            num_samples=data_config.num_samples
        )
        print(f"  Selected {len(calibration_data)} samples")
        print(f"  Distance range: {scores[0].distance:.4f} - {scores[-1].distance:.4f}")
    
    # =========================================
    # Step 4: Run Quantization
    # =========================================
    print("\n[Step 4] Running quantization...")
    
    if algorithm == "AWQ":
        quantizer = AWQQuantizer(
            model_path=model_path,
            config=AWQConfig(
                num_bits=4,
                group_size=hyperparam_config.group_size,
                symmetric=hyperparam_config.symmetric,
            )
        )
    else:
        quantizer = GPTQQuantizer(
            model_path=model_path,
            config=GPTQConfig(
                format="w4a16",
                group_size=hyperparam_config.group_size,
                symmetric=hyperparam_config.symmetric,
            )
        )
    
    result = quantizer.quantize(
        calibration_data=calibration_data,
        output_dir=output_dir,
        num_samples=data_config.num_samples,
        max_seq_length=data_config.sequence_length,
    )
    
    print(f"\n  Status: {result.status}")
    if result.status == "success":
        print(f"  Output: {result.output_dir}")
        print(f"  Duration: {result.duration:.1f}s")
    
    return result


def custom_acdm_pipeline():
    """
    Example of using ACDM with custom evaluation datasets.
    """
    print("=" * 60)
    print("Custom ACDM Pipeline")
    print("=" * 60)
    
    model_path = "Qwen/Qwen2.5-7B-Instruct"
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create ACDM selector with custom config
    acdm_selector = ACDMSelector(
        model_path=model_path,
        config=ACDMConfig(
            gamma=1.0,  # Balance factor
            eval_samples_per_dataset=64,  # Fewer samples for speed
            selected_samples=128,
            max_seq_length=512,
            cache_centroids=True,
            cache_dir="./custom_acdm_cache",
        ),
        tokenizer=tokenizer,
    )
    
    # Compute centroids for specific benchmarks
    print("\nComputing centroids for specific benchmarks...")
    centroids = acdm_selector.compute_centroids(
        eval_datasets=["gsm8k", "humaneval"],  # Focus on math and code
        force_recompute=False,
    )
    
    print(f"Computed centroids for {len(centroids)} datasets")
    
    return acdm_selector, centroids


def custom_mixing_pipeline():
    """
    Example of custom data mixing strategies.
    """
    print("=" * 60)
    print("Custom Data Mixing Pipeline")
    print("=" * 60)
    
    mixer = DataMixer()
    
    # List available strategies
    print("\nAvailable mixing strategies:")
    for name, info in mixer.list_strategies().items():
        print(f"  - {name}: {info['description']}")
        print(f"    Datasets: {info['datasets']}")
        print(f"    Ratios: {info['ratios']}")
        print()
    
    # Get recommendation based on target benchmarks
    from aqt.core.classifier import ModelClassifier, ModelInfo, ModelType, DomainType
    
    # Create mock model info for general model
    model_info = ModelInfo(
        model_path="test",
        model_type=ModelType.GENERAL,
        domain=DomainType.GENERAL,
        model_name="test",
        architecture="llama",
        num_parameters=7000000000,
        confidence=0.9,
    )
    
    recommended = mixer.get_recommended_strategy(
        model_info=model_info,
        target_benchmarks=["gsm8k", "math"],  # Math-heavy benchmarks
    )
    
    print(f"Recommended strategy for math benchmarks: {recommended}")
    
    return mixer


if __name__ == "__main__":
    # Run step-by-step pipeline
    # Uncomment to run:
    # step_by_step_pipeline()
    
    # Or explore individual components:
    # custom_acdm_pipeline()
    custom_mixing_pipeline()
    
    print("\nTo run full quantization, uncomment step_by_step_pipeline()")
