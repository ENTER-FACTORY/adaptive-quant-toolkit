"""
Tests for Adaptive Quantization Toolkit
"""

import pytest
from unittest.mock import Mock, patch, MagicMock


class TestModelClassifier:
    """Tests for ModelClassifier."""
    
    def test_classify_code_model(self):
        """Test classification of code-specialized model."""
        from aqt.core.classifier import ModelClassifier, ModelType, DomainType
        
        classifier = ModelClassifier()
        
        # Mock the config loading
        with patch.object(classifier, '_load_config') as mock_config:
            mock_config.return_value = Mock(
                model_type="llama",
                vocab_size=32000,
            )
            
            result = classifier.classify(
                "deepseek-ai/deepseek-coder-6.7b",
                domain_hint=None
            )
        
        assert result.model_type == ModelType.DOMAIN
        assert result.domain == DomainType.CODE
    
    def test_classify_with_domain_hint(self):
        """Test classification with explicit domain hint."""
        from aqt.core.classifier import ModelClassifier, ModelType, DomainType
        
        classifier = ModelClassifier()
        
        with patch.object(classifier, '_load_config') as mock_config:
            mock_config.return_value = Mock(
                model_type="llama",
                vocab_size=32000,
            )
            
            result = classifier.classify(
                "some-model",
                domain_hint="math"
            )
        
        assert result.model_type == ModelType.DOMAIN
        assert result.domain == DomainType.MATH
        assert result.confidence >= 0.9
    
    def test_classify_general_model(self):
        """Test classification of general-purpose model."""
        from aqt.core.classifier import ModelClassifier, ModelType, DomainType
        
        classifier = ModelClassifier()
        
        with patch.object(classifier, '_load_config') as mock_config:
            mock_config.return_value = Mock(
                model_type="llama",
                vocab_size=32000,
            )
            
            result = classifier.classify("meta-llama/Llama-2-7b-chat-hf")
        
        assert result.model_type == ModelType.GENERAL


class TestConfigurationAdvisor:
    """Tests for ConfigurationAdvisor."""
    
    def test_algorithm_selection_domain(self):
        """Test algorithm selection for domain model."""
        from aqt.core.advisor import ConfigurationAdvisor
        from aqt.core.classifier import ModelInfo, ModelType, DomainType
        
        advisor = ConfigurationAdvisor()
        
        model_info = ModelInfo(
            model_path="test",
            model_type=ModelType.DOMAIN,
            domain=DomainType.CODE,
            model_name="test",
            architecture="llama",
            num_parameters=7000000000,
            confidence=0.9,
        )
        
        algorithm = advisor.select_algorithm(model_info)
        assert algorithm == "GPTQ"
    
    def test_algorithm_selection_general(self):
        """Test algorithm selection for general model."""
        from aqt.core.advisor import ConfigurationAdvisor
        from aqt.core.classifier import ModelInfo, ModelType, DomainType
        
        advisor = ConfigurationAdvisor()
        
        model_info = ModelInfo(
            model_path="test",
            model_type=ModelType.GENERAL,
            domain=DomainType.GENERAL,
            model_name="test",
            architecture="llama",
            num_parameters=7000000000,
            confidence=0.9,
        )
        
        algorithm = advisor.select_algorithm(model_info)
        assert algorithm == "AWQ"
    
    def test_data_volume_recommendation(self):
        """Test data volume recommendations."""
        from aqt.core.advisor import ConfigurationAdvisor, StabilityLevel
        from aqt.core.classifier import ModelInfo, ModelType, DomainType
        
        advisor = ConfigurationAdvisor()
        
        model_info = ModelInfo(
            model_path="test",
            model_type=ModelType.GENERAL,
            domain=DomainType.GENERAL,
            model_name="test",
            architecture="llama",
            num_parameters=7000000000,
            confidence=0.9,
        )
        
        config = advisor.recommend_data_volume(
            model_info,
            "AWQ",
            StabilityLevel.HIGH
        )
        
        assert config.sequence_length >= 1024
        assert config.num_samples >= 32


class TestWorkflowRouter:
    """Tests for WorkflowRouter."""
    
    def test_route_domain_model(self):
        """Test routing for domain model."""
        from aqt.core.router import WorkflowRouter, WorkflowType
        from aqt.core.advisor import StabilityLevel, QuantizationFormat
        from aqt.core.classifier import ModelInfo, ModelType, DomainType
        
        router = WorkflowRouter()
        
        model_info = ModelInfo(
            model_path="test",
            model_type=ModelType.DOMAIN,
            domain=DomainType.CODE,
            model_name="test",
            architecture="llama",
            num_parameters=7000000000,
            confidence=0.9,
        )
        
        config = router.route(
            model_info,
            StabilityLevel.HIGH,
            QuantizationFormat.W4A16
        )
        
        assert config.workflow_type == WorkflowType.DOMAIN_GPTQ
        assert config.algorithm == "GPTQ"
        assert config.use_acdm is False
        assert config.use_mixing is False
        assert config.task_aligned is True
    
    def test_route_general_model(self):
        """Test routing for general model."""
        from aqt.core.router import WorkflowRouter, WorkflowType
        from aqt.core.advisor import StabilityLevel, QuantizationFormat
        from aqt.core.classifier import ModelInfo, ModelType, DomainType
        
        router = WorkflowRouter()
        
        model_info = ModelInfo(
            model_path="test",
            model_type=ModelType.GENERAL,
            domain=DomainType.GENERAL,
            model_name="test",
            architecture="llama",
            num_parameters=7000000000,
            confidence=0.9,
        )
        
        config = router.route(
            model_info,
            StabilityLevel.HIGH,
            QuantizationFormat.W4A16
        )
        
        assert config.workflow_type == WorkflowType.GENERAL_AWQ
        assert config.algorithm == "AWQ"
        assert config.use_acdm is True
        assert config.use_mixing is True


class TestDataMixer:
    """Tests for DataMixer."""
    
    def test_validate_ratios(self):
        """Test ratio validation."""
        from aqt.data.mixer import DataMixer
        
        mixer = DataMixer()
        
        # Valid ratios should not raise
        mixer._validate_ratios({"A": 0.3, "B": 0.7})
        mixer._validate_ratios({"A": 0.5, "B": 0.5})
    
    def test_domain_model_mixing_check(self):
        """Test that mixing is disabled for domain models."""
        from aqt.data.mixer import DataMixer
        from aqt.core.classifier import ModelInfo, ModelType, DomainType
        
        mixer = DataMixer()
        
        model_info = ModelInfo(
            model_path="test",
            model_type=ModelType.DOMAIN,
            domain=DomainType.CODE,
            model_name="test",
            architecture="llama",
            num_parameters=7000000000,
            confidence=0.9,
        )
        
        # Should return False (mixing not allowed)
        result = mixer.check_domain_model_mixing(
            model_info,
            ["S-code", "G"]
        )
        
        assert result is False
    
    def test_list_strategies(self):
        """Test listing mixing strategies."""
        from aqt.data.mixer import DataMixer
        
        mixer = DataMixer()
        strategies = mixer.list_strategies()
        
        assert "balanced" in strategies
        assert "code_focused" in strategies
        assert "diverse" in strategies


class TestActivationObserver:
    """Tests for ActivationObserver."""
    
    def test_observer_initialization(self):
        """Test observer initialization."""
        from aqt.utils.activation import ActivationObserver
        
        observer = ActivationObserver(name="test")
        assert observer.name == "test"
        assert len(observer.layer_stats) == 0
        assert len(observer.hooks) == 0
    
    def test_get_centroids_empty(self):
        """Test getting centroids from empty observer."""
        from aqt.utils.activation import ActivationObserver
        
        observer = ActivationObserver()
        centroids = observer.get_centroids()
        
        assert len(centroids) == 0


class TestGPUUtils:
    """Tests for GPU utilities."""
    
    def test_cleanup_gpu_no_cuda(self):
        """Test GPU cleanup without CUDA."""
        from aqt.utils.gpu import cleanup_gpu
        
        # Should not raise even without CUDA
        cleanup_gpu()
    
    def test_estimate_model_memory(self):
        """Test model memory estimation."""
        from aqt.utils.gpu import estimate_model_memory
        
        # 7B parameters in float16
        memory = estimate_model_memory(7_000_000_000, "float16")
        
        # Should be around 14GB + overhead
        assert memory > 10
        assert memory < 30
    
    def test_estimate_model_memory_int4(self):
        """Test model memory estimation for int4."""
        from aqt.utils.gpu import estimate_model_memory
        
        # 7B parameters in int4
        memory = estimate_model_memory(7_000_000_000, "int4")
        
        # Should be much smaller
        assert memory < 10


class TestIOUtils:
    """Tests for I/O utilities."""
    
    def test_save_and_load_json(self, tmp_path):
        """Test JSON save and load."""
        from aqt.utils.io import save_json, load_json
        
        data = {"key": "value", "number": 42}
        filepath = tmp_path / "test.json"
        
        save_json(data, filepath)
        loaded = load_json(filepath)
        
        assert loaded == data
    
    def test_get_model_save_name(self):
        """Test model save name generation."""
        from aqt.utils.io import get_model_save_name
        
        name = get_model_save_name(
            model_name="Qwen/Qwen2.5-7B",
            algorithm="AWQ",
            format="w4a16",
            symmetric=True,
            group_size=128,
        )
        
        assert "Qwen" in name
        assert "AWQ" in name
        assert "w4a16" in name
        assert "sym" in name
        assert "gs128" in name


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
