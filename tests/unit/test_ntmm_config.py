"""
Unit tests for NTMMConfig

Copyright (c) 2024 NorthernTribe Research
Licensed under the Apache License, Version 2.0
"""

import pytest
import json
import tempfile
from pathlib import Path
from src.ntmm_config import NTMMConfig


class TestNTMMConfigBasic:
    """Basic unit tests for NTMMConfig"""
    
    def test_default_initialization(self):
        """Test that config can be initialized with default values"""
        config = NTMMConfig()
        
        assert config.vocab_size == 151936
        assert config.hidden_size == 896
        assert config.num_hidden_layers == 24
        assert config.num_attention_heads == 14
        assert config.num_key_value_heads == 2
        assert config.intermediate_size == 4480
        assert config.hidden_act == "silu"
        assert config.max_position_embeddings == 2048
        assert config.model_type == "ntmm"
        assert config.author == "NorthernTribe Research"
        assert config.license == "Apache-2.0"
    
    def test_custom_initialization(self):
        """Test that config can be initialized with custom values"""
        config = NTMMConfig(
            vocab_size=50000,
            hidden_size=512,
            num_hidden_layers=12,
            num_attention_heads=8,
            description="Test model"
        )
        
        assert config.vocab_size == 50000
        assert config.hidden_size == 512
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 8
        assert config.description == "Test model"
    
    def test_to_dict(self):
        """Test serialization to dictionary"""
        config = NTMMConfig(
            hidden_size=768,
            num_attention_heads=12,
            description="Test model"
        )
        
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict["hidden_size"] == 768
        assert config_dict["model_type"] == "ntmm"
        assert config_dict["author"] == "NorthernTribe Research"
        assert config_dict["description"] == "Test model"
        assert "created_at" in config_dict
    
    def test_from_dict(self):
        """Test deserialization from dictionary"""
        config_dict = {
            "vocab_size": 50000,
            "hidden_size": 512,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "description": "Test model"
        }
        
        config = NTMMConfig.from_dict(config_dict)
        
        assert config.vocab_size == 50000
        assert config.hidden_size == 512
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 8
        assert config.description == "Test model"
    
    def test_save_and_load_pretrained(self):
        """Test save_pretrained and from_pretrained methods"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create and save config
            config = NTMMConfig(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                description="Test model"
            )
            config.save_pretrained(tmpdir)
            
            # Verify config.json was created
            config_path = Path(tmpdir) / "config.json"
            assert config_path.exists()
            
            # Load config
            loaded_config = NTMMConfig.from_pretrained(tmpdir)
            
            # Verify loaded config matches original
            assert loaded_config.hidden_size == 768
            assert loaded_config.num_hidden_layers == 12
            assert loaded_config.description == "Test model"
            assert loaded_config.model_type == "ntmm"


class TestNTMMConfigValidation:
    """Tests for configuration validation logic"""
    
    def test_negative_vocab_size(self):
        """Test that negative vocab_size raises error"""
        with pytest.raises(ValueError, match="vocab_size must be positive"):
            NTMMConfig(vocab_size=-1000)
    
    def test_negative_hidden_size(self):
        """Test that negative hidden_size raises error"""
        with pytest.raises(ValueError, match="hidden_size must be positive"):
            NTMMConfig(hidden_size=-512)
    
    def test_negative_num_layers(self):
        """Test that negative num_hidden_layers raises error"""
        with pytest.raises(ValueError, match="num_hidden_layers must be positive"):
            NTMMConfig(num_hidden_layers=-12)
    
    def test_zero_attention_heads(self):
        """Test that zero num_attention_heads raises error"""
        with pytest.raises(ValueError, match="num_attention_heads must be positive"):
            NTMMConfig(num_attention_heads=0)
    
    def test_hidden_size_not_divisible_by_heads(self):
        """Test that hidden_size must be divisible by num_attention_heads"""
        with pytest.raises(ValueError, match="hidden_size.*must be divisible by.*num_attention_heads"):
            NTMMConfig(hidden_size=896, num_attention_heads=15)
    
    def test_attention_heads_not_divisible_by_kv_heads(self):
        """Test that num_attention_heads must be divisible by num_key_value_heads"""
        with pytest.raises(ValueError, match="num_attention_heads.*must be divisible by.*num_key_value_heads"):
            NTMMConfig(num_attention_heads=14, num_key_value_heads=3)
    
    def test_invalid_dropout_probability(self):
        """Test that dropout must be between 0 and 1"""
        with pytest.raises(ValueError, match="attention_dropout must be between 0.0 and 1.0"):
            NTMMConfig(attention_dropout=1.5)
        
        with pytest.raises(ValueError, match="hidden_dropout must be between 0.0 and 1.0"):
            NTMMConfig(hidden_dropout=-0.1)
    
    def test_invalid_activation_function(self):
        """Test that invalid activation function raises error"""
        with pytest.raises(ValueError, match="hidden_act must be one of"):
            NTMMConfig(hidden_act="invalid_activation")
    
    def test_negative_initializer_range(self):
        """Test that negative initializer_range raises error"""
        with pytest.raises(ValueError, match="initializer_range must be positive"):
            NTMMConfig(initializer_range=-0.02)
    
    def test_negative_rope_theta(self):
        """Test that negative rope_theta raises error"""
        with pytest.raises(ValueError, match="rope_theta must be positive"):
            NTMMConfig(rope_theta=-10000.0)


class TestNTMMConfigMetadata:
    """Tests for metadata fields"""
    
    def test_metadata_fields_present(self):
        """Test that all metadata fields are present"""
        config = NTMMConfig()
        
        assert hasattr(config, "model_version")
        assert hasattr(config, "architecture_name")
        assert hasattr(config, "author")
        assert hasattr(config, "license")
        assert hasattr(config, "created_at")
        assert config.created_at is not None
    
    def test_custom_metadata(self):
        """Test that custom metadata can be set"""
        config = NTMMConfig(
            model_version="2.0.0",
            architecture_name="NTMM-Custom",
            author="Custom Author",
            license="MIT",
            description="Custom description"
        )
        
        assert config.model_version == "2.0.0"
        assert config.architecture_name == "NTMM-Custom"
        assert config.author == "Custom Author"
        assert config.license == "MIT"
        assert config.description == "Custom description"
    
    def test_metadata_in_dict(self):
        """Test that metadata is included in to_dict()"""
        config = NTMMConfig(description="Test")
        config_dict = config.to_dict()
        
        assert "model_version" in config_dict
        assert "architecture_name" in config_dict
        assert "author" in config_dict
        assert "license" in config_dict
        assert "created_at" in config_dict
        assert "description" in config_dict


class TestNTMMConfigEdgeCases:
    """Tests for edge cases"""
    
    def test_minimal_valid_config(self):
        """Test minimal valid configuration"""
        config = NTMMConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=128
        )
        
        assert config.vocab_size == 1000
        assert config.hidden_size == 64
    
    def test_large_valid_config(self):
        """Test large valid configuration"""
        config = NTMMConfig(
            vocab_size=200000,
            hidden_size=2048,
            num_hidden_layers=48,
            num_attention_heads=32,
            num_key_value_heads=8,
            intermediate_size=8192
        )
        
        assert config.vocab_size == 200000
        assert config.hidden_size == 2048
    
    def test_config_with_all_parameters(self):
        """Test config with all parameters explicitly set"""
        config = NTMMConfig(
            vocab_size=50000,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            num_key_value_heads=4,
            intermediate_size=3072,
            hidden_act="gelu",
            max_position_embeddings=1024,
            initializer_range=0.01,
            rms_norm_eps=1e-5,
            use_cache=False,
            pad_token_id=3,
            bos_token_id=4,
            eos_token_id=5,
            tie_word_embeddings=False,
            rope_theta=20000.0,
            attention_dropout=0.1,
            hidden_dropout=0.2,
            model_version="2.0.0",
            architecture_name="NTMM-Test",
            author="Test Author",
            license="MIT",
            description="Test description"
        )
        
        assert config.vocab_size == 50000
        assert config.hidden_act == "gelu"
        assert config.use_cache is False
        assert config.tie_word_embeddings is False
        assert config.model_version == "2.0.0"
