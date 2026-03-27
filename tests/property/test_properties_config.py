"""
Property-Based Tests for NTMMConfig

These tests use Hypothesis to verify universal properties across all valid inputs.

Copyright (c) 2026 NorthernTribe Research
Licensed under the Apache License, Version 2.0
"""

import pytest
import tempfile
from pathlib import Path
from hypothesis import given, strategies as st, settings, assume
from src.ntmm_config import NTMMConfig


# Custom strategies for generating valid configurations
@st.composite
def valid_hidden_size(draw):
    """Generate valid hidden_size that's divisible by common head counts."""
    # Generate multiples of 64 for better divisibility
    multiplier = draw(st.integers(min_value=2, max_value=32))
    return multiplier * 64


@st.composite
def valid_num_attention_heads(draw, hidden_size):
    """Generate valid num_attention_heads that divides hidden_size."""
    # Find all divisors of hidden_size
    divisors = [i for i in range(1, hidden_size + 1) if hidden_size % i == 0]
    # Filter to reasonable head counts (between 4 and 32)
    valid_heads = [d for d in divisors if 4 <= d <= 32]
    if not valid_heads:
        valid_heads = [d for d in divisors if d >= 2]
    return draw(st.sampled_from(valid_heads))


@st.composite
def valid_num_key_value_heads(draw, num_attention_heads):
    """Generate valid num_key_value_heads that divides num_attention_heads."""
    # Find all divisors of num_attention_heads
    divisors = [i for i in range(1, num_attention_heads + 1) if num_attention_heads % i == 0]
    return draw(st.sampled_from(divisors))


@st.composite
def valid_config_params(draw):
    """Generate a complete set of valid configuration parameters."""
    hidden_size = draw(valid_hidden_size())
    num_attention_heads = draw(valid_num_attention_heads(hidden_size))
    num_key_value_heads = draw(valid_num_key_value_heads(num_attention_heads))
    
    return {
        "vocab_size": draw(st.integers(min_value=1000, max_value=200000)),
        "hidden_size": hidden_size,
        "num_hidden_layers": draw(st.integers(min_value=2, max_value=48)),
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "intermediate_size": draw(st.integers(min_value=128, max_value=16384)),
        "hidden_act": draw(st.sampled_from(["silu", "gelu", "relu", "swish", "gelu_new"])),
        "max_position_embeddings": draw(st.integers(min_value=128, max_value=8192)),
        "initializer_range": draw(st.floats(min_value=0.001, max_value=0.1)),
        "rms_norm_eps": draw(st.floats(min_value=1e-8, max_value=1e-4)),
        "attention_dropout": draw(st.floats(min_value=0.0, max_value=0.5)),
        "hidden_dropout": draw(st.floats(min_value=0.0, max_value=0.5)),
        "rope_theta": draw(st.floats(min_value=1000.0, max_value=100000.0)),
    }


# Feature: ntmm-independent-architecture, Property 1: Configuration Round-Trip Consistency
@given(config_params=valid_config_params())
@settings(max_examples=100, deadline=None)
@pytest.mark.property_test
def test_config_round_trip_consistency(config_params):
    """
    Property 1: Configuration Round-Trip Consistency
    
    For any valid NTMMConfig instance, serializing to JSON and then 
    deserializing should produce a configuration with equivalent parameters.
    
    Validates: Requirements 3.1, 3.2
    """
    # Create config with generated parameters
    config = NTMMConfig(**config_params)
    
    # Round trip through dictionary
    config_dict = config.to_dict()
    loaded_config = NTMMConfig.from_dict(config_dict)
    
    # Assert all architectural parameters are preserved
    assert loaded_config.vocab_size == config.vocab_size
    assert loaded_config.hidden_size == config.hidden_size
    assert loaded_config.num_hidden_layers == config.num_hidden_layers
    assert loaded_config.num_attention_heads == config.num_attention_heads
    assert loaded_config.num_key_value_heads == config.num_key_value_heads
    assert loaded_config.intermediate_size == config.intermediate_size
    assert loaded_config.hidden_act == config.hidden_act
    assert loaded_config.max_position_embeddings == config.max_position_embeddings
    assert loaded_config.initializer_range == config.initializer_range
    assert loaded_config.rms_norm_eps == config.rms_norm_eps
    assert loaded_config.attention_dropout == config.attention_dropout
    assert loaded_config.hidden_dropout == config.hidden_dropout
    assert loaded_config.rope_theta == config.rope_theta
    
    # Assert metadata is preserved
    assert loaded_config.model_type == config.model_type
    assert loaded_config.architecture_name == config.architecture_name
    assert loaded_config.author == config.author
    assert loaded_config.license == config.license


# Feature: ntmm-independent-architecture, Property 1: Configuration Round-Trip Consistency (File System)
@given(config_params=valid_config_params())
@settings(max_examples=50, deadline=None)
@pytest.mark.property_test
def test_config_round_trip_file_system(config_params):
    """
    Property 1 (Extended): Configuration Round-Trip Consistency via File System
    
    For any valid NTMMConfig instance, saving with save_pretrained() and 
    loading with from_pretrained() should produce equivalent configuration.
    
    Validates: Requirements 3.1, 3.2
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create and save config
        config = NTMMConfig(**config_params)
        config.save_pretrained(tmpdir)
        
        # Load config
        loaded_config = NTMMConfig.from_pretrained(tmpdir)
        
        # Assert all architectural parameters are preserved
        assert loaded_config.vocab_size == config.vocab_size
        assert loaded_config.hidden_size == config.hidden_size
        assert loaded_config.num_hidden_layers == config.num_hidden_layers
        assert loaded_config.num_attention_heads == config.num_attention_heads
        assert loaded_config.num_key_value_heads == config.num_key_value_heads
        assert loaded_config.intermediate_size == config.intermediate_size
        assert loaded_config.hidden_act == config.hidden_act
        assert loaded_config.max_position_embeddings == config.max_position_embeddings


# Feature: ntmm-independent-architecture, Property 3: Parameter Count Constraint
@given(config_params=valid_config_params())
@settings(max_examples=100, deadline=None)
@pytest.mark.property_test
def test_parameter_count_constraint(config_params):
    """
    Property 3: Parameter Count Constraint
    
    For any valid NTMMConfig, the estimate_parameters() method should 
    return a positive, reasonable, and deterministic parameter count.
    
    Validates: Requirements 1.2, 6.3
    """
    # Create config
    config = NTMMConfig(**config_params)
    
    # Estimate parameter count
    param_count = config.estimate_parameters()
    
    # Verify the estimation is reasonable and non-negative
    assert param_count > 0, "Parameter count must be positive"
    assert param_count < 10_000_000_000, "Parameter count seems unreasonably large"
    
    # Verify the estimation formula is consistent (deterministic)
    param_count_2 = config.estimate_parameters()
    assert param_count == param_count_2, "Parameter estimation must be deterministic"
    
    # Verify parameter count is proportional to model size
    # Larger models should have more parameters
    assert param_count > config.vocab_size, "Parameter count should exceed vocab size"


# Feature: ntmm-independent-architecture, Property 3: Parameter Count Constraint (Default Config)
@pytest.mark.property_test
def test_default_config_parameter_constraint():
    """
    Property 3 (Specific): Default Configuration Parameter Count
    
    The default NTMMConfig should produce a model with ≤ 500M parameters.
    
    Validates: Requirements 1.2, 6.3
    """
    config = NTMMConfig()
    param_count = config.estimate_parameters()
    
    # Default config must be within 500M parameter budget
    assert param_count <= 500_000_000, (
        f"Default config exceeds 500M parameter limit. "
        f"Got {param_count:,} parameters ({param_count / 1_000_000:.1f}M)"
    )


# Feature: ntmm-independent-architecture, Property 5: Configuration Validation
@given(
    vocab_size=st.integers(min_value=-10000, max_value=0),
)
@settings(max_examples=50, deadline=None)
@pytest.mark.property_test
def test_invalid_vocab_size_validation(vocab_size):
    """
    Property 5: Configuration Validation (vocab_size)
    
    For any invalid configuration parameters (negative or zero vocab_size),
    attempting to create a model should raise a descriptive ValueError.
    
    Validates: Requirements 3.7, 3.8
    """
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        NTMMConfig(vocab_size=vocab_size)


# Feature: ntmm-independent-architecture, Property 5: Configuration Validation
@given(
    hidden_size=st.integers(min_value=-2048, max_value=0),
)
@settings(max_examples=50, deadline=None)
@pytest.mark.property_test
def test_invalid_hidden_size_validation(hidden_size):
    """
    Property 5: Configuration Validation (hidden_size)
    
    For any invalid hidden_size (negative or zero), attempting to create 
    a config should raise a descriptive ValueError.
    
    Validates: Requirements 3.7, 3.8
    """
    with pytest.raises(ValueError, match="hidden_size must be positive"):
        NTMMConfig(hidden_size=hidden_size)


# Feature: ntmm-independent-architecture, Property 5: Configuration Validation
@given(
    num_hidden_layers=st.integers(min_value=-100, max_value=0),
)
@settings(max_examples=50, deadline=None)
@pytest.mark.property_test
def test_invalid_num_layers_validation(num_hidden_layers):
    """
    Property 5: Configuration Validation (num_hidden_layers)
    
    For any invalid num_hidden_layers (negative or zero), attempting to 
    create a config should raise a descriptive ValueError.
    
    Validates: Requirements 3.7, 3.8
    """
    with pytest.raises(ValueError, match="num_hidden_layers must be positive"):
        NTMMConfig(num_hidden_layers=num_hidden_layers)


# Feature: ntmm-independent-architecture, Property 5: Configuration Validation
@given(
    dropout=st.floats(min_value=1.01, max_value=10.0) | st.floats(min_value=-10.0, max_value=-0.01),
)
@settings(max_examples=50, deadline=None)
@pytest.mark.property_test
def test_invalid_dropout_validation(dropout):
    """
    Property 5: Configuration Validation (dropout)
    
    For any invalid dropout value (outside [0, 1]), attempting to create 
    a config should raise a descriptive ValueError.
    
    Validates: Requirements 3.7, 3.8
    """
    # Test attention_dropout
    with pytest.raises(ValueError, match="attention_dropout must be between 0.0 and 1.0"):
        NTMMConfig(attention_dropout=dropout)


# Feature: ntmm-independent-architecture, Property 5: Configuration Validation
@given(
    hidden_act=st.text(min_size=1, max_size=20).filter(
        lambda x: x not in ["silu", "gelu", "relu", "swish", "gelu_new"]
    ),
)
@settings(max_examples=50, deadline=None)
@pytest.mark.property_test
def test_invalid_activation_validation(hidden_act):
    """
    Property 5: Configuration Validation (activation function)
    
    For any invalid activation function name, attempting to create a config 
    should raise a descriptive ValueError.
    
    Validates: Requirements 3.7, 3.8
    """
    with pytest.raises(ValueError, match="hidden_act must be one of"):
        NTMMConfig(hidden_act=hidden_act)


# Feature: ntmm-independent-architecture, Property 5: Configuration Validation
@given(
    hidden_size=st.integers(min_value=64, max_value=2048).filter(lambda x: x % 64 == 0),
    num_attention_heads=st.integers(min_value=3, max_value=32),
)
@settings(max_examples=100, deadline=None)
@pytest.mark.property_test
def test_divisibility_validation(hidden_size, num_attention_heads):
    """
    Property 5: Configuration Validation (divisibility)
    
    For any configuration where hidden_size is not divisible by 
    num_attention_heads, attempting to create a config should raise ValueError.
    
    Validates: Requirements 3.7, 3.8
    """
    # Only test cases where divisibility fails
    assume(hidden_size % num_attention_heads != 0)
    
    with pytest.raises(ValueError, match="hidden_size.*must be divisible by.*num_attention_heads"):
        NTMMConfig(hidden_size=hidden_size, num_attention_heads=num_attention_heads)


# Feature: ntmm-independent-architecture, Property 5: Configuration Validation
@given(
    num_attention_heads=st.integers(min_value=4, max_value=32),
    num_key_value_heads=st.integers(min_value=2, max_value=16),
)
@settings(max_examples=100, deadline=None)
@pytest.mark.property_test
def test_gqa_divisibility_validation(num_attention_heads, num_key_value_heads):
    """
    Property 5: Configuration Validation (GQA divisibility)
    
    For any configuration where num_attention_heads is not divisible by 
    num_key_value_heads, attempting to create a config should raise ValueError.
    
    Validates: Requirements 3.7, 3.8
    """
    # Only test cases where divisibility fails
    assume(num_attention_heads % num_key_value_heads != 0)
    
    # Choose a hidden_size that's divisible by num_attention_heads
    # to isolate the GQA divisibility check
    hidden_size = num_attention_heads * 64  # Ensures divisibility
    
    with pytest.raises(ValueError, match="num_attention_heads.*must be divisible by.*num_key_value_heads"):
        NTMMConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads
        )
