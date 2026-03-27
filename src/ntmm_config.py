"""
NTMM Model Configuration

Custom configuration class for NorthernTribe Medical Model (NTMM).
This configuration defines all architectural parameters for the independent
NTMM transformer architecture.

Copyright (c) 2026 NorthernTribe Research
Licensed under the Apache License, Version 2.0
"""

from typing import Optional
from transformers import PretrainedConfig


class NTMMConfig(PretrainedConfig):
    """
    Configuration class for NTMM models.
    
    This class stores the configuration of a NTMM model, including all
    hyperparameters for the architecture. It is used to instantiate a NTMM
    model according to the specified arguments, defining the model architecture.
    
    Args:
        vocab_size (`int`, *optional*, defaults to 151936):
            Vocabulary size of the NTMM model. Defines the number of different tokens.
        hidden_size (`int`, *optional*, defaults to 896):
            Dimensionality of the encoder layers and the pooler layer.
        num_hidden_layers (`int`, *optional*, defaults to 24):
            Number of hidden layers in the Transformer encoder.
        num_attention_heads (`int`, *optional*, defaults to 14):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 2):
            Number of key-value heads for Grouped Query Attention (GQA).
        intermediate_size (`int`, *optional*, defaults to 4480):
            Dimensionality of the "intermediate" (feed-forward) layer.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the feed-forward layer.
        max_position_embeddings (`int`, *optional*, defaults to 2048):
            The maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-6):
            The epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether or not the model should return the last key/values attentions.
        pad_token_id (`int`, *optional*, defaults to 0):
            The id of the padding token.
        bos_token_id (`int`, *optional*, defaults to 1):
            The id of the "beginning-of-sequence" token.
        eos_token_id (`int`, *optional*, defaults to 2):
            The id of the "end-of-sequence" token.
        tie_word_embeddings (`bool`, *optional*, defaults to `True`):
            Whether to tie the weights of the input embeddings and the output embeddings.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            The base period of the RoPE embeddings.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        hidden_dropout (`float`, *optional*, defaults to 0.1):
            The dropout ratio for the hidden states.
        model_version (`str`, *optional*, defaults to "1.0.0"):
            Version identifier for the model architecture.
        architecture_name (`str`, *optional*, defaults to "NTMM"):
            Name of the architecture.
        author (`str`, *optional*, defaults to "NorthernTribe Research"):
            Author/owner of the model.
        license (`str`, *optional*, defaults to "Apache-2.0"):
            License under which the model is released.
        created_at (`str`, *optional*):
            Timestamp when the configuration was created.
        description (`str`, *optional*):
            Human-readable description of the model.
    """
    
    model_type = "ntmm"
    
    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 896,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 14,
        num_key_value_heads: int = 2,
        intermediate_size: int = 4480,
        hidden_act: str = "silu",
        max_position_embeddings: int = 2048,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        rope_theta: float = 10000.0,
        attention_dropout: float = 0.0,
        hidden_dropout: float = 0.1,
        # Metadata
        model_version: str = "1.0.0",
        architecture_name: str = "NTMM",
        author: str = "NorthernTribe Research",
        license: str = "Apache-2.0",
        created_at: Optional[str] = None,
        description: Optional[str] = None,
        **kwargs
    ):
        # Auto-set created_at if not provided
        if created_at is None:
            from datetime import datetime, UTC
            created_at = datetime.now(UTC).isoformat()
        
        # Validate configuration parameters
        self._validate_config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            attention_dropout=attention_dropout,
            hidden_dropout=hidden_dropout,
            hidden_act=hidden_act,
            rope_theta=rope_theta,
        )
        
        # Architecture parameters
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        
        # Normalization and initialization
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        
        # Position embeddings
        self.rope_theta = rope_theta
        
        # Dropout
        self.attention_dropout = attention_dropout
        self.hidden_dropout = hidden_dropout
        
        # Optimization
        self.use_cache = use_cache
        self.tie_word_embeddings = tie_word_embeddings
        
        # Metadata
        self.model_version = model_version
        self.architecture_name = architecture_name
        self.author = author
        self.license = license
        self.created_at = created_at
        self.description = description
        
        # Call parent constructor
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs
        )
    
    def _validate_config(
        self,
        vocab_size: int,
        hidden_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        intermediate_size: int,
        max_position_embeddings: int,
        initializer_range: float,
        rms_norm_eps: float,
        attention_dropout: float,
        hidden_dropout: float,
        hidden_act: str,
        rope_theta: float,
    ):
        """Validate configuration parameters."""
        # Check positive values
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive. Got: {vocab_size}")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive. Got: {hidden_size}")
        if num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive. Got: {num_hidden_layers}")
        if num_attention_heads <= 0:
            raise ValueError(f"num_attention_heads must be positive. Got: {num_attention_heads}")
        if num_key_value_heads <= 0:
            raise ValueError(f"num_key_value_heads must be positive. Got: {num_key_value_heads}")
        if intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be positive. Got: {intermediate_size}")
        if max_position_embeddings <= 0:
            raise ValueError(f"max_position_embeddings must be positive. Got: {max_position_embeddings}")
        
        # Check divisibility
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
            )
        
        # Check GQA constraints
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({num_key_value_heads}) for Grouped Query Attention"
            )
        
        # Check ranges
        if initializer_range <= 0:
            raise ValueError(f"initializer_range must be positive. Got: {initializer_range}")
        if rms_norm_eps <= 0:
            raise ValueError(f"rms_norm_eps must be positive. Got: {rms_norm_eps}")
        if not 0 <= attention_dropout <= 1:
            raise ValueError(f"attention_dropout must be between 0.0 and 1.0. Got: {attention_dropout}")
        if not 0 <= hidden_dropout <= 1:
            raise ValueError(f"hidden_dropout must be between 0.0 and 1.0. Got: {hidden_dropout}")
        
        # Check activation function
        valid_acts = ["silu", "gelu", "relu", "swish", "gelu_new"]
        if hidden_act not in valid_acts:
            raise ValueError(f"hidden_act must be one of {valid_acts}. Got: {hidden_act}")
        
        # Check rope_theta
        if rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive. Got: {rope_theta}")
    
    def estimate_parameters(self) -> int:
        """
        Estimate the total number of parameters in the model.
        
        Returns:
            int: Estimated parameter count
        """
        # Embeddings
        embeddings = self.vocab_size * self.hidden_size
        
        # Transformer layers
        head_dim = self.hidden_size // self.num_attention_heads
        
        # Attention (Q, K, V, O projections)
        q_proj = self.hidden_size * self.num_attention_heads * head_dim
        kv_proj = self.hidden_size * self.num_key_value_heads * head_dim * 2  # K and V
        o_proj = self.num_attention_heads * head_dim * self.hidden_size
        attention_params = (q_proj + kv_proj + o_proj) * self.num_hidden_layers
        
        # Feed-forward (gate, up, down projections)
        ffn_params = (
            self.hidden_size * self.intermediate_size * 3  # gate, up, down
        ) * self.num_hidden_layers
        
        # Layer norms (2 per layer + 1 final)
        norm_params = self.hidden_size * (2 * self.num_hidden_layers + 1)
        
        # Output layer (if not tied)
        output_layer = 0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size
        
        total = embeddings + attention_params + ffn_params + norm_params + output_layer
        return total
    
    def to_dict(self):
        """
        Serializes this instance to a Python dictionary.
        
        Returns:
            `Dict[str, any]`: Dictionary of all the attributes that make up this configuration instance.
        """
        output = super().to_dict()
        # Add custom metadata fields
        output["model_version"] = self.model_version
        output["architecture_name"] = self.architecture_name
        output["author"] = self.author
        output["license"] = self.license
        if self.created_at is not None:
            output["created_at"] = self.created_at
        if self.description is not None:
            output["description"] = self.description
        return output
