"""
Unit tests for NTMM Attention Mechanism

Copyright (c) 2026 NorthernTribe Research
Licensed under the Apache License, Version 2.0
"""

import pytest
import torch
from src.ntmm_config import NTMMConfig
from src.ntmm_model import NTMMRotaryEmbedding, NTMMAttention, apply_rotary_pos_emb, rotate_half


class TestNTMMRotaryEmbedding:
    """Tests for NTMMRotaryEmbedding"""
    
    def test_rotary_embedding_initialization(self):
        """Test that rotary embedding initializes correctly"""
        config = NTMMConfig()
        head_dim = config.hidden_size // config.num_attention_heads
        rope = NTMMRotaryEmbedding(
            head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta
        )
        
        assert rope.dim == head_dim
        assert rope.max_position_embeddings == config.max_position_embeddings
        assert rope.base == config.rope_theta
        assert rope.inv_freq is not None
    
    def test_rotary_embedding_forward(self):
        """Test rotary embedding forward pass"""
        config = NTMMConfig()
        head_dim = config.hidden_size // config.num_attention_heads
        rope = NTMMRotaryEmbedding(head_dim)
        
        # Create dummy input
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, head_dim)
        
        # Forward pass
        cos, sin = rope(x, seq_len)
        
        # Check output shapes
        assert cos.shape == (seq_len, head_dim)
        assert sin.shape == (seq_len, head_dim)
    
    def test_rotary_embedding_caching(self):
        """Test that rotary embedding caches values correctly"""
        config = NTMMConfig()
        head_dim = config.hidden_size // config.num_attention_heads
        rope = NTMMRotaryEmbedding(head_dim)
        
        x = torch.randn(2, 10, head_dim)
        
        # First call
        cos1, sin1 = rope(x, 10)
        
        # Second call with same seq_len should use cache
        cos2, sin2 = rope(x, 10)
        
        assert torch.allclose(cos1, cos2)
        assert torch.allclose(sin1, sin2)
    
    def test_rotary_embedding_variable_seq_len(self):
        """Test rotary embedding with variable sequence lengths"""
        config = NTMMConfig()
        head_dim = config.hidden_size // config.num_attention_heads
        rope = NTMMRotaryEmbedding(head_dim)
        
        # Test with different sequence lengths
        for seq_len in [5, 10, 20, 50]:
            x = torch.randn(2, seq_len, head_dim)
            cos, sin = rope(x, seq_len)
            assert cos.shape == (seq_len, head_dim)
            assert sin.shape == (seq_len, head_dim)


class TestRotaryHelperFunctions:
    """Tests for rotary embedding helper functions"""
    
    def test_rotate_half(self):
        """Test rotate_half function"""
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        rotated = rotate_half(x)
        
        # Should rotate: [1, 2, 3, 4] -> [-3, -4, 1, 2]
        expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
        assert torch.allclose(rotated, expected)
    
    def test_apply_rotary_pos_emb(self):
        """Test apply_rotary_pos_emb function"""
        # Create dummy tensors
        q = torch.randn(2, 4, 10, 64)  # [batch, heads, seq_len, head_dim]
        k = torch.randn(2, 4, 10, 64)
        cos = torch.randn(10, 64)  # [seq_len, head_dim]
        sin = torch.randn(10, 64)
        
        # Apply rotary embeddings
        q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Check output shapes
        assert q_embed.shape == q.shape
        assert k_embed.shape == k.shape


class TestNTMMAttention:
    """Tests for NTMMAttention"""
    
    def test_attention_initialization(self):
        """Test that attention module initializes correctly"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        assert attn.hidden_size == config.hidden_size
        assert attn.num_heads == config.num_attention_heads
        assert attn.num_key_value_heads == config.num_key_value_heads
        assert attn.head_dim == config.hidden_size // config.num_attention_heads
        assert attn.q_proj is not None
        assert attn.k_proj is not None
        assert attn.v_proj is not None
        assert attn.o_proj is not None
    
    def test_attention_output_shape(self):
        """Test attention output shapes"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        # Forward pass
        output, attn_weights, past_kv = attn(hidden_states, output_attentions=False, use_cache=False)
        
        # Check output shape
        assert output.shape == (batch_size, seq_len, config.hidden_size)
        assert attn_weights is None  # Not requested
        assert past_kv is None  # Not requested
    
    def test_attention_with_mask(self):
        """Test attention with attention mask"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        # Create attention mask (causal mask)
        attention_mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)
        attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]
        
        # Forward pass with mask
        output, _, _ = attn(hidden_states, attention_mask=attention_mask)
        
        assert output.shape == (batch_size, seq_len, config.hidden_size)
    
    def test_attention_kv_caching(self):
        """Test KV caching functionality"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        # First forward pass with caching
        output1, _, past_kv = attn(hidden_states, use_cache=True)
        
        assert past_kv is not None
        assert len(past_kv) == 2  # (key_cache, value_cache)
        
        # Second forward pass with cached KV
        new_hidden_states = torch.randn(batch_size, 1, config.hidden_size)
        output2, _, new_past_kv = attn(new_hidden_states, past_key_value=past_kv, use_cache=True)
        
        assert output2.shape == (batch_size, 1, config.hidden_size)
        assert new_past_kv is not None
    
    def test_attention_output_attentions(self):
        """Test that attention weights are returned when requested"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        # Forward pass with attention output
        output, attn_weights, _ = attn(hidden_states, output_attentions=True)
        
        assert attn_weights is not None
        assert attn_weights.shape == (batch_size, config.num_attention_heads, seq_len, seq_len)
    
    def test_grouped_query_attention(self):
        """Test that GQA works correctly"""
        # Create config with GQA (fewer KV heads than Q heads)
        config = NTMMConfig(
            num_attention_heads=8,
            num_key_value_heads=2
        )
        attn = NTMMAttention(config)
        
        assert attn.num_key_value_groups == 4  # 8 / 2
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        # Forward pass
        output, _, _ = attn(hidden_states)
        
        assert output.shape == (batch_size, seq_len, config.hidden_size)
    
    def test_attention_dropout(self):
        """Test that attention dropout is applied during training"""
        config = NTMMConfig(attention_dropout=0.1)
        attn = NTMMAttention(config)
        attn.train()  # Set to training mode
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        # Forward pass
        output, _, _ = attn(hidden_states)
        
        assert output.shape == (batch_size, seq_len, config.hidden_size)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()


class TestAttentionEdgeCases:
    """Tests for edge cases in attention mechanism"""
    
    def test_attention_single_token(self):
        """Test attention with single token input"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        batch_size, seq_len = 1, 1
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        output, _, _ = attn(hidden_states)
        
        assert output.shape == (batch_size, seq_len, config.hidden_size)
    
    def test_attention_long_sequence(self):
        """Test attention with longer sequence"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        batch_size, seq_len = 1, 512
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        output, _, _ = attn(hidden_states)
        
        assert output.shape == (batch_size, seq_len, config.hidden_size)
    
    def test_attention_different_batch_sizes(self):
        """Test attention with different batch sizes"""
        config = NTMMConfig()
        attn = NTMMAttention(config)
        
        seq_len = 10
        for batch_size in [1, 2, 4, 8]:
            hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
            output, _, _ = attn(hidden_states)
            assert output.shape == (batch_size, seq_len, config.hidden_size)
