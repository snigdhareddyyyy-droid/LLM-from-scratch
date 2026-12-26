"""Model configurations."""

# The smallest GPT-2 size (124M parameters when the output layer shares the
# token embedding weights).
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

# OpenAI's released weights use bias terms in the query, key and value layers.
GPT2_CONFIG_124M = {**GPT_CONFIG_124M, "qkv_bias": True}
GPT2_CONFIG_355M = {**GPT2_CONFIG_124M, "emb_dim": 1024, "n_layers": 24, "n_heads": 16}
