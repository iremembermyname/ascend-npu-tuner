# Memory Modeling

## Core Principle

**Derive memory calculations by analyzing SGLang source code, NOT from theoretical formulas.** This ensures accuracy and maintainability as SGLang evolves.

## Source Code Reference Table

| Component | Source File | Key Method/Function |
|-----------|-------------|---------------------|
| Model params extraction | `configs/model_config.py` | `ModelConfig._derive_model_shapes()` |
| KV heads calculation | `configs/model_config.py` | `ModelConfig.get_num_kv_heads()` |
| MLA detection | `configs/model_config.py` | Architecture list in `_derive_model_shapes()` |
| MoE detection | `models/hunyuan.py` | `_is_moe()` function |
| KV per token | `model_runner_kv_cache_mixin.py` | `get_cell_size_per_token()` |
| Max tokens | `model_runner_kv_cache_mixin.py` | `profile_max_num_token()` |
| Available memory | `utils/common.py` | `get_available_gpu_memory()` |
| Weight memory | `models/*.py` | Model class `__init__` methods |
| Linear layer sharding | `layers/linear.py` | `ReplicatedLinear`, `ColumnParallelLinear`, `RowParallelLinear` |
| MoE expert sharding | `layers/moe/fused_moe_triton/layer.py` | `num_local_experts`, `intermediate_size_per_partition` |

## Extract Model Architecture Parameters

```python
def extract_model_params_from_config(model_path: str) -> dict:
    """
    Extract model architecture parameters by analyzing SGLang's ModelConfig.
    """
    from sglang.srt.configs.model_config import ModelConfig, AttentionArch
    from sglang.srt.utils.hf_transformers_utils import get_config, get_hf_text_config
    
    hf_config = get_config(model_path, trust_remote_code=True)
    hf_text_config = get_hf_text_config(hf_config)
    
    params = {
        "hidden_size": hf_text_config.hidden_size,
        "num_hidden_layers": hf_text_config.num_hidden_layers,
        "num_attention_heads": hf_text_config.num_attention_heads,
        "head_dim": getattr(hf_text_config, "head_dim", 
                           hf_text_config.hidden_size // hf_text_config.num_attention_heads),
        "vocab_size": hf_text_config.vocab_size,
        "intermediate_size": getattr(hf_text_config, "intermediate_size", None),
    }
    
    # KV heads detection
    kv_head_attrs = ["n_head_kv", "num_kv_heads", "num_key_value_heads", 
                     "multi_query_group_num", "num_attention_groups"]
    for attr in kv_head_attrs:
        if hasattr(hf_text_config, attr):
            params["num_key_value_heads"] = getattr(hf_text_config, attr)
            break
    if "num_key_value_heads" not in params:
        params["num_key_value_heads"] = params["num_attention_heads"]
    
    # MLA detection
    architectures = getattr(hf_config, "architectures", [])
    mla_architectures = [
        "DeepseekV2ForCausalLM", "DeepseekV32ForCausalLM", "DeepseekV3ForCausalLM",
        "DeepseekV3ForCausalLMNextN", "Glm4MoeLiteForCausalLM", "GlmMoeDsaForCausalLM",
        "LongcatFlashForCausalLM", "LongcatFlashForCausalLMNextN", "DotsVLMForCausalLM",
        "MistralLarge3ForCausalLM", "PixtralForConditionalGeneration",
        "MistralLarge3ForCausalLMEagle", "KimiK25ForConditionalGeneration",
        "MiniCPM3ForCausalLM", "DeepseekVL2ForCausalLM", "KimiVLForConditionalGeneration",
        "KimiLinearForCausalLM", "BailingMoeV2_5ForCausalLM", "BailingMoeForCausalLMNextN",
        "SarvamMLAForCausalLM",
    ]
    
    params["is_mla"] = any(arch in architectures for arch in mla_architectures)
    
    if params["is_mla"]:
        params["attention_arch"] = "MLA"
        params["kv_lora_rank"] = getattr(hf_text_config, "kv_lora_rank", None)
        params["qk_rope_head_dim"] = getattr(hf_text_config, "qk_rope_head_dim", None)
        params["qk_nope_head_dim"] = getattr(hf_text_config, "qk_nope_head_dim", None)
        params["v_head_dim"] = getattr(hf_text_config, "v_head_dim", params["head_dim"])
    else:
        params["attention_arch"] = "MHA"
        params["v_head_dim"] = getattr(hf_text_config, "v_head_dim", params["head_dim"])
    
    # MoE detection
    num_experts = getattr(hf_text_config, "num_experts", None)
    n_routed_experts = getattr(hf_text_config, "n_routed_experts", None)
    
    if num_experts is not None:
        if isinstance(num_experts, int) and num_experts > 1:
            params["is_moe"] = True
            params["num_experts"] = num_experts
        elif isinstance(num_experts, list) and max(num_experts) > 1:
            params["is_moe"] = True
            params["num_experts"] = max(num_experts)
        else:
            params["is_moe"] = False
    elif n_routed_experts is not None and n_routed_experts > 1:
        params["is_moe"] = True
        params["num_experts"] = n_routed_experts
    else:
        params["is_moe"] = False
    
    if params["is_moe"]:
        params["num_experts_per_tok"] = getattr(hf_text_config, "num_experts_per_tok", 1)
        params["moe_intermediate_size"] = getattr(hf_text_config, "moe_intermediate_size",
                                                  params["intermediate_size"])
        params["num_shared_experts"] = getattr(hf_text_config, "num_shared_experts", 0)
        if params["num_shared_experts"] == 0:
            params["num_shared_experts"] = getattr(hf_text_config, "n_shared_experts", 0)
    
    # Quantization detection
    quant_cfg = getattr(hf_config, "quantization_config", None)
    if quant_cfg is not None:
        if not isinstance(quant_cfg, dict):
            quant_cfg = quant_cfg.to_dict()
        params["quantization"] = quant_cfg.get("quant_method", "unknown")
        params["quantization_config"] = quant_cfg
    else:
        params["quantization"] = None
    
    return params
```

## KV Cache Memory per Token

```python
def calc_kv_per_token_from_code(model_params: dict, tp_size: int, dp_size: int = 1,
                                 enable_dp_attention: bool = False) -> int:
    """
    Calculate KV cache memory per token by analyzing SGLang's get_cell_size_per_token.
    """
    kv_size = 2  # bf16 = 2 bytes
    num_layers = model_params["num_hidden_layers"]
    
    if model_params["attention_arch"] == "MLA":
        kv_lora_rank = model_params["kv_lora_rank"]
        qk_rope_head_dim = model_params["qk_rope_head_dim"]
        cell_size = (kv_lora_rank + qk_rope_head_dim) * num_layers * kv_size
    else:
        if enable_dp_attention:
            attention_tp_size = tp_size // dp_size
        else:
            attention_tp_size = tp_size
        
        num_kv_heads = model_params["num_key_value_heads"]
        num_kv_heads_per_npu = max(1, num_kv_heads // attention_tp_size)
        
        head_dim = model_params["head_dim"]
        v_head_dim = model_params["v_head_dim"]
        
        cell_size = num_kv_heads_per_npu * (head_dim + v_head_dim) * num_layers * kv_size
    
    return cell_size
```

## Max Total Tokens Calculation

```python
def calc_max_total_tokens_from_code(
    npu_memory_gb: float,
    model_params: dict,
    tp_size: int,
    dp_size: int = 1,
    ep_size: int = 1,
    mem_fraction_static: float = 0.85,
    enable_dp_attention: bool = False,
) -> int:
    """
    Calculate max total tokens by analyzing SGLang's profile_max_num_token.
    """
    total_gpu_memory = npu_memory_gb
    available_gpu_memory = total_gpu_memory * 0.95
    rest_memory = available_gpu_memory - total_gpu_memory * (1 - mem_fraction_static)
    
    cell_size = calc_kv_per_token_from_code(
        model_params, tp_size, dp_size, enable_dp_attention
    )
    
    max_total_tokens = int(rest_memory * (1 << 30)) // cell_size
    
    return max_total_tokens
```

## Parallelism Sharding Rules

### Attention Layer Sharding

| Tensor | Layer Type | Sharding | Formula |
|--------|-----------|----------|---------|
| fused_qkv_a_proj_with_mqa | ReplicatedLinear | No sharding | Full shape on each GPU |
| q_b_proj | ColumnParallelLinear | TP (output_dim) | output_size / tp_size |
| kv_b_proj | ColumnParallelLinear | TP (output_dim) | output_size / tp_size |
| o_proj | RowParallelLinear | TP (input_dim) | input_size / tp_size |

### MoE Layer Sharding

| Tensor | Sharding | Formula |
|--------|----------|---------|
| Routed Experts | EP + TP | num_experts / ep_size, intermediate_size / moe_tp_size |
| Shared Experts | TP only | intermediate_size / tp_size |
| Gate | No sharding | Full shape on each GPU |

**Key Formula** (from `parallel_state.py:1863`):
```python
moe_tp_size = tp_size // ep_size // moe_dp_size
intermediate_size_per_partition = intermediate_size // moe_tp_size
num_local_experts = num_experts // ep_size
```

## DeepSeek V3 Example (TP=8, EP=8, FP8)

```
Configuration:
├── num_hidden_layers: 61
├── hidden_size: 7168
├── num_attention_heads: 128
├── kv_lora_rank: 512
├── q_lora_rank: 1536
├── qk_rope_head_dim: 64
├── qk_nope_head_dim: 128
├── v_head_dim: 128
├── qk_head_dim: 192 (qk_nope_head_dim + qk_rope_head_dim)
├── n_routed_experts: 256
├── moe_intermediate_size: 2048
├── n_shared_experts: 1
├── first_k_dense_replace: 3 (first 3 layers are dense MLP)
├── intermediate_size: 18432 (dense MLP intermediate size)
└── moe_layer_freq: 1

MoE Parallelism Calculation:
├── moe_tp_size = tp_size // ep_size // moe_dp_size = 8 // 8 // 1 = 1
├── num_local_experts = n_routed_experts // ep_size = 256 // 8 = 32
└── intermediate_size_per_partition = moe_intermediate_size // moe_tp_size = 2048 // 1 = 2048

Attention Memory per Layer (all 61 layers):
├── fused_qkv_a_proj: [7168, 2112] = 15.1 MB (ReplicatedLinear, NOT sharded)
│   └── output_dim = q_lora_rank + kv_lora_rank + qk_rope_head_dim = 1536 + 512 + 64 = 2112
├── q_b_proj: [1536, 3072] = 4.5 MB (ColumnParallelLinear, TP sharded)
│   └── output_dim = num_heads * qk_head_dim / tp_size = 128 * 192 / 8 = 3072
├── kv_b_proj: [512, 4096] = 2.0 MB (ColumnParallelLinear, TP sharded)
│   └── output_dim = num_heads * (qk_nope_head_dim + v_head_dim) / tp_size = 128 * 256 / 8 = 4096
├── o_proj: [2048, 7168] = 14.0 MB (RowParallelLinear, TP sharded)
│   └── input_dim = num_heads * v_head_dim / tp_size = 128 * 128 / 8 = 2048
└── Total: 35.6 MB/layer × 61 layers = 2.17 GB

Dense MLP Memory (Layer 0-2, first 3 layers):
├── gate_up_proj: [7168, 4608] = 31.5 MB (TP sharded)
│   └── output_dim = intermediate_size * 2 / tp_size = 18432 * 2 / 8 = 4608
├── down_proj: [2304, 7168] = 15.7 MB (TP sharded)
│   └── input_dim = intermediate_size / tp_size = 18432 / 8 = 2304
└── Total: 47.2 MB/layer × 3 layers = 141.6 MB

MoE Memory per Layer (Layer 3-60, last 58 layers):
├── Routed Experts: 32 experts × ([7168, 4096] + [2048, 7168]) = 1,411 MB (EP sharded, NOT TP sharded)
│   └── moe_tp_size = 1, so intermediate_size NOT divided by TP
│   └── gate_up_proj: [hidden_size, intermediate_size_per_partition * 2] = [7168, 4096]
│   └── down_proj: [intermediate_size_per_partition, hidden_size] = [2048, 7168]
│   └── Per expert: 7168×4096 + 2048×7168 = 44.1 MB (FP8)
│   └── 32 local experts: 32 × 44.1 MB = 1,411 MB
├── Shared Experts: [7168, 512] + [256, 7168] = 5.5 MB (TP sharded only, NOT EP sharded)
│   └── intermediate_size = moe_intermediate_size * n_shared_experts = 2048
│   └── TP sharded: intermediate_size / tp_size = 2048 / 8 = 256
│   └── gate_up_proj: [7168, 256*2] = [7168, 512], down_proj: [256, 7168]
├── Gate: [256, 7168] = 1.8 MB (replicated, NOT sharded)
│   └── shape = [n_routed_experts, hidden_size] = [256, 7168]
└── Total: 1,418 MB/layer × 58 layers = 82.2 GB

Layer-wise Summary:
├── Dense MLP Layers (0-2): (35.6 + 47.2) MB/layer × 3 = 248.4 MB
└── MoE Layers (3-60): (35.6 + 1,418) MB/layer × 58 = 84.1 GB

Total Weight Memory: 248.4 MB + 84.1 GB ≈ 84.3 GB/GPU
KV Cache: 43.8 KB/token (MLA + NSA indexer)
Max Tokens: ~0 (84.3 GB weight exceeds 64 GB GPU capacity!)

WARNING: TP=8, EP=8 configuration requires ~84 GB/GPU for weights alone.
Recommended: Use 80GB/96GB GPUs or add PP (Pipeline Parallelism).
```

## Weight Memory Estimation

### Dense Model Weight Memory

```python
def estimate_dense_weight_memory(model_params, tp_size, dtype_size=2):
    """
    Estimate weight memory for dense models.
    """
    h = model_params["hidden_size"]
    i = model_params["intermediate_size"]
    l = model_params["num_hidden_layers"]
    v = model_params["vocab_size"]
    
    # Attention weights (per layer, TP sharded)
    attn_weight = (h * h * 4) / tp_size * dtype_size  # Q, K, V, O
    
    # MLP weights (per layer, TP sharded)
    mlp_weight = (h * i * 3) / tp_size * dtype_size  # gate, up, down
    
    # Embedding (TP sharded)
    embed_weight = (v * h) / tp_size * dtype_size
    
    total = (attn_weight + mlp_weight) * l + embed_weight
    return total
```

### MoE Model Weight Memory

```python
def estimate_moe_weight_memory(model_params, tp_size, ep_size, dtype_size=1):
    """
    Estimate weight memory for MoE models (FP8 dtype_size=1).
    """
    h = model_params["hidden_size"]
    i = model_params["intermediate_size"]
    mi = model_params.get("moe_intermediate_size", i)
    l = model_params["num_hidden_layers"]
    num_experts = model_params["num_experts"]
    num_shared = model_params.get("num_shared_experts", 0)
    
    moe_tp_size = tp_size // ep_size
    num_local_experts = num_experts // ep_size
    
    # Routed experts (EP sharded)
    expert_weight = num_local_experts * (h * mi * 2 + mi * h) * dtype_size
    
    # Shared experts (TP sharded only)
    shared_weight = num_shared * (h * mi * 2 + mi * h) / tp_size * dtype_size
    
    # Attention weights (TP sharded)
    attn_weight = h * h * 4 / tp_size * dtype_size
    
    # Dense MLP (first_k_dense layers)
    dense_mlp_weight = h * i * 3 / tp_size * dtype_size
    
    return (attn_weight + expert_weight + shared_weight) * l
```
