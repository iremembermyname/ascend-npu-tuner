# Parallelism Guide

## Parallelism Types Overview

| Type | Full Name | Purpose | Memory Effect |
|------|-----------|---------|---------------|
| TP | Tensor Parallelism | Shard model weights across devices | Weight / TP |
| DP | Data Parallelism | Replicate model for batch parallelism | KV cache / DP |
| EP | Expert Parallelism | Shard MoE experts across devices | Expert weights / EP |
| PP | Pipeline Parallelism | Shard model layers across devices | All weights / PP |

## Tensor Parallelism (TP)

### What it does
Shards model weights (attention, MLP) across devices. Each device holds a portion of the weights.

### When to use
- Default for most models
- Required for models that don't fit on single device

### Constraints
- `tp_size * pp_size <= npu_count` (world_size constraint)
- `num_attention_heads % (tp_size // dp_size) == 0` (attention head divisibility)

### Memory Effect
- Attention weights: divided by TP
- MLP weights: divided by TP
- KV cache: NOT divided by TP (unless DP attention)

## Data Parallelism for Attention (DP Attention)

### What it does
Replicates attention computation across devices. Each device processes different batch of requests.

### When to use
- MLA models (DeepSeek V2/V3, GLM4 MoE)
- When KV cache is the bottleneck
- Long context scenarios

### Constraints
- `tp_size % dp_size == 0` (TP must be divisible by DP)
- `num_attention_heads % (tp_size // dp_size) == 0` (attention heads must divide evenly)

### Memory Effect
- KV cache: divided by DP size
- Attention weights: divided by `tp_size // dp_size` (attention TP size)

### Example
```
TP=16, DP=4:
├── Attention TP size = 16 / 4 = 4
├── KV cache divided by 4
├── Attention weights divided by 4
└── MLP weights divided by 16
```

## Expert Parallelism (EP)

### What it does
Shards MoE experts across devices. Each device holds a subset of experts.

### When to use
- MoE models (DeepSeek, Mixtral, Qwen MoE)
- When expert weights are the bottleneck

### Constraints
- `ep_size <= tp_size` (EP cannot exceed TP)
- `num_experts % ep_size == 0` (experts must divide evenly)

### Memory Effect
- Routed expert weights: divided by EP
- Shared expert weights: NOT divided by EP (only TP)
- Gate weights: NOT sharded

### MoE TP Size Formula
```python
moe_tp_size = tp_size // ep_size // moe_dp_size
intermediate_size_per_partition = moe_intermediate_size // moe_tp_size
num_local_experts = num_experts // ep_size
```

### Example
```
TP=16, EP=8:
├── MoE TP size = 16 / 8 = 1
├── Each device holds 256/8 = 32 experts
├── Expert intermediate size NOT divided by TP (moe_tp_size=1)
└── Shared experts still divided by TP=16
```

## Pipeline Parallelism (PP)

### What it does
Shards model layers across devices. Each device holds a subset of layers.

### When to use
- Very large models that don't fit with TP alone
- Multi-node deployments

### Constraints
- `tp_size * pp_size <= npu_count` (world_size constraint)
- Layer distribution must be balanced

### Memory Effect
- All weights: divided by PP

### Trade-offs
- Higher latency (pipeline bubbles)
- Lower memory per device
- Better for throughput-oriented workloads

## Configuration Selection Algorithm

```python
def generate_parallelism_configs(npu_count, model_params, total_memory):
    configs = []
    
    for tp in valid_tp_sizes(model_params["num_attention_heads"]):
        for dp in [1, 2, 4, 8, 16]:
            # Check DP constraint: tp_size % dp_size == 0
            if tp % dp != 0:
                continue
            
            # Calculate actual attention TP size
            attn_tp_size = tp // dp
            
            # Check if attn_tp_size divides num_attention_heads evenly
            if model_params["num_attention_heads"] % attn_tp_size != 0:
                continue
            
            for pp in [1, 2, 4, 8]:
                # Check world size constraint: tp_size * pp_size <= npu_count
                if tp * pp > npu_count:
                    continue
                
                for ep in valid_ep_sizes(model_params.get("num_experts", 1)):
                    # Check EP constraint: ep_size <= tp_size
                    if ep > tp:
                        continue
                    
                    # Check EP divides num_experts evenly
                    if model_params.get("num_experts", 1) % ep != 0:
                        continue
                    
                    # Calculate memory for this configuration
                    weight_mem = calc_weight_memory(tp, ep, pp, model_params)
                    kv_mem_per_token = calc_kv_per_token(tp, dp, model_params)
                    
                    # Check if model fits
                    if weight_mem < total_memory * 0.9:
                        configs.append({
                            "tp_size": tp,
                            "dp_size": dp,
                            "pp_size": pp,
                            "ep_size": ep,
                            "attn_tp_size": attn_tp_size,
                            "weight_memory": weight_mem,
                            "kv_per_token": kv_mem_per_token,
                        })
    
    return configs

def valid_tp_sizes(num_heads):
    """Generate valid TP sizes that divide num_heads."""
    sizes = []
    for i in range(1, num_heads + 1):
        if num_heads % i == 0:
            sizes.append(i)
    return sizes

def valid_ep_sizes(num_experts):
    """Generate valid EP sizes that divide num_experts."""
    if num_experts <= 1:
        return [1]
    sizes = []
    for i in range(1, num_experts + 1):
        if num_experts % i == 0:
            sizes.append(i)
    return sizes
```

## Constraint Summary Table

| Parallelism | Constraint | Source |
|-------------|------------|--------|
| TP | `tp_size * pp_size <= npu_count` | `parallel_state.py:1742` |
| DP Attention | `tp_size % dp_size == 0` | `server_args.py:2359` |
| Attention TP | `num_heads % (tp_size // dp_size) == 0` | `server_args.py:2333-2334` |
| EP | `ep_size <= tp_size` | `server_args.py:2343` |
| EP | `num_experts % ep_size == 0` | MoE layer implementation |

## Configuration Recommendations by Model Type

### Dense Models (LLaMA, Qwen, Mistral)

```
Recommended: TP only
├── Single node (8 NPUs): TP=8
├── Multi node (16 NPUs): TP=16
└── If memory constrained: Add PP
```

### MLA Models (DeepSeek V2/V3, GLM4 MoE)

```
Recommended: TP + DP Attention
├── Enable DP Attention for KV cache savings
├── TP=16, DP=4 (attention TP=4)
├── EP for MoE layers
└── Example: TP=16, DP=4, EP=8
```

### MoE Models (Mixtral, Qwen MoE)

```
Recommended: TP + EP
├── EP to shard experts
├── TP for non-expert layers
└── Example: TP=8, EP=8
```

### Large Models (70B+, 671B MoE)

```
Recommended: TP + EP + DP + PP
├── Use all parallelism types
├── Multi-node deployment
└── Example: TP=16, DP=4, EP=8, PP=2
```

## PD Separation (Prefill-Decode Disaggregation)

### When to use
- High throughput requirements
- Long context scenarios
- Latency-sensitive applications

### Configuration
```
Prefill Server:
├── Optimized for throughput
├── Larger batch sizes
├── May use smaller DP
└── Example: TP=16, DP=2

Decode Server:
├── Optimized for latency
├── Smaller batch sizes
├── Larger DP for KV cache
└── Example: TP=32, DP=32

Router:
├── Cache-aware load balancing
├── Round-robin distribution
└── Connects prefill and decode servers
```

## Quick Reference

| Scenario | Recommended Config |
|----------|-------------------|
| 7B model, 8 NPUs | TP=8 |
| 70B model, 8 NPUs | TP=8 (may need quantization) |
| 70B model, 16 NPUs | TP=16 |
| DeepSeek V3, 16 NPUs | TP=16, DP=4, EP=8 |
| DeepSeek V3, 64 NPUs | TP=16, DP=4, EP=8, PP=4 |
| Qwen MoE, 8 NPUs | TP=8, EP=8 |
