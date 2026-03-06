---
name: ascend-npu-tuner
description: Use when tuning SGLang performance on Ascend NPU. Triggers when user mentions NPU tuning, Ascend optimization, SGLang performance optimization on Huawei hardware, or asks for optimal configuration for NPU deployment. This skill analyzes user requirements and runs benchmarks to find the best configuration.
---

# Ascend NPU SGLang Performance Tuner

Automatically tune SGLang serving performance on Huawei Ascend NPU.

## Overview

This skill helps users find optimal SGLang configurations for Ascend NPU by:
1. Collecting structured input parameters
2. Analyzing requirements and recommending initial configuration
3. Automatically deploying and running benchmarks on user servers
4. Outputting optimized launch scripts and tuning reports

## When to Use

Invoke this skill when:
- User wants to optimize SGLang on Ascend NPU
- User mentions "NPU tuning", "Ascend optimization", "Huawei NPU"
- User asks for best configuration for NPU deployment
- User needs performance recommendations for SGLang on NPU

## Input Parameters

### Required Parameters

Collect these from the user before proceeding:

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `model` | string | Model name or HuggingFace path | `deepseek-ai/DeepSeek-V2.5` |
| `servers` | list | Server connection info | See format below |
| `npu_count` | int | Number of NPUs to use | `8`, `16`, `64` |
| `input_len` | int | Average input token length | `1024`, `4096` |
| `output_len` | int | Average output token length | `256`, `1024` |

**Server format:**
```json
[
  {"ip": "10.0.0.1", "user": "root", "password": "xxx", "port": 22},
  {"ip": "10.0.0.2", "user": "root", "password": "xxx", "port": 22}
]
```

### Optional Parameters

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `latency_target_ms` | int | Target latency in milliseconds | No limit |
| `quantization` | string | Quantization method | `None` |
| `enable_lora` | bool | Enable LoRA serving | `False` |
| `lora_paths` | list | LoRA weight paths | `[]` |
| `model_weight_path` | string | Local model weight path | Auto-download |
| `docker_image` | string | Docker image to use | Default SGLang image |

### Constraints

- `npu_count` MUST be less than total NPU count across all servers
- Servers MUST have Docker pre-installed
- Servers MUST be network-accessible to each other

## Workflow

### Phase 1: Environment Detection

1. Connect to all servers via SSH
2. Detect NPU model (910B1/B2/B3/B4)
3. Detect NPU topology (single-node/multi-node)
4. Verify `npu_count < total_npu_count`
5. Check Docker availability

**Commands for detection:**
```bash
npu-smi info
npu-smi info -l | grep "Total Count" | awk '{print $4}'
docker --version
```

See [references/npu_specs.md](references/npu_specs.md) for NPU specifications.

### Phase 2: Memory Modeling and Configuration Generation

**Core Principle:** Generate multiple candidate configurations based on memory modeling, NOT hardcoded best practices. Let the benchmark phase determine the optimal configuration.

#### Step 1: Extract Model Architecture Parameters

Parse model config from HuggingFace or local path:

```python
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.utils.hf_transformers_utils import get_config, get_hf_text_config

hf_config = get_config(model_path, trust_remote_code=True)
hf_text_config = get_hf_text_config(hf_config)
```

Key parameters to extract:
- `hidden_size`, `num_hidden_layers`, `num_attention_heads`
- `num_key_value_heads` (for GQA)
- `intermediate_size` (FFN dimension)
- `vocab_size`, `max_position_embeddings`

#### Step 2: Detect Special Architectures

**MLA Detection:**
Check if `kv_lora_rank` exists in config. MLA architectures include:
- DeepSeek V2/V3
- GLM4 MoE
- Mistral Large 3
- Kimi K2

**MoE Detection:**
Check if `num_experts` > 1 or `n_routed_experts` > 1.

**Quantization Detection:**
Check `quantization_config` in model config.

#### Step 3: Calculate Memory Requirements

See [references/memory_modeling.md](references/memory_modeling.md) for detailed formulas.

**KV Cache per Token:**
- MLA: `(kv_lora_rank + qk_rope_head_dim) * num_layers * 2` bytes
- MHA/GQA: `num_kv_heads_per_npu * (head_dim + v_head_dim) * num_layers * 2` bytes

**Weight Memory:**
- Attention weights: varies by architecture
- MoE weights: depends on EP/TP sharding
- Use `mem_fraction_static` to estimate available memory for KV cache

#### Step 4: Generate Candidate Configurations

See [references/parallelism_guide.md](references/parallelism_guide.md) for constraints.

Generate configurations with different:
- TP (Tensor Parallelism): 1, 2, 4, 8, 16...
- DP (Data Parallelism for Attention): 1, 2, 4...
- EP (Expert Parallelism for MoE): 1, 2, 4, 8...
- PP (Pipeline Parallelism): 1, 2, 4...

**Constraint Summary:**
| Parallelism | Constraint |
|-------------|------------|
| TP | `tp_size * pp_size <= npu_count` |
| DP Attention | `tp_size % dp_size == 0` |
| Attention TP | `num_heads % (tp_size // dp_size) == 0` |
| EP | `ep_size <= tp_size` and `num_experts % ep_size == 0` |

**Output:** Candidate configurations table with memory estimates.

### Phase 3: Benchmark Execution

See [references/benchmark_templates.md](references/benchmark_templates.md) for templates.

#### Step 1: Deploy SGLang Server

For each candidate configuration:
1. Generate launch script
2. Deploy to servers via SSH
3. Start SGLang server
4. Wait for server ready

#### Step 2: Run Benchmark

```bash
python -m sglang.bench_serving \
    --dataset-name random \
    --backend sglang \
    --host <server_ip> --port 30000 \
    --model <model_name> \
    --random-input-len <input_len> \
    --random-output-len <output_len> \
    --num-prompts 100 \
    --max-concurrency 64
```

#### Step 3: Collect Metrics

For each configuration, collect:
- Throughput (tokens/s)
- TTFT (Time to First Token)
- ITL (Inter-Token Latency)
- Memory utilization

### Phase 4: Report Generation

Generate tuning report with:
1. **Configuration comparison table** - All candidates with metrics
2. **Best configuration** - Optimal TP/DP/EP/PP values
3. **Launch script** - Ready-to-use script
4. **Recommendations** - Further optimization suggestions

## Output Format

### Candidate Configurations Table

```
| Config | TP | DP | EP | PP | Weight Mem | KV Cache | Max Tokens |
|--------|----|----|----|----|-----------|----------|------------|
| 1      | 8  | 1  | 8  | 1  | 84.3 GB   | 43.8 KB  | ~0         |
| 2      | 16 | 2  | 8  | 1  | 42.2 GB   | 21.9 KB  | ~500K      |
| 3      | 16 | 4  | 4  | 1  | 42.2 GB   | 10.9 KB  | ~1M        |
```

### Launch Script

```bash
#!/bin/bash
export SGLANG_SET_CPU_AFFINITY=1
# ... environment setup ...

python -m sglang.launch_server \
    --model-path /path/to/model \
    --tp 16 --dp-size 4 --ep-size 4 \
    --attention-backend ascend \
    --device npu \
    # ... other args ...
```

### Tuning Report

```markdown
# SGLang NPU Tuning Report

## Summary
- Model: DeepSeek-V3 (671B MoE)
- Hardware: 2x Atlas 800I A2 (16 NPUs total)
- Best Configuration: TP=16, DP=4, EP=4

## Configuration Analysis
...

## Benchmark Results
...

## Recommendations
...
```

## References

- [NPU Specifications](references/npu_specs.md) - NPU models, memory specs, detection commands
- [Memory Modeling](references/memory_modeling.md) - Detailed memory calculation formulas
- [Parallelism Guide](references/parallelism_guide.md) - TP/DP/EP/PP configuration rules
- [Benchmark Templates](references/benchmark_templates.md) - Launch scripts and benchmark commands

## Key Source Code References

When analyzing SGLang for memory modeling, reference these files:

| Component | Source File |
|-----------|-------------|
| Model params | `python/sglang/srt/configs/model_config.py` |
| KV cache sizing | `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` |
| Parallelism | `python/sglang/srt/distributed/parallel_state.py` |
| Server args | `python/sglang/srt/server_args.py` |
| Linear layers | `python/sglang/srt/layers/linear.py` |
| MoE layers | `python/sglang/srt/layers/moe/` |

## PD Separation Mode

For disaggregated prefill-decode deployment, see [references/benchmark_templates.md](references/benchmark_templates.md) for:
- Prefill server configuration
- Decode server configuration
- Router configuration
