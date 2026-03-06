# Benchmark Templates

## System Setup Script

```bash
#!/bin/bash
# setup_npu_env.sh

# Ascend toolkit
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PATH=/usr/local/Ascend/8.5.0/compiler/bishengir/bin:$PATH

# Memory allocation
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32

# Network configuration
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo

# SGLang optimizations
export SGLANG_SET_CPU_AFFINITY=1
unset ASCEND_LAUNCH_BLOCKING

# Model-specific optimizations
export SGLANG_NPU_USE_MLAPO=1
export SGLANG_USE_FIA_NZ=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export ENABLE_MOE_NZ=1
```

## PD Mixed Mode Launch Script

```bash
#!/bin/bash
# launch_pd_mixed.sh

export SGLANG_SET_CPU_AFFINITY=1
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PATH=/usr/local/Ascend/8.5.0/compiler/bishengir/bin:$PATH

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo

# Model-specific environment variables
export SGLANG_NPU_USE_MLAPO=1
export SGLANG_USE_FIA_NZ=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export ENABLE_MOE_NZ=1

MODEL_PATH=/path/to/model

python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --tp 16 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --quantization modelslim \
    --watchdog-timeout 9000 \
    --host 0.0.0.0 --port 30000 \
    --cuda-graph-bs 8 16 24 \
    --mem-fraction-static 0.74 \
    --max-running-requests 256 \
    --disable-radix-cache \
    --chunked-prefill-size -1 \
    --max-prefill-tokens 15000 \
    --moe-a2a-backend deepep --deepep-mode auto \
    --enable-dp-attention --dp-size 4 --enable-dp-lm-head \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --dtype bfloat16
```

## PD Separation Mode

### Prefill Server

```bash
#!/bin/bash
# launch_prefill.sh

export SGLANG_SET_CPU_AFFINITY=1
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PATH=/usr/local/Ascend/8.5.0/compiler/bishengir/bin:$PATH

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32

export ASCEND_MF_STORE_URL="tcp://PREFILL_IP:24669"

export SGLANG_NPU_USE_MLAPO=1
export SGLANG_USE_FIA_NZ=1
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export TASK_QUEUE_ENABLE=2

export HCCL_BUFFSIZE=1536
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo

MODEL_PATH=/path/to/model
PREFILL_IP=<prefill_server_ip>

python -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --disaggregation-mode prefill \
    --host ${PREFILL_IP} \
    --port 8000 \
    --disaggregation-bootstrap-port 8998 \
    --trust-remote-code \
    --nnodes 1 --node-rank 0 \
    --tp-size 16 --dp-size 2 \
    --mem-fraction-static 0.81 \
    --attention-backend ascend \
    --device npu \
    --quantization modelslim \
    --disaggregation-transfer-backend ascend \
    --max-running-requests 8 \
    --context-length 8192 \
    --disable-radix-cache \
    --chunked-prefill-size -1 \
    --max-prefill-tokens 28680 \
    --moe-a2a-backend deepep --deepep-mode normal \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 1 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 \
    --enable-dp-attention \
    --disable-shared-experts-fusion \
    --dtype bfloat16
```

### Decode Server

```bash
#!/bin/bash
# launch_decode.sh

export SGLANG_SET_CPU_AFFINITY=1
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PATH=/usr/local/Ascend/8.5.0/compiler/bishengir/bin:$PATH

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32

export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1
export TASK_QUEUE_ENABLE=1

export HCCL_BUFFSIZE=650
export HCCL_SOCKET_IFNAME=<network_interface>
export GLOO_SOCKET_IFNAME=<network_interface>

export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=78

MODEL_PATH=/path/to/model
DECODE_IP=<decode_server_ip>
MASTER_IP=<decode_master_ip>
NODE_RANK=<0_or_1>

python -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --disaggregation-mode decode \
    --host ${DECODE_IP} \
    --port 8001 \
    --trust-remote-code \
    --dist-init-addr ${MASTER_IP}:5000 \
    --nnodes 2 --node-rank ${NODE_RANK} \
    --tp-size 32 --dp-size 32 \
    --mem-fraction-static 0.815 \
    --max-running-requests 832 \
    --attention-backend ascend \
    --device npu \
    --quantization modelslim \
    --moe-a2a-backend deepep \
    --enable-dp-attention \
    --deepep-mode low_latency \
    --enable-dp-lm-head \
    --moe-dense-tp 1 \
    --cuda-graph-bs 12 14 16 18 20 22 24 26 \
    --disaggregation-transfer-backend ascend \
    --watchdog-timeout 9000 \
    --context-length 8192 \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 2 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 3 \
    --tokenizer-worker-num 4 \
    --prefill-round-robin-balance \
    --disable-shared-experts-fusion \
    --dtype bfloat16 \
    --load-balance-method decode_round_robin
```

### Router

```bash
#!/bin/bash
# launch_router.sh

export SGLANG_DP_ROUND_ROBIN=1

python -m sglang_router.launch_router \
    --pd-disaggregation \
    --policy cache_aware \
    --prefill http://PREFILL_IP1:8000 8998 \
    --prefill http://PREFILL_IP2:8000 8999 \
    --decode http://DECODE_IP:8001 \
    --host 0.0.0.0 \
    --port 6688 \
    --mini-lb
```

## Benchmark Script

```bash
#!/bin/bash
# run_benchmark.sh

ROUTER_URL="http://127.0.0.1:6688"
MODEL_NAME="deepseek-ai/DeepSeek-R1"

# Throughput benchmark (max throughput)
python -m sglang.bench_serving \
    --dataset-name random \
    --backend sglang \
    --host ${ROUTER_URL#http://} \
    --port 6688 \
    --model ${MODEL_NAME} \
    --max-concurrency 768 \
    --random-input-len 3500 \
    --random-output-len 1500 \
    --num-prompts 3072 \
    --random-range-ratio 1 \
    --request-rate 16

# Latency benchmark (single request)
python -m sglang.bench_serving \
    --dataset-name random \
    --backend sglang \
    --host ${ROUTER_URL#http://} \
    --port 6688 \
    --model ${MODEL_NAME} \
    --max-concurrency 32 \
    --random-input-len 6000 \
    --random-output-len 1600 \
    --num-prompts 32 \
    --random-range-ratio 1
```

## Configuration Variant Testing

```bash
#!/bin/bash
# test_configs.sh

MODEL_PATH=/path/to/model
CONFIGS=(
    "tp=8:dp=1:ep=1"
    "tp=8:dp=2:ep=1"
    "tp=16:dp=2:ep=8"
    "tp=16:dp=4:ep=8"
)

for config in "${CONFIGS[@]}"; do
    IFS=':' read -ra PARAMS <<< "$config"
    TP=""
    DP=""
    EP=""
    
    for param in "${PARAMS[@]}"; do
        IFS='=' read -ra KV <<< "$param"
        case "${KV[0]}" in
            tp) TP="${KV[1]}" ;;
            dp) DP="${KV[1]}" ;;
            ep) EP="${KV[1]}" ;;
        esac
    done
    
    echo "Testing config: TP=$TP, DP=$DP, EP=$EP"
    
    # Launch server
    python -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --tp ${TP} \
        --dp-size ${DP} \
        --ep-size ${EP} \
        --attention-backend ascend \
        --device npu \
        --host 0.0.0.0 --port 30000 \
        --mem-fraction-static 0.74 \
        --dtype bfloat16 &
    
    SERVER_PID=$!
    sleep 60  # Wait for server to start
    
    # Run benchmark
    python -m sglang.bench_serving \
        --dataset-name random \
        --backend sglang \
        --host 127.0.0.1 --port 30000 \
        --random-input-len 4000 \
        --random-output-len 1000 \
        --num-prompts 100 \
        --max-concurrency 64 \
        > results_tp${TP}_dp${DP}_ep${EP}.json
    
    # Stop server
    kill $SERVER_PID
    sleep 10
done

echo "All configurations tested. Results saved to results_*.json"
```

## Metrics Collection

### Key Metrics to Collect

| Metric | Description | Target |
|--------|-------------|--------|
| Throughput | Output tokens per second | Higher is better |
| TTFT | Time to First Token | Lower is better |
| ITL | Inter-Token Latency | Lower is better |
| Memory Usage | GPU memory utilization | < 95% |
| Queue Length | Pending requests | Low for latency-sensitive |

### Benchmark Output Parsing

```python
import json

def parse_benchmark_results(result_file):
    with open(result_file) as f:
        data = json.load(f)
    
    return {
        "throughput": data.get("output_throughput", 0),
        "ttft_mean": data.get("ttft_mean", 0),
        "ttft_p99": data.get("ttft_p99", 0),
        "itl_mean": data.get("itl_mean", 0),
        "itl_p99": data.get("itl_p99", 0),
    }
```

## Report Template

```markdown
# SGLang NPU Tuning Report

## Summary
- Model: <model_name>
- Hardware: <hardware_info>
- Best Configuration: TP=<tp>, DP=<dp>, EP=<ep>, PP=<pp>

## Hardware Configuration
- NPU Model: <npu_model>
- NPU Count: <npu_count>
- Memory per NPU: <memory_gb> GB
- Network: <network_type>

## Model Configuration
- Architecture: <architecture_type>
- Hidden Size: <hidden_size>
- Layers: <num_layers>
- Attention Heads: <num_heads>
- KV Heads: <num_kv_heads>
- MoE: <is_moe>
- MLA: <is_mla>

## Configuration Analysis

| Config | TP | DP | EP | PP | Weight Mem | KV Cache | Max Tokens |
|--------|----|----|----|----|-----------|----------|------------|
| 1      | 8  | 1  | 1  | 1  | XX GB     | XX KB    | XXXX       |
| 2      | 16 | 2  | 8  | 1  | XX GB     | XX KB    | XXXX       |

## Benchmark Results

| Config | Throughput (tok/s) | TTFT (ms) | ITL (ms) |
|--------|-------------------|-----------|----------|
| 1      | XXXX              | XX        | XX       |
| 2      | XXXX              | XX        | XX       |

## Recommendations

1. **Best Configuration**: Config X with TP=X, DP=X, EP=X
2. **Memory Optimization**: Consider quantization if memory constrained
3. **Throughput Optimization**: Increase batch size and concurrency
4. **Latency Optimization**: Use PD separation for latency-sensitive workloads

## Launch Script

```bash
# Recommended launch command
python -m sglang.launch_server \
    --model-path /path/to/model \
    --tp <tp> --dp-size <dp> --ep-size <ep> \
    --attention-backend ascend \
    --device npu \
    ...
```
```

## Common Issues and Solutions

### Server Fails to Start

1. **Memory Error**: Reduce `mem_fraction_static` or enable quantization
2. **Port Conflict**: Change port number
3. **NPU Not Detected**: Check driver and NPU status

### Low Throughput

1. **Increase concurrency**: `--max-concurrency`
2. **Enable CUDA graph**: `--cuda-graph-bs`
3. **Adjust batch sizes**: `--max-running-requests`

### High Latency

1. **Reduce batch size**: Lower `--max-running-requests`
2. **Enable PD separation**: Separate prefill and decode
3. **Use speculative decoding**: `--speculative-algorithm NEXTN`
