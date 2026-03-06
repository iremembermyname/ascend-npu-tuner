# NPU Specifications

## NPU Models

| Model | Memory | Bandwidth | Notes |
|-------|--------|-----------|-------|
| Ascend 910B4 / 910B4_1 | 32 GB HBM | ~1.2 TB/s | Limited memory, may require quantization |
| Ascend 910B1 / 910B2 / 910B2C / 910B3 | 64 GB HBM | ~2.4 TB/s | Better for MoE and large models |
| Ascend 910_9391 / 9392 / 9381 / 9382 / 9372 / 9362 | 64 GB HBM | - | Same as 910B1/B2/B3 series |

## Hardware Platforms

| Platform | NPU Type | NPUs per Server | Suitable For |
|----------|----------|-----------------|--------------|
| Atlas 800I A2 | 910B2/B2C | 8 | Models up to 70B |
| Atlas 800I A3 | 910B3/B4 | 8 | Large-scale, MoE models |

## NPU Detection Commands

```bash
# Check NPU info
npu-smi info

# Check NPU count
npu-smi info -l | grep "Total Count" | awk '{print $4}'

# Check NPU memory
npu-smi info | grep "Memory Usage"

# Check NPU health status
npu-smi info -t health

# Check NPU topology
npu-smi info -t topo
```

## NPU Info Output Example

```
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.3                   Version: 23.0.3                                                |
+------------------------+---------------+----------------------------------------------------------+
| NPU   Name             | Health        | Power(W)           Clock(MHz)                           |
| Chip                   | Bus-Id        | Memory-Usage(MB)   HBM-Usage(MB)                         |
+========================+===============+==========================================================+
| 0     910B2            | OK            | 68.0               2100                                  |
| 0                      | 0000:01:00.0  | 0 / 0             32768 / 65536                           |
+========================+===============+==========================================================+
```

## Network Configuration

### Single-Node Configuration

All NPUs in one server communicate via HCCS (Huawei Cache Coherence System).

```bash
# Check HCCS status
npu-smi info -t board | grep HCCS

# HCCS link status
cat /usr/local/Ascend/driver/version.info
```

### Multi-Node Configuration

Servers communicate via RDMA network.

```bash
# Check network interface
ip link show

# Check RDMA devices
ibv_devinfo

# Set HCCL socket interface
export HCCL_SOCKET_IFNAME=eth0
export GLOO_SOCKET_IFNAME=eth0
```

## System Tuning

```bash
# CPU governor
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# Disable NUMA balancing
sysctl -w kernel.numa_balancing=0

# Reduce swap
sysctl -w vm.swappiness=0

# Scheduler tuning
sysctl -w kernel.sched_migration_cost_ns=50000

# Increase file descriptors
ulimit -n 65535
```

## Environment Variables

### Essential Environment Variables

```bash
# Ascend toolkit
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# Compiler path
export PATH=/usr/local/Ascend/8.5.0/compiler/bishengir/bin:$PATH

# Memory allocation
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# Stream configuration
export STREAMS_PER_DEVICE=32

# Network configuration
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
```

### SGLang-Specific Environment Variables

```bash
# MLA optimization
export SGLANG_NPU_USE_MLAPO=1

# FlashInfer NZ format
export SGLANG_USE_FIA_NZ=1

# Speculative decoding
export SGLANG_ENABLE_SPEC_V2=1

# Overlap optimization
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

# INT8 quantization
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1

# MoE NZ format
export ENABLE_MOE_NZ=1
```

## Memory Considerations

### Memory Allocation Strategy

1. **Weight Memory**: Model weights loaded at startup
2. **KV Cache Memory**: Allocated based on `mem_fraction_static`
3. **Activation Memory**: Temporary buffers for computation

### Memory Formula

```
Available Memory = Total Memory * mem_fraction_static - Weight Memory
KV Cache Tokens = Available Memory / KV Cache per Token
```

### Memory Pressure Signs

- OOM errors during model loading
- Low max_total_tokens
- Frequent cache eviction

## Troubleshooting

### Common Issues

1. **NPU not detected**
   ```bash
   # Check driver
   cat /usr/local/Ascend/driver/version.info
   
   # Restart driver
   /usr/local/Ascend/driver/tools/upgrade-tool --device_index -1 --auto_restart
   ```

2. **HCCS link down**
   ```bash
   # Check HCCS status
   npu-smi info -t board
   ```

3. **Memory allocation failure**
   ```bash
   # Reduce mem_fraction_static
   # Enable quantization
   # Increase EP size for MoE models
   ```

4. **HCCL timeout**
   ```bash
   # Increase timeout
   export HCCL_CONNECT_TIMEOUT=7200
   export HCCL_EXEC_TIMEOUT=7200
   ```
