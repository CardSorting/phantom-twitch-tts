# Flash Attention 2 Implementation & Technical Fix

This document explains the implementation of Flash Attention 2 for the Phantom TTS service and the comprehensive fix applied to stabilize the Modal environment.

## Flash Attention 2 Overview
- **Repository**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- **Purpose**: Optimized attention mechanism that significantly reduces memory footprint and increases inference speed for Transformer models.

## The Problem: The "Infinite Hang" & Mismatched ABI
During initial deployment on Modal, two critical issues were encountered:
1. **Compilation Hang**: Building from source (`pip install flash-attn`) triggered an exhaustive compilation process that lasted over 2 hours on A10G builders, often resulting in OOM (Out Of Memory) or timeout.
2. **ABI/Symbol Error**: Even when builds succeeded, runtime errors like `undefined symbol: _ZN3c104cuda29c10_cuda_check_implementation...` appeared due to `torch` version drift.

## The Dedicated Fix

The current implementation in [modal_app.py](file:///Users/bozoegg/Desktop/phantom-twitch-tts/modal_app.py) solves this through a multi-layered approach:

### 1. Pre-compiled Wheel Bypass
Instead of letting `pip` initiate a complex build-from-source, we manually provide the direct wheel URL that matches our specific environment (Python 3.11, PyTorch 2.4.0, CUDA 12.3):
```python
.pip_install("https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl")
```

### 2. Strict Version Pinning (Anti-Drift)
Dependencies like `qwen-tts` and `transformers` often attempt to install the "latest" `torch`. On Modal, this was silently upgrading our environment to `2.10.0+cu128`, which is ABI-incompatible with standard `flash-attn` wheels.
- **Fix**: We pin `torch==2.4.0` in the *initial* build step and **re-pin** it in the final dependency step to ensure no drift occurs.

### 3. Build-Time Dependency Injection
Disabling "build isolation" is often required for CUDA extensions to see the host's `torch`. This requires us to manually provide the build tools that `pip` usually handles behind the scenes:
- Added `ninja` (parallelize build)
- Added `packaging` (setup.py requirement)
- Added `wheel` (metadata requirement)

## Verification
The fix is verified by the following log entry during runtime:
```json
{"message": "model_loaded", "method": "flash_attention_2", "latency": 5.41}
```
This confirms that the `ImportError` fallback was avoided and the optimized CUDA kernels are active.
