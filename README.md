# Triton LLM Inference

从零使用 Triton 实现 LLM 推理核心算子，包括 Softmax、Matmul 和 FlashAttention V2，并与 PyTorch 实现进行正确性和性能对比。

> 本仓库按 [`triton-two-week-plan.md`](triton-two-week-plan.md) 持续建设。未实测的性能数据不会提前填写。

## Progress

- [ ] Softmax
- [ ] Matmul
- [ ] Matmul optimization
- [ ] MLP
- [ ] FlashAttention V1
- [ ] FlashAttention V2
- [ ] PagedAttention / vLLM architecture notes
- [ ] Benchmarks and plots
- [ ] Technical article

## Structure

```text
kernels/
├── softmax/
├── matmul/
├── flash_attention_v1/
└── flash_attention_v2/
benchmarks/
├── results/
└── plots/
notes/
└── flash_attention_notes.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Each kernel directory contains its implementation, benchmark entry point, and notes about the algorithm and its differences from PyTorch or an official implementation.

## Hardware

- Local development and correctness checks: NVIDIA GTX 1070
- Final benchmark target: RTX 3090 or A100 cloud GPU

Benchmark results will always state GPU model, dtype, tensor shapes, and relevant software versions.

