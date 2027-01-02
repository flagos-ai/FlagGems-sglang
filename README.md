[English|[中文版](./README_cn.md)] [![basic ci](https://github.com/flagos-ai/FlagGems-sglang/actions/workflows/basic-ci.yml/badge.svg)](https://github.com/flagos-ai/FlagGems-sglang/actions/workflows/basic-ci.yml)

## Introduction

FlagGems-sglang is part of [FlagOS](https://flagos.io/).
FlagGems-sglang is a high-performance operator library designed for multiple hardware backends. It provides optimized implementations of common SGLang operators and supports high-performance inference and deployment for a variety of widely used models.

FlagGems-sglang is a high-performance deep learning operator library implemented using the [Triton programming language](https://github.com/openai/triton) launched by OpenAI.

## Features

- Operators have undergone deep performance tuning
- Triton kernel call optimization
- Flexible multi-backend support mechanism
- Support for common sglang operators (flashinfer-related operators, etc.)

## Quick Installation
### Install Dependencies
```shell
pip install -U scikit-build-core>=0.11 pybind11 ninja cmake
```
### Install FlagGems-sglang
```shell
git clone https://github.com/flagos-ai/FlagGems-sglang.git
cd FlagGems-sglang
pip install  .
```

## Usage Example

```python
import torch
import flaggems_sglang

# Create a tensor
x = torch.randn(1024, device='cuda')

# Apply ReLU activation
y = flaggems_sglang.relu(x)
```

## Tests and Benchmark Quick Start

The following commands can be used for quick validation after installation.

### Run tests

```shell
cd /workspace/FlagGems-sglang
pytest -q tests --collect-only
pytest -q tests/test_silu_and_mul.py --quick
```

### Run benchmark

```shell
cd /workspace/FlagGems-sglang
pytest -q benchmark --collect-only
pytest -q benchmark/test_silu_and_mul.py --level core --iter 1 --warmup 1
```

The wheel also installs the shared suite harness as `flaggems_sglang_tests`
and `flaggems_sglang_benchmark`. Operator test files (`tests/test_*.py` and
`benchmark/test_*.py`) are not included in the wheel; run them from the
source checkout with the commands above.

### Cross-machine performance

See [`FlagGems-sglang-performance.md`](./FlagGems-sglang-performance.md) in the repository root for operator benchmark results.

Use [FlagOS optest](https://github.com/flagos-ai/optest) for H800 native
baseline collection and target-device benchmark scheduling. See
[`baseline/`](baseline/README.md) for the supported workloads,
collection commands, and how to check which baseline the report used.

### Notes

- Most tests/benchmarks require a CUDA-capable GPU runtime.
- `--collect-only` is recommended first to quickly check import and discovery.
- All operator benchmarks support tensor-free case listing and exact replay;
  see [the case API guide](docs/benchmark_case_api.md).

This project is licensed under the [Apache (version 2.0) License](./LICENSE).
