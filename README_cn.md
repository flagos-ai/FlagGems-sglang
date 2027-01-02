<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

[中文版|[English](./README.md)] [![basic ci](https://github.com/flagos-ai/FlagGems-sglang/actions/workflows/basic-ci.yml/badge.svg)](https://github.com/flagos-ai/FlagGems-sglang/actions/workflows/basic-ci.yml)

## 介绍

FlagGems-sglang 是 [FlagOS](https://flagos.io/) 的一部分。
FlagGems-sglang是一个面向多种芯片后端的高性能算子库，它提供了常见sglang算子的高性能实现，支持多种常见模型的高性能推理及部署。

FlagGems-sglang 是一个使用 OpenAI 推出的[Triton 编程语言](https://github.com/openai/triton)实现的高性能深度学习算子库，

## 特性

- 算子已经过深度性能调优
- Triton kernel 调用优化
- 灵活的多后端支持机制
- 支持常见sglang算子（如 flashinfer 相关算子等）

## 快速安装

### 安装依赖

```shell
pip install -U scikit-build-core>=0.11 pybind11 ninja cmake
```
### 安装FlagGems-sglang
```shell
git clone https://github.com/flagos-ai/FlagGems-sglang.git
cd FlagGems-sglang
pip install  .
```

## 使用示例

```python
import torch
import flaggems_sglang

# 创建张量
x = torch.randn(1024, device='cuda')

# 应用 ReLU 激活函数
y = flaggems_sglang.relu(x)
```

## Tests 与 Benchmark 快速使用

各硬件平台的算子性能数据见仓库根目录的[`FlagGems-sglang-performance.md`](./FlagGems-sglang-performance.md)（英文）。

下面命令可用于安装后的快速检查。

### 运行 tests

```shell
cd /workspace/FlagGems-sglang
pytest -q tests --collect-only
pytest -q tests/test_silu_and_mul.py --quick
```

### 运行 benchmark

```shell
cd /workspace/FlagGems-sglang
pytest -q benchmark --collect-only
pytest -q benchmark/test_silu_and_mul.py --level core --iter 1 --warmup 1
```

安装的 wheel 也会安装测试和 benchmark 的共享支撑模块，分别位于
`flaggems_sglang_tests` 和 `flaggems_sglang_benchmark`。算子测试文件
（`tests/test_*.py` 和 `benchmark/test_*.py`）不会打进 wheel，请在源码目录
中使用上面的命令运行。

### 跨机性能对比

使用 [FlagOS optest](https://github.com/flagos-ai/optest) 在 H800 采集
SGLang 原生基线，并在目标芯片调度 benchmark。支持的算子、
采集命令及报告验收口径见 [`baseline/`](baseline/README.md)。

### 说明

- 大多数 tests/benchmark 需要 CUDA GPU 环境。
- 建议先执行 `--collect-only`，快速确认导入与用例发现是否正常。


本项目采用 [Apache (Version 2.0) License](./LICENSE) 授权许可。
