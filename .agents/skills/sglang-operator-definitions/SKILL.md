---
name: sglang-operator-definitions
description: 为 FlagGems-sglang 的 kernelgen-dev 分支查缺、编写或审查 KernelGen 算子 Definition JSON。适用于已有测试与 benchmark 的算子，以及按竞赛原名补充公开接口且不泄露隐藏用例的任务。单独开发算子实现或测试时无需使用。
---

# SGLang 算子 Definition

目标是让下游仅凭公开描述就知道如何调用算子、应计算什么、返回什么、会修改哪些输入。

## 1. 确定范围与差集

- 确认目标仓库和基线（通常为 flagos-ai/FlagGems-sglang 的 kernelgen-dev），记录目标及来源的实际 commit。先读目标的 definitions/README.md、同类 JSON 和可用的下游解析器。只要求盘点或 review 时保持只读。
- 现有套件补漏时，分别列出 tests、benchmark 中实际调用的算子名。文件名仅作线索，追到 get_candidate、override 的 op_name、注册表和调用处。排除公共设施，识别一个文件多算子、一个算子多 mark 的情况。分别报告两侧都有、仅一侧有、只有 Definition 的项。默认从两侧都有的算子补起，单侧缺失另列。
- 外部清单或竞赛模式以指定来源的公开名称为准，可独立于目标仓库的测试覆盖。逐字匹配，保留大小写、前导下划线及前后缀。语义相似或改名只作提示，不能抵消缺项。别直接用测试文件数量或 mark 数量做减法。
- 令 S 为去重后的目标清单，D 为现有 definitions/*.json 的文件名去掉 .json。核对 JSON name 与文件名。新增范围为 S − D。已有同名但签名冲突的单列，未经要求不覆盖。缺少来源证据的列为待确认。历史批次数量不作为目标。

## 2. 从调用处还原接口

逐个串起候选调用、显式 reference、实现或公开规范、正确性断言及 benchmark 的参数构造。外部算子可用其来源仓库完成核对。内部 kernel、测试辅助函数和候选对外签名可能不同。以实际需要注入的 callable 为边界，排除包装层单独处理的参数和返回转换。证据矛盾时指出具体分歧，继续处理其他项。

按目标仓库 v6.0 约定写 definitions/<原名>.json，描述沿用仓库英文风格。

- api_version 和 name 与目标约定一致。parameters 按真实顺序列出 name、kind、required。区分 keyword_only、位置参数、var_positional（`*args` 在协议中标记为 `required=true` 且无 default，调用时可传零个）、必传但允许 None、默认 null。可选项保留真实 default，type_hint 仅在有依据时填写。
- description 写清数学语义、符号维度和广播、布局与整除条件、dtype、累加精度和转换顺序。按需覆盖掩码、无效索引、有效前缀、未写入区域、量化下界与舍入、路由并列规则、可选输出及不支持输入的行为。区分实现限制与公开保证。
- outputs 按返回顺序给出逻辑名称。effects.mutates 指明会写入的输入，returns_alias_of 从返回名映射到参数名。返回视图可能没有写入，写缓冲区也可能返回 None。不要把 reference 为了断言而 clone 的结果当成候选分配新张量的证据。
- requires_triton_kernel 按目标的规划约定填写。核对同类文件。历史竞赛批次省略该字段，已有套件通常显式填写。不要一律设为 true，也不要把省略当成 false。

对照目标分支示例，按需读取。silu_and_mul 是新分配输出，ep_gather 写入并返回同一缓冲区，sglang_fl_mrotary_embedding 原地更新 q、k 且 outputs 为空，act_quant 有可选参数和多返回值。以当前源码为准。

## 3. 保护测试用例

公开接口允许符号维度（如 [..., 2*d] 到 [..., d]）、由实现或规范独立证明的数学常量、参数默认值及必要约束。对每个具体数值追问来源，若仅来自某个测试样本则删去。不能从样本反推只支持某个形状或 dtype。

不要在 JSON、提交说明、PR 描述或公开日志中带出隐藏 shape 组合、样例输入输出、随机种子、参数网格、用例 ID、测试容差、计时记录、私有路径或测试代码。不要为消除数字而删掉决定结果的算法常量。保密检查要人工逐条复核。

## 4. 验证与交付

在目标仓库根目录运行只读脚本，仅依赖 Python 3 标准库。可选的 --names 接收每行一个公开算子原名的文件或标准输入 -，缺项时返回非零，适合补齐前后对比。

```sh
python3 .agents/skills/sglang-operator-definitions/scripts/check.py definitions
printf '%s\n' silu_and_mul ep_gather | python3 .agents/skills/sglang-operator-definitions/scripts/check.py definitions --names -
```

脚本按本仓库公开 v6.0 文件约定检查字段白名单、签名、输出、别名和名称差集。present 按文件名统计，须同时确认 invalid 为零。脚本不检查描述或默认值中是否藏有用例，也不自动推导目标清单。分清基线已有问题与本次引入的问题。若可用，再用目标 KernelGen 解析器加载变更文件。逐项复核签名、语义、写入和别名，另做一次泄露检查。只改 Definition 时无需以跑硬件性能代替这些检查。

在干净的任务分支核对 git diff --check、已暂存和未跟踪文件，以及相对基线的完整变更。仅补定义时只交付指定 JSON，不顺手改测试、实现、tag、README 或 baseline。汇报基线、目标数、已覆盖、新增、待确认及实际执行的检查。仅在用户要求时推送或提 PR，目标通常为 kernelgen-dev，合并需单独授权。清理自己创建且已无用的临时产物。
