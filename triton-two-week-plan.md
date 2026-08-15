# Triton 两周学习计划 + GitHub 作品集仓库结构

> 目标：两周后能独立讲清楚 PagedAttention + FlashAttention V2 的完整原理，并产出一个可展示的 GitHub 仓库。

---

## 一、两周学习计划

### 总目标
- 扎实掌握 Triton 基础算子实现
- 精通 FlashAttention V2 原理与实现
- 理解 vLLM 整体架构（作为补充认知，不深挖代码）
- 产出一个带性能对比数据的 GitHub 仓库 + 一篇技术笔记

### 第一周：基础地基

| 天数 | 内容 | 每日产出 |
|---|---|---|
| Day 1-2 | 第0、1课：Triton 自制推理框架总览 + Triton 基础（从 CUDA 到 Triton） | 理解 Triton 编程模型与 CUDA 的本质区别；补一点 GPU 并行执行模型基础（grid/block/thread、显存层级） |
| Day 3 | 第2课：Softmax 算子入门 | 独立写出一个 Softmax kernel，不看课程代码 |
| Day 4-5 | 第3、4课：Matmul 算子实现 + 优化 | 写出 Matmul kernel，做一次性能对比（不同 block size 下的吞吐量），截图存档 |
| Day 6 | 第6课：MLP 算子复现 | 跑通 MLP 算子，写 200 字笔记记录与 PyTorch 原生实现的差异 |
| Day 7 | 缓冲日 | 补前 6 天没做完的部分，或预习 FlashAttention 原理 |

### 第二周：核心攻坚

| 天数 | 内容 | 每日产出 |
|---|---|---|
| Day 8-9 | 第7课：FlashAttention（V1）实现 | 跑通 FlashAttention V1，画一张图解释 tiling 和 online softmax 原理 |
| Day 10-11 | 第8课：FlashAttention V2（核心目标，精做） | 对比 V1/V2 性能差异，实测不同序列长度下的延迟对比数据（本地 1070 调试 + 云端 3090/A100 跑 benchmark） |
| Day 12 | vLLM 课第 5、7 课：PagedAttention 原理 + vLLM 架构总览 | 画一张 vLLM 请求处理完整流程图（接收请求→调度→显存分配→推理→返回 token），能讲清楚 PagedAttention 核心思想 |
| Day 13 | 整理输出：代码传 GitHub，写 README | 完整仓库：Softmax / Matmul / FlashAttention V2 三个 kernel + 性能对比图表 |
| Day 14 | 写技术笔记/博客（1000-1500 字） | 主题参考：「从零实现 FlashAttention V2：我用 Triton 复现了什么，学到了什么」 |

### 三条硬性原则
1. 每天结束前留 15 分钟写一句话总结（哪怕是"今天卡在哪，明天继续"）
2. Day 7 和 Day 12 是刻意留的缓冲日，进度超前可提前碰第9课（FlashDecoding），落后就用来补，不要牺牲 Day 10-11 的核心目标
3. GQA、多模态、权重加载、vLLM 分布式推理/量化等内容本轮不排，两周后视求职进展再补

### 硬件说明
- GTX 1070（Pascal，compute capability 6.1）：可正常跑 Triton 基础算子（第一周全部内容），也可用于手写 FlashAttention kernel 的开发调试
- 官方 flash-attn 库要求 compute capability ≥ 7.5（V1）/ ≥ 8.0（V2），1070 不支持，但**自己用 Triton 手写的 kernel 不依赖官方库，理论上可以在 1070 跑通、验证正确性**
- 建议 Day 10-11 阶段租用云 GPU（Vast.ai 上 RTX 3090，约 0.15-0.35 美元/小时）跑最终 benchmark，几美元即可拿到有说服力的性能对比数据

---

## 二、GitHub 仓库结构

```
triton-llm-inference/
├── README.md                      # 项目门面，见下方要点
├── kernels/
│   ├── softmax/
│   │   ├── softmax.py
│   │   ├── benchmark.py
│   │   └── README.md
│   ├── matmul/
│   │   ├── matmul.py
│   │   ├── matmul_optimized.py
│   │   ├── benchmark.py
│   │   └── README.md
│   ├── flash_attention_v1/
│   │   ├── flash_attn.py
│   │   ├── benchmark.py
│   │   └── README.md
│   └── flash_attention_v2/
│       ├── flash_attn_v2.py
│       ├── benchmark.py
│       └── README.md
├── benchmarks/
│   ├── results/                   # 原始性能数据（CSV/JSON）
│   └── plots/                     # 性能对比图表（PNG）
├── notes/
│   └── flash_attention_notes.md   # 技术笔记/博客草稿
├── requirements.txt
└── .gitignore
```

### 根目录 README.md 应包含

1. 一句话项目总结（如："从零用 Triton 实现 LLM 推理核心算子，包括 FlashAttention V2，并与 PyTorch 原生实现做性能对比"）
2. 技术栈标签：Triton / CUDA / PyTorch
3. 已实现算子清单（打勾列表）
4. 性能对比结果（表格或图表，直接嵌入 README）
5. 学习心得/踩坑记录（具体细节，比如内存合并访问对性能的实际影响）
6. 运行方式（安装 + 运行命令）
7. 诚实标注测试硬件环境（本地 GTX 1070 开发调试 + 云端 RTX 3090/A100 跑 benchmark）

### 每个 kernel 子目录 README 固定格式

- 这个算子解决什么问题
- 核心原理（配一张手绘/白板示意图即可）
- 性能数据对比图
- 与 PyTorch / 官方实现的差异说明

### Commit 建议
- 按学习节奏真实提交，不要一次性 commit 全部代码
- commit message 具体化，如 "实现 FlashAttention V2 forward pass，序列长度 2048 下延迟降低 35%"
- 保留踩坑记录（如 shared memory 超限报错的调试过程），面试时是很好的谈资

### 仓库命名建议
用作品集感更强的名字，如 `triton-llm-inference` 或 `flash-attention-from-scratch`，避免 `triton-learning` 这类一看就是笔记性质的命名。
