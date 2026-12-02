# 论文精读系列（按主题细分）

全部 175 篇按主题分成 **7 个大类、22 个系列**；每个系列内部按首次公开日期从早到晚排列，已做成全套的论文留在各自位置上。

## 规则

- **归属唯一**：每篇编号论文只属于一个主系列，计数不重复；与别的系列也相关时，在那边列为“相关”。
- **排序**：按首次公开日期，同日按编号。日期取 arXiv v1；不在 arXiv 的取正式公开时间，只核实到月份的写到月。
- **编号**：沿用导读编号（`00`—`174`），只作标识。新增论文取下一个编号，按日期插入所属系列即可。
- **★**：LLM 主线论文，共 70 篇，时间有限时优先。
- **状态**：✅ 全套 = PDF、原理导读、方法图解、故事版都已入库；📄 仅导读；⬜ 未开始。
- **全套目录**：`NN_名称_年份/`，内含论文 PDF、`NN_名称_年份_原理.md`、`名称_年份_storytelling.html`、`illustrated/`。公众号文件目前未入库。
- **两种“推理”**：`S08` 指 Inference，即部署时怎样跑得快；`S12` 指 Reasoning，即模型怎样一步步思考。

## 总览

| 系列 | 主题 | 篇数 | ✅ | 📄 | ⬜ |
|---|---|---:|---:|---:|---:|
| **一、基础篇** | | | | | |
| S01 | 语言模型主线 | 12 | 6 | 6 | 0 |
| S02 | 基础架构 | 4 | 0 | 2 | 2 |
| **二、大模型训练篇** | | | | | |
| S03 | 规模规律与数据 | 7 | 0 | 3 | 4 |
| S04 | 训练系统与优化器 | 6 | 0 | 2 | 4 |
| S05 | MoE 混合专家 | 5 | 0 | 2 | 3 |
| S06 | 大模型技术报告 | 11 | 0 | 10 | 1 |
| **三、效率篇** | | | | | |
| S07 | 高效注意力与长上下文 | 10 | 0 | 4 | 6 |
| S08 | 推理加速与服务（Inference） | 7 | 0 | 1 | 6 |
| S09 | 量化 | 6 | 0 | 2 | 4 |
| **四、后训练篇** | | | | | |
| S10 | 参数高效微调 | 5 | 0 | 2 | 3 |
| S11 | 指令微调与对齐 | 10 | 0 | 5 | 5 |
| S12 | 思维推理（Reasoning） | 14 | 0 | 14 | 0 |
| **五、应用与评测篇** | | | | | |
| S13 | 检索增强（RAG） | 9 | 0 | 6 | 3 |
| S14 | Agent 与代码 | 9 | 0 | 7 | 2 |
| S15 | 评测 | 6 | 0 | 3 | 3 |
| S16 | 安全、可解释性与治理 | 7 | 0 | 3 | 4 |
| **六、多模态篇** | | | | | |
| S17 | 图像理解与视觉语言 | 9 | 0 | 3 | 6 |
| S18 | 图像生成 | 13 | 0 | 2 | 11 |
| S19 | 视频理解与生成 | 13 | 0 | 0 | 13 |
| S20 | 语音与音频 | 6 | 0 | 1 | 5 |
| **七、广义 AI 篇** | | | | | |
| S21 | 强化学习与决策 | 3 | 0 | 3 | 0 |
| S22 | 科学与形式证明 | 3 | 0 | 3 | 0 |
| **合计** | | **175** | **6** | **84** | **85** |

## 一、基础篇

### S01 语言模型主线

从 Transformer 到 GPT-4：预训练范式怎样确立，又怎样走到会听指令；GPT 系列（GPT-1 / 2 / 3、InstructGPT、GPT-4）都在这里。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-06-12 | 00 | ★ [Transformer](00_Transformer_2017/00_Transformer_2017_原理.md) | 统一骨架 | ✅ 全套 |
| 2018-01-18 | 31 | [ULMFiT](31_ULMFiT_2018/31_ULMFiT_2018_原理.md) | 通用语言模型微调 | ✅ 全套 |
| 2018-02-15 | 32 | [ELMo](32_ELMo_2018_原理.md) | 上下文词表示 | 📄 仅导读 |
| 2018-06 | 02 | ★ [GPT-1](02_GPT_2018/02_GPT_2018_原理.md) | 生成式预训练 | ✅ 全套 |
| 2018-10-11 | 01 | ★ [BERT](01_BERT_2018_原理.md) | 双向预训练 | 📄 仅导读 |
| 2019-02 | 03 | ★ [GPT-2](03_GPT2_2019/03_GPT2_2019_原理.md) | zero-shot 提示 | ✅ 全套 |
| 2019-07-26 | 33 | [RoBERTa](33_RoBERTa_2019_原理.md) | 充分训练的 BERT | 📄 仅导读 |
| 2019-10-23 | 04 | ★ [T5](04_T5_2020_原理.md) | 统一任务格式 | 📄 仅导读 |
| 2019-10-29 | 34 | [BART](34_BART_2019_原理.md) | 去噪预训练 | 📄 仅导读 |
| 2020-05-28 | 05 | ★ [GPT-3](05_GPT3_2020/05_GPT3_2020_原理.md) | 上下文学习 | ✅ 全套 |
| 2022-03-04 | 10 | ★ [InstructGPT](10_InstructGPT_2022/10_InstructGPT_2022_原理.md) | SFT + RM + PPO | ✅ 全套 |
| 2023-03-15 | 56 | ★ [GPT-4 Technical Report](56_GPT4_2023_原理.md) | 闭源前沿标杆 | 📄 仅导读 |

相关：[RLHF](https://arxiv.org/abs/1706.03741)（S11）、[PPO](https://arxiv.org/abs/1707.06347)（S11）、[Learning to Summarize from Human Feedback](51_Learning_to_Summarize_from_Human_Feedback_2020_原理.md)（S11）、[Codex / HumanEval](52_Codex_HumanEval_2021_原理.md)（S14）

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 00 | [Transformer](00_Transformer_2017/00_Transformer_2017_原理.md) | [故事版](00_Transformer_2017/Transformer_2017_storytelling.html) | [图解](00_Transformer_2017/illustrated/transformer-illustrated.md) |
| 02 | [GPT-1](02_GPT_2018/02_GPT_2018_原理.md) | [故事版](02_GPT_2018/GPT_2018_storytelling.html) | [图解](02_GPT_2018/illustrated/gpt1-illustrated.md) |
| 03 | [GPT-2](03_GPT2_2019/03_GPT2_2019_原理.md) | [故事版](03_GPT2_2019/GPT2_2019_storytelling.html) | [图解](03_GPT2_2019/illustrated/gpt2-illustrated.md) |
| 05 | [GPT-3](05_GPT3_2020/05_GPT3_2020_原理.md) | [故事版](05_GPT3_2020/GPT3_2020_storytelling.html) | [图解](05_GPT3_2020/illustrated/gpt3-illustrated.md) |
| 10 | [InstructGPT](10_InstructGPT_2022/10_InstructGPT_2022_原理.md) | [故事版](10_InstructGPT_2022/InstructGPT_2022_storytelling.html) | [图解](10_InstructGPT_2022/illustrated/instructgpt-illustrated.md) |
| 31 | [ULMFiT](31_ULMFiT_2018/31_ULMFiT_2018_原理.md) | [故事版](31_ULMFiT_2018/ULMFiT_2018_storytelling.html) | [图解](31_ULMFiT_2018/illustrated/ulmfit-illustrated.md) |

GPT 这条线只剩 GPT-4 没有做成全套；该技术报告对架构、数据和训练细节披露有限。

### S02 基础架构

Transformer 的零件：归一化、前馈、位置编码，以及替代路线。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-02-12 | 98 | ★ [Pre-LN 分析](https://arxiv.org/abs/2002.04745) | Pre-LN 为什么好训 | ⬜ 未开始 |
| 2020-02-12 | 99 | ★ [GLU Variants](https://arxiv.org/abs/2002.05202) | SwiGLU 出处 | ⬜ 未开始 |
| 2021-04-20 | 09 | ★ [RoFormer / RoPE](09_RoFormer_RoPE_2021_原理.md) | 旋转位置编码 | 📄 仅导读 |
| 2023-12-01 | 29 | ★ [Mamba](29_Mamba_2023_原理.md) | 状态空间路线 | 📄 仅导读 |

相关：[Transformer](00_Transformer_2017/00_Transformer_2017_原理.md)（S01）

**前置论文（选读，不编号）**：早于 Transformer，优先 `BPE` 和 `Knowledge Distillation`。

| 首次公开 | 论文 | 用途 |
|:---:|---|---|
| 2013-01-16 | [word2vec](https://arxiv.org/abs/1301.3781) | 静态词向量；对照 ELMo 读 |
| 2014-09-01 | [Bahdanau Attention](https://arxiv.org/abs/1409.0473) | 注意力的来源，Transformer 的直接前身 |
| 2014-09-10 | [Seq2Seq](https://arxiv.org/abs/1409.3215) | 编码器—解码器范式 |
| 2014-12-22 | [Adam](https://arxiv.org/abs/1412.6980) | 多数大模型训练所用优化器的基础 |
| 2015-03-09 | [Knowledge Distillation](https://arxiv.org/abs/1503.02531) | 现代蒸馏思想的来源，R1、Qwen3、Gemma 3 的前置 |
| 2015-08-31 | [BPE](https://arxiv.org/abs/1508.07909) | GPT 系列分词的基础 |
| 2016-07-21 | [LayerNorm](https://arxiv.org/abs/1607.06450) | Transformer 的标准组件；接 98 号 |

## 二、大模型训练篇

### S03 规模规律与数据

模型该多大、数据该多少、该怎么洗。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-01-23 | 06 | ★ [Scaling Laws](06_Scaling_Laws_2020_原理.md) | 规模可预测 | 📄 仅导读 |
| 2020-12-31 | 37 | [The Pile](37_The_Pile_2020_原理.md) | 开放预训练语料 | 📄 仅导读 |
| 2022-03-29 | 12 | ★ [Chinchilla](12_Chinchilla_2022_原理.md) | 参数与数据配比 | 📄 仅导读 |
| 2022-06-15 | 102 | ★ [Emergent Abilities](https://arxiv.org/abs/2206.07682) | 涌现之说 | ⬜ 未开始 |
| 2023-04-28 | 108 | ★ [Mirage](https://arxiv.org/abs/2304.15004) | 涌现的反方 | ⬜ 未开始 |
| 2023-06-20 | 110 | [phi-1](https://arxiv.org/abs/2306.11644) | 教科书级数据 | ⬜ 未开始 |
| 2024-06-25 | 117 | ★ [FineWeb](https://arxiv.org/abs/2406.17557) | 网页数据清洗 | ⬜ 未开始 |

### S04 训练系统与优化器

一张卡放不下时怎么训。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-10-10 | 124 | [Mixed Precision Training](https://arxiv.org/abs/1710.03740) | 半精度训练 | ⬜ 未开始 |
| 2018-11-16 | 126 | [GPipe](https://arxiv.org/abs/1811.06965) | 流水线并行 | ⬜ 未开始 |
| 2019-09-17 | 40 | ★ [Megatron-LM](40_Megatron_LM_2019_原理.md) | 张量并行 | 📄 仅导读 |
| 2019-10-04 | 41 | ★ [ZeRO](41_ZeRO_2019_原理.md) | 状态分片 | 📄 仅导读 |
| 2023-04-21 | 153 | [PyTorch FSDP](https://arxiv.org/abs/2304.11277) | 全分片数据并行 | ⬜ 未开始 |
| 2025-02-24 | 120 | ★ [Moonlight / Muon](https://arxiv.org/abs/2502.16982) | Muon 优化器 | ⬜ 未开始 |

### S05 MoE 混合专家

参数很多，每次只激活一部分。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-01-23 | 91 | ★ [Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538) | 稀疏激活的起点 | ⬜ 未开始 |
| 2020-06-30 | 100 | ★ [GShard](https://arxiv.org/abs/2006.16668) | MoE 遇上 Transformer | ⬜ 未开始 |
| 2021-01-11 | 16 | ★ [Switch Transformer](16_Switch_Transformer_2021_原理.md) | 简化 MoE 路由 | 📄 仅导读 |
| 2024-01-08 | 27 | ★ [Mixtral](27_Mixtral_2024_原理.md) | 开放 MoE | 📄 仅导读 |
| 2024-01-11 | 113 | ★ [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | 细粒度专家 | ⬜ 未开始 |

相关：[DeepSeek-V2](49_DeepSeek_V2_2024_原理.md)（S06）、[DeepSeek-V3](50_DeepSeek_V3_2024_原理.md)（S06）、[Kimi K2](https://arxiv.org/abs/2507.20534)（S06）

### S06 大模型技术报告

把前面的零件组装成完整模型。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-04-05 | 13 | ★ [PaLM](13_PaLM_2022_原理.md) | 超大规模训练 | 📄 仅导读 |
| 2023-02-27 | 15 | ★ [LLaMA](15_LLaMA_2023_原理.md) | 开放基础模型 | 📄 仅导读 |
| 2023-10-10 | 48 | ★ [Mistral 7B](48_Mistral_7B_2023_原理.md) | 小模型工程设计 | 📄 仅导读 |
| 2023-12-19 | 28 | [Gemini](28_Gemini_2023_原理.md) | 原生多模态 | 📄 仅导读 |
| 2024-02-01 | 39 | [OLMo](39_OLMo_2024_原理.md) | 全开放语言模型 | 📄 仅导读 |
| 2024-05-07 | 49 | ★ [DeepSeek-V2](49_DeepSeek_V2_2024_原理.md) | MLA + MoE | 📄 仅导读 |
| 2024-07-31 | 59 | ★ [The Llama 3 Herd of Models](59_Llama3_2024_原理.md) | 开放模型全流程 | 📄 仅导读 |
| 2024-12-27 | 50 | ★ [DeepSeek-V3](50_DeepSeek_V3_2024_原理.md) | 低成本超大 MoE | 📄 仅导读 |
| 2025-03-25 | 87 | [Gemma 3](87_Gemma_3_2025_原理.md) | 轻量多模态开放模型 | 📄 仅导读 |
| 2025-05-14 | 62 | ★ [Qwen3](62_Qwen3_2025_原理.md) | 混合思考 | 📄 仅导读 |
| 2025-07-28 | 121 | ★ [Kimi K2](https://arxiv.org/abs/2507.20534) | 面向 Agent 的开放 MoE | ⬜ 未开始 |

相关：[GPT-3](05_GPT3_2020/05_GPT3_2020_原理.md)（S01）、[GPT-4 Technical Report](56_GPT4_2023_原理.md)（S01）、[Mixtral](27_Mixtral_2024_原理.md)（S05）

## 三、效率篇

### S07 高效注意力与长上下文

KV cache、注意力核与更长的窗口。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2019-01-09 | 127 | [Transformer-XL](https://arxiv.org/abs/1901.02860) | 跨段记忆 | ⬜ 未开始 |
| 2019-11-06 | 94 | ★ [Multi-Query Attention](https://arxiv.org/abs/1911.02150) | KV cache 压缩起点 | ⬜ 未开始 |
| 2021-08-27 | 136 | [ALiBi](https://arxiv.org/abs/2108.12409) | 线性位置偏置 | ⬜ 未开始 |
| 2022-05-27 | 14 | ★ [FlashAttention](14_FlashAttention_2022_原理.md) | IO 感知注意力 | 📄 仅导读 |
| 2023-05-22 | 44 | ★ [GQA](44_GQA_2023_原理.md) | 分组共享 K/V | 📄 仅导读 |
| 2023-07-06 | 69 | [Lost in the Middle](69_Lost_in_the_Middle_2023_原理.md) | 长上下文用不好中间 | 📄 仅导读 |
| 2023-07-17 | 46 | [FlashAttention-2](46_FlashAttention2_2023_原理.md) | 更快的注意力核 | 📄 仅导读 |
| 2023-08-31 | 111 | ★ [YaRN](https://arxiv.org/abs/2309.00071) | 扩展上下文 | ⬜ 未开始 |
| 2023-10-03 | 155 | [Ring Attention](https://arxiv.org/abs/2310.01889) | 跨设备环形注意力 | ⬜ 未开始 |
| 2025-02-16 | 119 | ★ [NSA](https://arxiv.org/abs/2502.11089) | 原生稀疏注意力 | ⬜ 未开始 |

相关：[RoFormer / RoPE](09_RoFormer_RoPE_2021_原理.md)（S02）、[DeepSeek-V2](49_DeepSeek_V2_2024_原理.md)（S06）

### S08 推理加速与服务（Inference）

同一个模型，怎样更快、更省地提供服务。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-07 | 103 | ★ [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) | 连续批处理 | ⬜ 未开始 |
| 2022-11-30 | 43 | ★ [Speculative Decoding](43_Speculative_Decoding_2022_原理.md) | 草稿 + 验证 | 📄 仅导读 |
| 2023-09-12 | 47 | ★ [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) | KV 分页 | ⬜ 未开始 |
| 2023-12-12 | 159 | [SGLang](https://arxiv.org/abs/2312.07104) | 前缀复用与结构化生成 | ⬜ 未开始 |
| 2024-01-18 | 161 | [DistServe](https://arxiv.org/abs/2401.09670) | prefill / decode 分离 | ⬜ 未开始 |
| 2024-01-19 | 114 | [Medusa](https://arxiv.org/abs/2401.10774) | 多头并行解码 | ⬜ 未开始 |
| 2024-01-26 | 115 | [EAGLE](https://arxiv.org/abs/2401.15077) | 特征级草稿 | ⬜ 未开始 |

相关：[Multi-Query Attention](https://arxiv.org/abs/1911.02150)（S07）、[GQA](44_GQA_2023_原理.md)（S07）、[FlashAttention](14_FlashAttention_2022_原理.md)（S07）

### S09 量化

用更少的比特存权重、激活与 KV。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-08-15 | 144 | [LLM.int8()](https://arxiv.org/abs/2208.07339) | 8-bit 推理与离群特征 | ⬜ 未开始 |
| 2022-10-31 | 42 | ★ [GPTQ](42_GPTQ_2022_原理.md) | 权重量化 | 📄 仅导读 |
| 2022-11-18 | 105 | [SmoothQuant](https://arxiv.org/abs/2211.10438) | 激活量化 | ⬜ 未开始 |
| 2023-06-01 | 45 | [AWQ](45_AWQ_2023_原理.md) | 激活感知权重量化 | 📄 仅导读 |
| 2024-02-05 | 162 | [KIVI](https://arxiv.org/abs/2402.02750) | KV cache 2-bit 量化 | ⬜ 未开始 |
| 2024-02-27 | 165 | [BitNet b1.58](https://arxiv.org/abs/2402.17764) | 三值权重 | ⬜ 未开始 |

相关：[QLoRA](24_QLoRA_2023_原理.md)（S10）

## 四、后训练篇

### S10 参数高效微调

只训练很小一部分参数。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2019-02-02 | 128 | [Adapter](https://arxiv.org/abs/1902.00751) | 插入小模块 | ⬜ 未开始 |
| 2021-01-01 | 132 | [Prefix-Tuning](https://arxiv.org/abs/2101.00190) | 学习连续前缀 | ⬜ 未开始 |
| 2021-06-17 | 17 | ★ [LoRA](17_LoRA_2022_原理.md) | 低秩微调 | 📄 仅导读 |
| 2023-05-23 | 24 | ★ [QLoRA](24_QLoRA_2023_原理.md) | 量化微调 | 📄 仅导读 |
| 2024-02-14 | 163 | [DoRA](https://arxiv.org/abs/2402.09353) | 方向与幅度分解 | ⬜ 未开始 |

### S11 指令微调与对齐

从会续写到会听指令。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-06-12 | 92 | ★ [RLHF](https://arxiv.org/abs/1706.03741) | 从人的比较中学奖励 | ⬜ 未开始 |
| 2017-07-20 | 93 | ★ [PPO](https://arxiv.org/abs/1707.06347) | RLHF 的优化算法 | ⬜ 未开始 |
| 2020-09-02 | 51 | ★ [Learning to Summarize from Human Feedback](51_Learning_to_Summarize_from_Human_Feedback_2020_原理.md) | RLHF 用于语言模型 | 📄 仅导读 |
| 2021-09-03 | 08 | ★ [FLAN](08_FLAN_2021_原理.md) | 指令微调 | 📄 仅导读 |
| 2022-10-19 | 104 | ★ [Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) | 奖励过度优化 | ⬜ 未开始 |
| 2022-12-15 | 19 | ★ [Constitutional AI](19_Constitutional_AI_2023_原理.md) | AI 反馈 | 📄 仅导读 |
| 2022-12-20 | 22 | [Self-Instruct](22_Self_Instruct_2023_原理.md) | 自生成指令 | 📄 仅导读 |
| 2023-05-18 | 109 | [LIMA](https://arxiv.org/abs/2305.11206) | 少而精的数据 | ⬜ 未开始 |
| 2023-05-29 | 23 | ★ [DPO](23_DPO_2023_原理.md) | 不用 RM 的偏好优化 | 📄 仅导读 |
| 2024-11-22 | 118 | ★ [Tülu 3](https://arxiv.org/abs/2411.15124) | 开放后训练配方 | ⬜ 未开始 |

相关：[InstructGPT](10_InstructGPT_2022/10_InstructGPT_2022_原理.md)（S01）、[Instruction Hierarchy](https://arxiv.org/abs/2404.13208)（S16）

### S12 思维推理（Reasoning）

从思维链到强化学习推理模型。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-10-27 | 53 | ★ [Training Verifiers](53_Training_Verifiers_2021_原理.md) | 验证器与采样 | 📄 仅导读 |
| 2022-01-28 | 11 | ★ [Chain-of-Thought](11_Chain_of_Thought_2022_原理.md) | 思维链 | 📄 仅导读 |
| 2022-03-21 | 18 | ★ [Self-Consistency](18_Self_Consistency_2022_原理.md) | 多路径投票 | 📄 仅导读 |
| 2022-03-28 | 55 | [STaR](55_STaR_2022_原理.md) | 推理自举 | 📄 仅导读 |
| 2023-05-17 | 26 | [Tree of Thoughts](26_Tree_of_Thoughts_2023_原理.md) | 搜索多条思路 | 📄 仅导读 |
| 2023-05-31 | 25 | ★ [Let's Verify Step by Step](25_Lets_Verify_Step_by_Step_2023_原理.md) | 过程监督 | 📄 仅导读 |
| 2024-02-05 | 57 | ★ [DeepSeekMath](57_DeepSeekMath_2024_原理.md) | GRPO 首次提出 | 📄 仅导读 |
| 2024-08-06 | 58 | ★ [Scaling LLM Test-Time Compute Optimally](58_Scaling_Test_Time_Compute_2024_原理.md) | 推理时计算预算 | 📄 仅导读 |
| 2025-01-22 | 30 | ★ [DeepSeek-R1](30_DeepSeek_R1_2025_原理.md) | RL 训练推理模型 | 📄 仅导读 |
| 2025-01-22 | 60 | [Kimi k1.5](60_Kimi_k1.5_2025_原理.md) | 长 CoT 强化学习 | 📄 仅导读 |
| 2025-01-31 | 61 | ★ [s1](61_s1_2025_原理.md) | 少量数据 + 预算 | 📄 仅导读 |
| 2025-03-18 | 86 | ★ [DAPO](86_DAPO_2025_原理.md) | 开放推理 RL | 📄 仅导读 |
| 2025-04-18 | 88 | ★ [Limits of RLVR](88_Limits_of_RLVR_2025_原理.md) | RLVR 的反方 | 📄 仅导读 |
| 2025-05-06 | 90 | [Absolute Zero](90_Absolute_Zero_2025_原理.md) | 零数据自博弈 | 📄 仅导读 |

相关：[Qwen3](62_Qwen3_2025_原理.md)（S06）

## 五、应用与评测篇

### S13 检索增强（RAG）

让模型用上参数之外的知识。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2019-08-27 | 35 | [Sentence-BERT](35_Sentence_BERT_2019_原理.md) | 句向量 | 📄 仅导读 |
| 2020-02-10 | 129 | [REALM](https://arxiv.org/abs/2002.08909) | 检索进入预训练 | ⬜ 未开始 |
| 2020-04-10 | 36 | [DPR](36_DPR_2020_原理.md) | 稠密检索 | 📄 仅导读 |
| 2020-05-22 | 07 | ★ [RAG](07_RAG_2020_原理.md) | 检索增强 | 📄 仅导读 |
| 2021-12-08 | 137 | [RETRO](https://arxiv.org/abs/2112.04426) | 大规模语料检索 | ⬜ 未开始 |
| 2021-12-17 | 54 | [WebGPT](54_WebGPT_2021_原理.md) | 浏览与引用 | 📄 仅导读 |
| 2023-10-17 | 71 | [Self-RAG](71_Self_RAG_2023_原理.md) | 按需检索与自评 | 📄 仅导读 |
| 2024-04-24 | 167 | [GraphRAG](https://arxiv.org/abs/2404.16130) | 图结构摘要检索 | ⬜ 未开始 |
| 2025-03-12 | 85 | [Search-R1](85_Search-R1_2025_原理.md) | 搜索 + RL | 📄 仅导读 |

### S14 Agent 与代码

调用工具、与环境交互、写代码。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-07-07 | 52 | ★ [Codex / HumanEval](52_Codex_HumanEval_2021_原理.md) | 代码能力与 pass@k | 📄 仅导读 |
| 2022-10-06 | 21 | ★ [ReAct](21_ReAct_2023_原理.md) | 推理与行动交替 | 📄 仅导读 |
| 2023-02-09 | 20 | ★ [Toolformer](20_Toolformer_2023_原理.md) | 自学用工具 | 📄 仅导读 |
| 2023-03-20 | 65 | [Reflexion](65_Reflexion_2023_原理.md) | 语言化反思 | 📄 仅导读 |
| 2023-04-07 | 66 | [Generative Agents](66_Generative_Agents_2023_原理.md) | 记忆、反思与规划 | 📄 仅导读 |
| 2023-05-25 | 67 | [Voyager](67_Voyager_2023_原理.md) | 开放世界技能库 | 📄 仅导读 |
| 2023-07-25 | 154 | [WebArena](https://arxiv.org/abs/2307.13854) | 真实网页任务 | ⬜ 未开始 |
| 2023-10-10 | 70 | ★ [SWE-bench](70_SWE_bench_2023_原理.md) | 真实软件工程评测 | 📄 仅导读 |
| 2024-05-06 | 168 | [SWE-agent](https://arxiv.org/abs/2405.15793) | 代码 Agent 接口 | ⬜ 未开始 |

相关：[WebGPT](54_WebGPT_2021_原理.md)（S13）、[Search-R1](85_Search-R1_2025_原理.md)（S13）、[Kimi K2](https://arxiv.org/abs/2507.20534)（S06）

### S15 评测

怎么知道模型到底行不行。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-09-07 | 95 | ★ [MMLU](https://arxiv.org/abs/2009.03300) | 通用知识标尺 | ⬜ 未开始 |
| 2021-09-08 | 63 | [TruthfulQA](63_TruthfulQA_2021_原理.md) | 是否复述谬误 | 📄 仅导读 |
| 2022-06-09 | 142 | [BIG-bench](https://arxiv.org/abs/2206.04615) | 协作式大规模评测 | ⬜ 未开始 |
| 2022-11-16 | 64 | [HELM](64_HELM_2022_原理.md) | 多指标评测 | 📄 仅导读 |
| 2023-06-09 | 68 | [MT-Bench / Chatbot Arena](68_MT_Bench_Chatbot_Arena_2023_原理.md) | LLM 当评委 | 📄 仅导读 |
| 2023-11-20 | 157 | [GPQA](https://arxiv.org/abs/2311.12022) | 研究生级问答 | ⬜ 未开始 |

相关：[Codex / HumanEval](52_Codex_HumanEval_2021_原理.md)（S14）、[SWE-bench](70_SWE_bench_2023_原理.md)（S14）、[Lost in the Middle](69_Lost_in_the_Middle_2023_原理.md)（S07）

### S16 安全、可解释性与治理

模型内部在做什么、会带来什么风险。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-03 | 79 | [On the Dangers of Stochastic Parrots](79_Stochastic_Parrots_2021_原理.md) | 规模化的社会风险 | 📄 仅导读 |
| 2021-08-16 | 38 | [Foundation Models Report](38_Foundation_Models_Report_2021_原理.md) | 基础模型全景 | 📄 仅导读 |
| 2022-02-07 | 138 | [Red Teaming LMs with LMs](https://arxiv.org/abs/2202.03286) | 模型找模型的漏洞 | ⬜ 未开始 |
| 2022-09-21 | 81 | [Toy Models of Superposition](81_Toy_Models_of_Superposition_2022_原理.md) | 特征叠加 | 📄 仅导读 |
| 2022-09-24 | 96 | ★ [Induction Heads](https://arxiv.org/abs/2209.11895) | 上下文学习的机制 | ⬜ 未开始 |
| 2024-01-10 | 112 | [Sleeper Agents](https://arxiv.org/abs/2401.05566) | 后门能否留存 | ⬜ 未开始 |
| 2024-04-19 | 116 | [Instruction Hierarchy](https://arxiv.org/abs/2404.13208) | 指令优先级 | ⬜ 未开始 |

相关：[TruthfulQA](63_TruthfulQA_2021_原理.md)（S15）

## 六、多模态篇

### S17 图像理解与视觉语言

看懂图像，并与语言对齐。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-10-22 | 74 | [Vision Transformer](74_Vision_Transformer_2020_原理.md) | 图像切块进 Transformer | 📄 仅导读 |
| 2021-02-26 | 76 | [CLIP](76_CLIP_2021_原理.md) | 图文对比学习 | 📄 仅导读 |
| 2022-04-29 | 101 | [Flamingo](https://arxiv.org/abs/2204.14198) | 图文 few-shot | ⬜ 未开始 |
| 2023-01-30 | 107 | [BLIP-2](https://arxiv.org/abs/2301.12597) | 连接冻结模型 | ⬜ 未开始 |
| 2023-03-27 | 150 | [SigLIP](https://arxiv.org/abs/2303.15343) | sigmoid 图文对比 | ⬜ 未开始 |
| 2023-04-05 | 83 | [Segment Anything](83_Segment_Anything_2023_原理.md) | 可提示分割 | 📄 仅导读 |
| 2023-04-14 | 151 | [DINOv2](https://arxiv.org/abs/2304.07193) | 自监督视觉特征 | ⬜ 未开始 |
| 2023-04-17 | 97 | ★ [LLaVA](https://arxiv.org/abs/2304.08485) | 视觉指令微调 | ⬜ 未开始 |
| 2024-09-18 | 171 | [Qwen2-VL](https://arxiv.org/abs/2409.12191) | 任意分辨率输入 | ⬜ 未开始 |

相关：[GPT-4 Technical Report](56_GPT4_2023_原理.md)（S01）、[Gemini](28_Gemini_2023_原理.md)（S06）、[Gemma 3](87_Gemma_3_2025_原理.md)（S06）

### S18 图像生成

从扩散模型到潜空间与 DiT。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2013-12-20 | 122 | [VAE](https://arxiv.org/abs/1312.6114) | 变分自编码 | ⬜ 未开始 |
| 2014-06-10 | 123 | [GAN](https://arxiv.org/abs/1406.2661) | 对抗生成 | ⬜ 未开始 |
| 2017-11-02 | 125 | [VQ-VAE](https://arxiv.org/abs/1711.00937) | 离散表示 | ⬜ 未开始 |
| 2020-06-19 | 75 | [DDPM](75_DDPM_2020_原理.md) | 扩散模型起点 | 📄 仅导读 |
| 2020-10-06 | 131 | [DDIM](https://arxiv.org/abs/2010.02502) | 少步采样 | ⬜ 未开始 |
| 2021-02-24 | 133 | [DALL·E](https://arxiv.org/abs/2102.12092) | 自回归文生图 | ⬜ 未开始 |
| 2021-12-20 | 80 | [Latent Diffusion](80_Latent_Diffusion_2021_原理.md) | 潜空间扩散 | 📄 仅导读 |
| 2022-05-23 | 141 | [Imagen](https://arxiv.org/abs/2205.11487) | 文本编码器与级联扩散 | ⬜ 未开始 |
| 2022-07-26 | 143 | [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598) | 条件引导 | ⬜ 未开始 |
| 2022-10-06 | 147 | [Flow Matching](https://arxiv.org/abs/2210.02747) | 流匹配训练 | ⬜ 未开始 |
| 2022-12-19 | 106 | [DiT](https://arxiv.org/abs/2212.09748) | Transformer 做扩散 | ⬜ 未开始 |
| 2023-02-10 | 149 | [ControlNet](https://arxiv.org/abs/2302.05543) | 空间条件控制 | ⬜ 未开始 |
| 2024-03-05 | 166 | [Stable Diffusion 3](https://arxiv.org/abs/2403.03206) | rectified flow + 多模态 DiT | ⬜ 未开始 |

### S19 视频理解与生成

在图像之上加入时间。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-03-29 | 134 | [ViViT](https://arxiv.org/abs/2103.15691) | 视频 Transformer | ⬜ 未开始 |
| 2022-03-23 | 139 | [VideoMAE](https://arxiv.org/abs/2203.12602) | 掩码视频自监督 | ⬜ 未开始 |
| 2022-04-07 | 140 | [Video Diffusion Models](https://arxiv.org/abs/2204.03458) | 扩散模型进入视频 | ⬜ 未开始 |
| 2022-09-29 | 146 | [Make-A-Video](https://arxiv.org/abs/2209.14792) | 不依赖成对文本视频数据 | ⬜ 未开始 |
| 2023-04-18 | 152 | [Video LDM](https://arxiv.org/abs/2304.08818) | 潜空间视频扩散 | ⬜ 未开始 |
| 2023-11-16 | 156 | [Video-LLaVA](https://arxiv.org/abs/2311.10122) | 图像视频统一理解 | ⬜ 未开始 |
| 2023-11-25 | 158 | [Stable Video Diffusion](https://arxiv.org/abs/2311.15127) | 视频数据与训练阶段 | ⬜ 未开始 |
| 2023-12-21 | 160 | [VideoPoet](https://arxiv.org/abs/2312.14125) | 语言模型式视频生成 | ⬜ 未开始 |
| 2024-02-15 | 164 | [Sora 技术报告](https://openai.com/index/video-generation-models-as-world-simulators/) | 时空 patch 与规模（细节披露有限） | ⬜ 未开始 |
| 2024-08-12 | 169 | [CogVideoX](https://arxiv.org/abs/2408.06072) | 视频专家 Transformer | ⬜ 未开始 |
| 2024-10-17 | 172 | [Movie Gen](https://arxiv.org/abs/2410.13720) | 音视频基础模型 | ⬜ 未开始 |
| 2024-12-03 | 173 | [HunyuanVideo](https://arxiv.org/abs/2412.03603) | 开放大视频模型 | ⬜ 未开始 |
| 2025-03-26 | 174 | [Wan](https://arxiv.org/abs/2503.20314) | 开放视频生成模型 | ⬜ 未开始 |

相关：[DDPM](75_DDPM_2020_原理.md)（S18）、[Latent Diffusion](80_Latent_Diffusion_2021_原理.md)（S18）、[DiT](https://arxiv.org/abs/2212.09748)（S18）

### S20 语音与音频

听懂与说出。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-06-20 | 130 | [wav2vec 2.0](https://arxiv.org/abs/2006.11477) | 语音自监督 | ⬜ 未开始 |
| 2021-06-14 | 135 | [HuBERT](https://arxiv.org/abs/2106.07447) | 掩码预测离散单元 | ⬜ 未开始 |
| 2022-09-07 | 145 | [AudioLM](https://arxiv.org/abs/2209.03143) | 语言模型式音频生成 | ⬜ 未开始 |
| 2022-12-06 | 82 | [Whisper](82_Whisper_2022_原理.md) | 弱监督语音识别 | 📄 仅导读 |
| 2023-01-05 | 148 | [VALL-E](https://arxiv.org/abs/2301.02111) | 零样本语音合成 | ⬜ 未开始 |
| 2024-09-17 | 170 | [Moshi](https://arxiv.org/abs/2410.00037) | 实时语音对话 | ⬜ 未开始 |

## 七、广义 AI 篇

### S21 强化学习与决策

搜索、自博弈与世界模型。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-12-05 | 72 | [AlphaZero](72_AlphaZero_2017_原理.md) | 自博弈与搜索 | 📄 仅导读 |
| 2019-11-19 | 73 | [MuZero](73_MuZero_2019_原理.md) | 学习用于规划的模型 | 📄 仅导读 |
| 2021-06-02 | 78 | [Decision Transformer](78_Decision_Transformer_2021_原理.md) | RL 变成序列建模 | 📄 仅导读 |

相关：[PPO](https://arxiv.org/abs/1707.06347)（S11）

### S22 科学与形式证明

蛋白质、几何与定理证明。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-07-15 | 77 | [AlphaFold2](77_AlphaFold2_2021_原理.md) | 蛋白质结构预测 | 📄 仅导读 |
| 2024-01-17 | 84 | [AlphaGeometry](84_AlphaGeometry_2024_原理.md) | 神经 + 符号几何 | 📄 仅导读 |
| 2025-04-30 | 89 | [DeepSeek-Prover-V2](89_DeepSeek_Prover_V2_2025_原理.md) | Lean 形式证明 | 📄 仅导读 |

## 主线时间轴（★ 70 篇）

跨系列按时间读时用这一张，括号内是所属系列，**加粗**的已做成全套。

- **2017**：Sparsely-Gated MoE（S05） -> **Transformer**（S01） -> RLHF（S11） -> PPO（S11）
- **2018**：**GPT-1**（S01） -> BERT（S01）
- **2019**：**GPT-2**（S01） -> Megatron-LM（S04） -> ZeRO（S04） -> T5（S01） -> Multi-Query Attention（S07）
- **2020**：Scaling Laws（S03） -> Pre-LN 分析（S02） -> GLU Variants（S02） -> RAG（S13） -> **GPT-3**（S01） -> GShard（S05） -> Learning to Summarize from Human Feedback（S11） -> MMLU（S15）
- **2021**：Switch Transformer（S05） -> RoFormer / RoPE（S02） -> LoRA（S10） -> Codex / HumanEval（S14） -> FLAN（S11） -> Training Verifiers（S12）
- **2022**：Chain-of-Thought（S12） -> **InstructGPT**（S01） -> Self-Consistency（S12） -> Chinchilla（S03） -> PaLM（S06） -> FlashAttention（S07） -> Emergent Abilities（S03） -> Orca（S08） -> Induction Heads（S16） -> ReAct（S14） -> Reward Model Overoptimization（S11） -> GPTQ（S09） -> Speculative Decoding（S08） -> Constitutional AI（S11）
- **2023**：Toolformer（S14） -> LLaMA（S06） -> GPT-4 Technical Report（S01） -> LLaVA（S17） -> Mirage（S03） -> GQA（S07） -> QLoRA（S10） -> DPO（S11） -> Let's Verify Step by Step（S12） -> YaRN（S07） -> vLLM / PagedAttention（S08） -> Mistral 7B（S06） -> SWE-bench（S14） -> Mamba（S02）
- **2024**：Mixtral（S05） -> DeepSeekMoE（S05） -> DeepSeekMath（S12） -> DeepSeek-V2（S06） -> FineWeb（S03） -> The Llama 3 Herd of Models（S06） -> Scaling LLM Test-Time Compute Optimally（S12） -> Tülu 3（S11） -> DeepSeek-V3（S06）
- **2025**：DeepSeek-R1（S12） -> s1（S12） -> NSA（S07） -> Moonlight / Muon（S04） -> DAPO（S12） -> Limits of RLVR（S12） -> Qwen3（S06） -> Kimi K2（S06）
