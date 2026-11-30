# 论文精读系列（按时间排列）

已完成的 `Transformer -> GPT-1 -> GPT-2 -> GPT-3 -> InstructGPT` 是这个系列已做成全套的 5 篇。本文把后续要做的论文放进同一条时间线，已完成的保留在各自的时间位置上。

## 规则

- **排序**：按首次公开日期从早到晚，同日按编号。日期取 arXiv v1；不在 arXiv 的取正式公开时间，只核实到月份的写到月。
- **编号**：沿用导读编号（`00`—`121`），只用来标识论文，不代表先后。新增论文取下一个编号，按日期插入表格，原有编号不变。
- **状态**：✅ 全套 = PDF、原理导读、方法图解、故事版都已入库；📄 仅导读 = 只有原理导读；⬜ 未开始 = 尚无文档。
- **全套目录**：`NN_名称_年份/`，内含论文 PDF、`NN_名称_年份_原理.md`、`名称_年份_storytelling.html`、`illustrated/`。公众号文件目前未入库。

## 已完成

| 编号 | 首次公开 | 论文 | 故事版 | 图解 |
|---:|:---:|---|---|---|
| 00 | 2017-06-12 | [Transformer](00_Transformer_2017/00_Transformer_2017_原理.md) | [故事版](00_Transformer_2017/Transformer_2017_storytelling.html) | [图解](00_Transformer_2017/illustrated/transformer-illustrated.md) |
| 02 | 2018-06 | [GPT-1](02_GPT_2018/02_GPT_2018_原理.md) | [故事版](02_GPT_2018/GPT_2018_storytelling.html) | [图解](02_GPT_2018/illustrated/gpt1-illustrated.md) |
| 03 | 2019-02 | [GPT-2](03_GPT2_2019/03_GPT2_2019_原理.md) | [故事版](03_GPT2_2019/GPT2_2019_storytelling.html) | [图解](03_GPT2_2019/illustrated/gpt2-illustrated.md) |
| 05 | 2020-05-28 | [GPT-3](05_GPT3_2020/05_GPT3_2020_原理.md) | [故事版](05_GPT3_2020/GPT3_2020_storytelling.html) | [图解](05_GPT3_2020/illustrated/gpt3-illustrated.md) |
| 10 | 2022-03-04 | [InstructGPT](10_InstructGPT_2022/10_InstructGPT_2022_原理.md) | [故事版](10_InstructGPT_2022/InstructGPT_2022_storytelling.html) | [图解](10_InstructGPT_2022/illustrated/instructgpt-illustrated.md) |

## 主线系列（70 篇）

LLM 主线的精选，建议按此顺序逐篇制作。共 5 篇全套、43 篇仅导读、22 篇未开始。

### 2017

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-01-23 | 91 | [Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538) | 稀疏激活的起点 | ⬜ 未开始 |
| 2017-06-12 | 00 | [Transformer](00_Transformer_2017/00_Transformer_2017_原理.md) | 统一骨架 | ✅ 全套 |
| 2017-06-12 | 92 | [RLHF](https://arxiv.org/abs/1706.03741) | 从人的比较中学奖励 | ⬜ 未开始 |
| 2017-07-20 | 93 | [PPO](https://arxiv.org/abs/1707.06347) | RLHF 的优化算法 | ⬜ 未开始 |

### 2018

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2018-06 | 02 | [GPT-1](02_GPT_2018/02_GPT_2018_原理.md) | 生成式预训练 | ✅ 全套 |
| 2018-10-11 | 01 | [BERT](01_BERT_2018_原理.md) | 双向预训练 | 📄 仅导读 |

### 2019

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2019-02 | 03 | [GPT-2](03_GPT2_2019/03_GPT2_2019_原理.md) | zero-shot 提示 | ✅ 全套 |
| 2019-09-17 | 40 | [Megatron-LM](40_Megatron_LM_2019_原理.md) | 张量并行 | 📄 仅导读 |
| 2019-10-04 | 41 | [ZeRO](41_ZeRO_2019_原理.md) | 状态分片 | 📄 仅导读 |
| 2019-10-23 | 04 | [T5](04_T5_2020_原理.md) | 统一任务格式 | 📄 仅导读 |
| 2019-11-06 | 94 | [Multi-Query Attention](https://arxiv.org/abs/1911.02150) | KV cache 压缩起点 | ⬜ 未开始 |

### 2020

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-01-23 | 06 | [Scaling Laws](06_Scaling_Laws_2020_原理.md) | 规模可预测 | 📄 仅导读 |
| 2020-02-12 | 98 | [Pre-LN 分析](https://arxiv.org/abs/2002.04745) | Pre-LN 为什么好训 | ⬜ 未开始 |
| 2020-02-12 | 99 | [GLU Variants](https://arxiv.org/abs/2002.05202) | SwiGLU 出处 | ⬜ 未开始 |
| 2020-05-22 | 07 | [RAG](07_RAG_2020_原理.md) | 检索增强 | 📄 仅导读 |
| 2020-05-28 | 05 | [GPT-3](05_GPT3_2020/05_GPT3_2020_原理.md) | 上下文学习 | ✅ 全套 |
| 2020-06-30 | 100 | [GShard](https://arxiv.org/abs/2006.16668) | MoE 遇上 Transformer | ⬜ 未开始 |
| 2020-09-02 | 51 | [Learning to Summarize from Human Feedback](51_Learning_to_Summarize_from_Human_Feedback_2020_原理.md) | RLHF 用于语言模型 | 📄 仅导读 |
| 2020-09-07 | 95 | [MMLU](https://arxiv.org/abs/2009.03300) | 通用知识标尺 | ⬜ 未开始 |

### 2021

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-01-11 | 16 | [Switch Transformer](16_Switch_Transformer_2021_原理.md) | 简化 MoE 路由 | 📄 仅导读 |
| 2021-04-20 | 09 | [RoFormer / RoPE](09_RoFormer_RoPE_2021_原理.md) | 旋转位置编码 | 📄 仅导读 |
| 2021-06-17 | 17 | [LoRA](17_LoRA_2022_原理.md) | 低秩微调 | 📄 仅导读 |
| 2021-07-07 | 52 | [Codex / HumanEval](52_Codex_HumanEval_2021_原理.md) | 代码能力与 pass@k | 📄 仅导读 |
| 2021-09-03 | 08 | [FLAN](08_FLAN_2021_原理.md) | 指令微调 | 📄 仅导读 |
| 2021-10-27 | 53 | [Training Verifiers](53_Training_Verifiers_2021_原理.md) | 验证器与采样 | 📄 仅导读 |

### 2022

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-01-28 | 11 | [Chain-of-Thought](11_Chain_of_Thought_2022_原理.md) | 思维链 | 📄 仅导读 |
| 2022-03-04 | 10 | [InstructGPT](10_InstructGPT_2022/10_InstructGPT_2022_原理.md) | SFT + RM + PPO | ✅ 全套 |
| 2022-03-21 | 18 | [Self-Consistency](18_Self_Consistency_2022_原理.md) | 多路径投票 | 📄 仅导读 |
| 2022-03-29 | 12 | [Chinchilla](12_Chinchilla_2022_原理.md) | 参数与数据配比 | 📄 仅导读 |
| 2022-04-05 | 13 | [PaLM](13_PaLM_2022_原理.md) | 超大规模训练 | 📄 仅导读 |
| 2022-05-27 | 14 | [FlashAttention](14_FlashAttention_2022_原理.md) | IO 感知注意力 | 📄 仅导读 |
| 2022-06-15 | 102 | [Emergent Abilities](https://arxiv.org/abs/2206.07682) | 涌现之说 | ⬜ 未开始 |
| 2022-07 | 103 | [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) | 连续批处理 | ⬜ 未开始 |
| 2022-09-24 | 96 | [Induction Heads](https://arxiv.org/abs/2209.11895) | 上下文学习的机制 | ⬜ 未开始 |
| 2022-10-06 | 21 | [ReAct](21_ReAct_2023_原理.md) | 推理与行动交替 | 📄 仅导读 |
| 2022-10-19 | 104 | [Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) | 奖励过度优化 | ⬜ 未开始 |
| 2022-10-31 | 42 | [GPTQ](42_GPTQ_2022_原理.md) | 权重量化 | 📄 仅导读 |
| 2022-11-30 | 43 | [Speculative Decoding](43_Speculative_Decoding_2022_原理.md) | 草稿 + 验证 | 📄 仅导读 |
| 2022-12-15 | 19 | [Constitutional AI](19_Constitutional_AI_2023_原理.md) | AI 反馈 | 📄 仅导读 |

### 2023

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2023-02-09 | 20 | [Toolformer](20_Toolformer_2023_原理.md) | 自学用工具 | 📄 仅导读 |
| 2023-02-27 | 15 | [LLaMA](15_LLaMA_2023_原理.md) | 开放基础模型 | 📄 仅导读 |
| 2023-03-15 | 56 | [GPT-4 Technical Report](56_GPT4_2023_原理.md) | 闭源前沿标杆 | 📄 仅导读 |
| 2023-04-17 | 97 | [LLaVA](https://arxiv.org/abs/2304.08485) | 视觉指令微调 | ⬜ 未开始 |
| 2023-04-28 | 108 | [Mirage](https://arxiv.org/abs/2304.15004) | 涌现的反方 | ⬜ 未开始 |
| 2023-05-22 | 44 | [GQA](44_GQA_2023_原理.md) | 分组共享 K/V | 📄 仅导读 |
| 2023-05-23 | 24 | [QLoRA](24_QLoRA_2023_原理.md) | 量化微调 | 📄 仅导读 |
| 2023-05-29 | 23 | [DPO](23_DPO_2023_原理.md) | 不用 RM 的偏好优化 | 📄 仅导读 |
| 2023-05-31 | 25 | [Let's Verify Step by Step](25_Lets_Verify_Step_by_Step_2023_原理.md) | 过程监督 | 📄 仅导读 |
| 2023-08-31 | 111 | [YaRN](https://arxiv.org/abs/2309.00071) | 扩展上下文 | ⬜ 未开始 |
| 2023-09-12 | 47 | [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) | KV 分页 | ⬜ 未开始 |
| 2023-10-10 | 48 | [Mistral 7B](48_Mistral_7B_2023_原理.md) | 小模型工程设计 | 📄 仅导读 |
| 2023-10-10 | 70 | [SWE-bench](70_SWE_bench_2023_原理.md) | 真实软件工程评测 | 📄 仅导读 |
| 2023-12-01 | 29 | [Mamba](29_Mamba_2023_原理.md) | 状态空间路线 | 📄 仅导读 |

### 2024

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-01-08 | 27 | [Mixtral](27_Mixtral_2024_原理.md) | 开放 MoE | 📄 仅导读 |
| 2024-01-11 | 113 | [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | 细粒度专家 | ⬜ 未开始 |
| 2024-02-05 | 57 | [DeepSeekMath](57_DeepSeekMath_2024_原理.md) | GRPO 首次提出 | 📄 仅导读 |
| 2024-05-07 | 49 | [DeepSeek-V2](49_DeepSeek_V2_2024_原理.md) | MLA + MoE | 📄 仅导读 |
| 2024-06-25 | 117 | [FineWeb](https://arxiv.org/abs/2406.17557) | 网页数据清洗 | ⬜ 未开始 |
| 2024-07-31 | 59 | [The Llama 3 Herd of Models](59_Llama3_2024_原理.md) | 开放模型全流程 | 📄 仅导读 |
| 2024-08-06 | 58 | [Scaling LLM Test-Time Compute Optimally](58_Scaling_Test_Time_Compute_2024_原理.md) | 推理时计算预算 | 📄 仅导读 |
| 2024-11-22 | 118 | [Tülu 3](https://arxiv.org/abs/2411.15124) | 开放后训练配方 | ⬜ 未开始 |
| 2024-12-27 | 50 | [DeepSeek-V3](50_DeepSeek_V3_2024_原理.md) | 低成本超大 MoE | 📄 仅导读 |

### 2025

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2025-01-22 | 30 | [DeepSeek-R1](30_DeepSeek_R1_2025_原理.md) | RL 训练推理模型 | 📄 仅导读 |
| 2025-01-31 | 61 | [s1](61_s1_2025_原理.md) | 少量数据 + 预算 | 📄 仅导读 |
| 2025-02-16 | 119 | [NSA](https://arxiv.org/abs/2502.11089) | 原生稀疏注意力 | ⬜ 未开始 |
| 2025-02-24 | 120 | [Moonlight / Muon](https://arxiv.org/abs/2502.16982) | Muon 优化器 | ⬜ 未开始 |
| 2025-03-18 | 86 | [DAPO](86_DAPO_2025_原理.md) | 开放推理 RL | 📄 仅导读 |
| 2025-04-18 | 88 | [Limits of RLVR](88_Limits_of_RLVR_2025_原理.md) | RLVR 的反方 | 📄 仅导读 |
| 2025-05-14 | 62 | [Qwen3](62_Qwen3_2025_原理.md) | 混合思考 | 📄 仅导读 |
| 2025-07-28 | 121 | [Kimi K2](https://arxiv.org/abs/2507.20534) | 面向 Agent 的开放 MoE | ⬜ 未开始 |

## 接下来先做哪几篇

严格按时间，主线系列里最早还没做成全套的 8 篇是：

`Sparsely-Gated MoE` -> `RLHF` -> `PPO` -> `BERT` -> `Megatron-LM` -> `ZeRO` -> `T5` -> `Multi-Query Attention`

## 扩展系列（52 篇）

其余论文，按方向选做，同样按时间排列。共 42 篇仅导读、10 篇未开始。

| 首次公开 | 编号 | 论文 | 状态 |
|:---:|---:|---|:---:|
| 2017-12-05 | 72 | [AlphaZero](72_AlphaZero_2017_原理.md) | 📄 仅导读 |
| 2018-01-18 | 31 | [ULMFiT](31_ULMFiT_2018_原理.md) | 📄 仅导读 |
| 2018-02-15 | 32 | [ELMo](32_ELMo_2018_原理.md) | 📄 仅导读 |
| 2019-07-26 | 33 | [RoBERTa](33_RoBERTa_2019_原理.md) | 📄 仅导读 |
| 2019-08-27 | 35 | [Sentence-BERT](35_Sentence_BERT_2019_原理.md) | 📄 仅导读 |
| 2019-10-29 | 34 | [BART](34_BART_2019_原理.md) | 📄 仅导读 |
| 2019-11-19 | 73 | [MuZero](73_MuZero_2019_原理.md) | 📄 仅导读 |
| 2020-04-10 | 36 | [DPR](36_DPR_2020_原理.md) | 📄 仅导读 |
| 2020-06-19 | 75 | [DDPM](75_DDPM_2020_原理.md) | 📄 仅导读 |
| 2020-10-22 | 74 | [Vision Transformer](74_Vision_Transformer_2020_原理.md) | 📄 仅导读 |
| 2020-12-31 | 37 | [The Pile](37_The_Pile_2020_原理.md) | 📄 仅导读 |
| 2021-02-26 | 76 | [CLIP](76_CLIP_2021_原理.md) | 📄 仅导读 |
| 2021-03 | 79 | [On the Dangers of Stochastic Parrots](79_Stochastic_Parrots_2021_原理.md) | 📄 仅导读 |
| 2021-06-02 | 78 | [Decision Transformer](78_Decision_Transformer_2021_原理.md) | 📄 仅导读 |
| 2021-07-15 | 77 | [AlphaFold2](77_AlphaFold2_2021_原理.md) | 📄 仅导读 |
| 2021-08-16 | 38 | [Foundation Models Report](38_Foundation_Models_Report_2021_原理.md) | 📄 仅导读 |
| 2021-09-08 | 63 | [TruthfulQA](63_TruthfulQA_2021_原理.md) | 📄 仅导读 |
| 2021-12-17 | 54 | [WebGPT](54_WebGPT_2021_原理.md) | 📄 仅导读 |
| 2021-12-20 | 80 | [Latent Diffusion](80_Latent_Diffusion_2021_原理.md) | 📄 仅导读 |
| 2022-03-28 | 55 | [STaR](55_STaR_2022_原理.md) | 📄 仅导读 |
| 2022-04-29 | 101 | [Flamingo](https://arxiv.org/abs/2204.14198) | ⬜ 未开始 |
| 2022-09-21 | 81 | [Toy Models of Superposition](81_Toy_Models_of_Superposition_2022_原理.md) | 📄 仅导读 |
| 2022-11-16 | 64 | [HELM](64_HELM_2022_原理.md) | 📄 仅导读 |
| 2022-11-18 | 105 | [SmoothQuant](https://arxiv.org/abs/2211.10438) | ⬜ 未开始 |
| 2022-12-06 | 82 | [Whisper](82_Whisper_2022_原理.md) | 📄 仅导读 |
| 2022-12-19 | 106 | [DiT](https://arxiv.org/abs/2212.09748) | ⬜ 未开始 |
| 2022-12-20 | 22 | [Self-Instruct](22_Self_Instruct_2023_原理.md) | 📄 仅导读 |
| 2023-01-30 | 107 | [BLIP-2](https://arxiv.org/abs/2301.12597) | ⬜ 未开始 |
| 2023-03-20 | 65 | [Reflexion](65_Reflexion_2023_原理.md) | 📄 仅导读 |
| 2023-04-05 | 83 | [Segment Anything](83_Segment_Anything_2023_原理.md) | 📄 仅导读 |
| 2023-04-07 | 66 | [Generative Agents](66_Generative_Agents_2023_原理.md) | 📄 仅导读 |
| 2023-05-17 | 26 | [Tree of Thoughts](26_Tree_of_Thoughts_2023_原理.md) | 📄 仅导读 |
| 2023-05-18 | 109 | [LIMA](https://arxiv.org/abs/2305.11206) | ⬜ 未开始 |
| 2023-05-25 | 67 | [Voyager](67_Voyager_2023_原理.md) | 📄 仅导读 |
| 2023-06-01 | 45 | [AWQ](45_AWQ_2023_原理.md) | 📄 仅导读 |
| 2023-06-09 | 68 | [MT-Bench / Chatbot Arena](68_MT_Bench_Chatbot_Arena_2023_原理.md) | 📄 仅导读 |
| 2023-06-20 | 110 | [phi-1](https://arxiv.org/abs/2306.11644) | ⬜ 未开始 |
| 2023-07-06 | 69 | [Lost in the Middle](69_Lost_in_the_Middle_2023_原理.md) | 📄 仅导读 |
| 2023-07-17 | 46 | [FlashAttention-2](46_FlashAttention2_2023_原理.md) | 📄 仅导读 |
| 2023-10-17 | 71 | [Self-RAG](71_Self_RAG_2023_原理.md) | 📄 仅导读 |
| 2023-12-19 | 28 | [Gemini](28_Gemini_2023_原理.md) | 📄 仅导读 |
| 2024-01-10 | 112 | [Sleeper Agents](https://arxiv.org/abs/2401.05566) | ⬜ 未开始 |
| 2024-01-17 | 84 | [AlphaGeometry](84_AlphaGeometry_2024_原理.md) | 📄 仅导读 |
| 2024-01-19 | 114 | [Medusa](https://arxiv.org/abs/2401.10774) | ⬜ 未开始 |
| 2024-01-26 | 115 | [EAGLE](https://arxiv.org/abs/2401.15077) | ⬜ 未开始 |
| 2024-02-01 | 39 | [OLMo](39_OLMo_2024_原理.md) | 📄 仅导读 |
| 2024-04-19 | 116 | [Instruction Hierarchy](https://arxiv.org/abs/2404.13208) | ⬜ 未开始 |
| 2025-01-22 | 60 | [Kimi k1.5](60_Kimi_k1.5_2025_原理.md) | 📄 仅导读 |
| 2025-03-12 | 85 | [Search-R1](85_Search-R1_2025_原理.md) | 📄 仅导读 |
| 2025-03-25 | 87 | [Gemma 3](87_Gemma_3_2025_原理.md) | 📄 仅导读 |
| 2025-04-30 | 89 | [DeepSeek-Prover-V2](89_DeepSeek_Prover_V2_2025_原理.md) | 📄 仅导读 |
| 2025-05-06 | 90 | [Absolute Zero](90_Absolute_Zero_2025_原理.md) | 📄 仅导读 |

## 前置论文（选读，不编号）

早于 Transformer，不计入系列；优先 `BPE` 和 `Knowledge Distillation`。

| 首次公开 | 论文 | 用途 |
|:---:|---|---|
| 2013-01-16 | [word2vec](https://arxiv.org/abs/1301.3781) | 静态词向量；对照 ELMo 读 |
| 2014-09-01 | [Bahdanau Attention](https://arxiv.org/abs/1409.0473) | 注意力的来源，Transformer 的直接前身 |
| 2014-09-10 | [Seq2Seq](https://arxiv.org/abs/1409.3215) | 编码器—解码器范式 |
| 2014-12-22 | [Adam](https://arxiv.org/abs/1412.6980) | 多数大模型训练所用优化器的基础 |
| 2015-03-09 | [Knowledge Distillation](https://arxiv.org/abs/1503.02531) | 现代蒸馏思想的来源，R1、Qwen3、Gemma 3 的前置 |
| 2015-08-31 | [BPE](https://arxiv.org/abs/1508.07909) | GPT 系列分词的基础 |
| 2016-07-21 | [LayerNorm](https://arxiv.org/abs/1607.06450) | Transformer 的标准组件；接 98 号 |
