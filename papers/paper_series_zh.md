# 论文精读系列（按主题细分）

全部 371 篇（含 2026 年必读清单 40 篇）按主题分成 **7 个大类、24 个系列**；每个系列内部按首次公开日期从早到晚排列，已做成全套的论文留在各自位置上。

## 规则

- **归属唯一**：每篇编号论文只属于一个主系列，计数不重复；与别的系列也相关时，在那边列为“相关”。
- **排序**：按首次公开日期，同日按编号；S07 先按模型系列分组，再在组内排序。日期取 arXiv v1；不在 arXiv 的取正式公开时间，只核实到月份的写到月。
- **编号**：沿用导读编号（`00`—`370`），只作标识。新增论文取下一个编号，按日期插入所属系列即可。`175`—`214` 是 [2026 年必读清单](2026/llm_must_read_papers_zh.md) 中的 40 篇，`215`—`229` 是补充的 Transformer 之外的架构论文，`230`—`285` 是补充的大模型技术报告，`286`—`288` 是从前置论文转入 S01 的 word2vec、Bahdanau Attention 和 Seq2Seq，`289` 是从前置论文转入 S05 的 Adam，`290`—`299` 是 S05 补充的权重空间学习论文（以 Theta 为终点），`300`—`308` 是 S23 补充的 AI 研发自动化评测论文（以 Mini-Frontier-Lab 为终点），`309`—`344` 是补充的 JEPA（联合嵌入预测架构）系列论文，按领域分入 S03、S13、S18、S20、S21、S23、S24。`345`—`347` 是从前置阅读转入 S02 的 BPE、Knowledge Distillation 和 LayerNorm。`348`—`354` 补入 Yann LeCun 署名的世界模型与动作学习论文，`355`—`364` 补入其他团队的 JEPA 工作，分入 S13、S18、S20、S24。`365`—`366` 补入 S07 的两篇 Qwen 全模态模型报告。`367`—`370` 补入 Qwen 的具身智能与智能体环境模拟论文，分入 S24、S15。
- **★**：LLM 主线论文，共 86 篇，时间有限时优先。
- **状态**：✅ 全套 = PDF、原理导读、方法图解、故事版都已入库；📄 仅导读；⬜ 未开始。
- **全套目录**：`NN_名称_年份/`，内含论文 PDF、`NN_名称_年份_原理.md`、`名称_年份_storytelling.html`、`illustrated/`。公众号文件目前未入库。
- **2026 论文**：日期沿用 [2026 年必读清单](2026/llm_must_read_papers_zh.md) 的首个公开版本日期；公开时间短，尚未经过长期检验。
- **两种“推理”**：`S09` 指 Inference，即部署时怎样跑得快；`S13` 指 Reasoning，即模型怎样一步步思考。

## 总览

| 系列 | 主题 | 篇数 | ✅ | 📄 | ⬜ |
|---|---|---:|---:|---:|---:|
| **一、基础篇** | | | | | |
| S01 | 语言模型主线 | 15 | 15 | 0 | 0 |
| S02 | 基础架构 | 6 | 6 | 0 | 0 |
| S03 | Transformer 之外的架构 | 20 | 0 | 1 | 19 |
| **二、大模型训练篇** | | | | | |
| S04 | 规模规律与数据 | 8 | 0 | 3 | 5 |
| S05 | 训练系统与优化器 | 17 | 2 | 2 | 13 |
| S06 | MoE 混合专家 | 5 | 1 | 2 | 2 |
| S07 | 大模型技术报告 | 73 | 5 | 8 | 60 |
| **三、效率篇** | | | | | |
| S08 | 高效注意力与长上下文 | 11 | 2 | 4 | 5 |
| S09 | 推理加速与服务（Inference） | 7 | 0 | 1 | 6 |
| S10 | 量化 | 6 | 0 | 2 | 4 |
| **四、后训练篇** | | | | | |
| S11 | 参数高效微调 | 5 | 0 | 2 | 3 |
| S12 | 指令微调与对齐 | 10 | 0 | 5 | 5 |
| S13 | 思维推理（Reasoning） | 21 | 2 | 12 | 7 |
| **五、应用与评测篇** | | | | | |
| S14 | 检索增强（RAG） | 9 | 0 | 6 | 3 |
| S15 | Agent 与代码 | 12 | 0 | 7 | 5 |
| S16 | 评测 | 6 | 0 | 3 | 3 |
| S17 | 安全、可解释性与治理 | 11 | 0 | 3 | 8 |
| **六、多模态篇** | | | | | |
| S18 | 图像理解与视觉语言 | 22 | 1 | 3 | 18 |
| S19 | 图像与 3D 生成 | 15 | 0 | 2 | 13 |
| S20 | 视频理解与生成 | 22 | 1 | 0 | 21 |
| S21 | 语音与音频 | 7 | 0 | 1 | 6 |
| **七、广义 AI 篇** | | | | | |
| S22 | 强化学习与决策 | 3 | 0 | 3 | 0 |
| S23 | AI for Science 与自动化研究 | 18 | 1 | 3 | 14 |
| S24 | World Model 与具身智能 | 42 | 13 | 0 | 29 |
| **合计** | | **371** | **49** | **73** | **249** |

## 一、基础篇

### S01 语言模型主线

从 word2vec、Bahdanau Attention、Seq2Seq、Transformer 到 GPT-4：预训练范式怎样确立，又怎样走到会听指令；GPT 系列（GPT-1 / 2 / 3、InstructGPT、GPT-4）都在这里。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2013-01-16 | 286 | [word2vec](to-2026/286_Word2Vec_2013/286_Word2Vec_2013_原理.md) | 静态词向量与负采样 | ✅ 全套 |
| 2014-09-01 | 287 | [Bahdanau Attention](to-2026/287_Bahdanau_Attention_2014/287_Bahdanau_Attention_2014_原理.md) | 注意力的来源，Transformer 的直接前身 | ✅ 全套 |
| 2014-09-10 | 288 | [Seq2Seq](to-2026/288_Seq2Seq_2014/288_Seq2Seq_2014_原理.md) | 编码器—解码器范式，深层 LSTM 直接翻译 | ✅ 全套 |
| 2017-06-12 | 00 | ★ [Transformer](to-2026/00_Transformer_2017/00_Transformer_2017_原理.md) | 统一骨架 | ✅ 全套 |
| 2018-01-18 | 31 | [ULMFiT](to-2026/31_ULMFiT_2018/31_ULMFiT_2018_原理.md) | 通用语言模型微调 | ✅ 全套 |
| 2018-02-15 | 32 | [ELMo](to-2026/32_ELMo_2018/32_ELMo_2018_原理.md) | 上下文词表示 | ✅ 全套 |
| 2018-06 | 02 | ★ [GPT-1](to-2026/02_GPT_2018/02_GPT_2018_原理.md) | 生成式预训练 | ✅ 全套 |
| 2018-10-11 | 01 | ★ [BERT](to-2026/01_BERT_2018/01_BERT_2018_原理.md) | 双向预训练 | ✅ 全套 |
| 2019-02 | 03 | ★ [GPT-2](to-2026/03_GPT2_2019/03_GPT2_2019_原理.md) | zero-shot 提示 | ✅ 全套 |
| 2019-07-26 | 33 | [RoBERTa](to-2026/33_RoBERTa_2019/33_RoBERTa_2019_原理.md) | 充分训练的 BERT | ✅ 全套 |
| 2019-10-23 | 04 | ★ [T5](to-2026/04_T5_2020/04_T5_2020_原理.md) | 统一任务格式 | ✅ 全套 |
| 2019-10-29 | 34 | [BART](to-2026/34_BART_2019/34_BART_2019_原理.md) | 去噪预训练 | ✅ 全套 |
| 2020-05-28 | 05 | ★ [GPT-3](to-2026/05_GPT3_2020/05_GPT3_2020_原理.md) | 上下文学习 | ✅ 全套 |
| 2022-03-04 | 10 | ★ [InstructGPT](to-2026/10_InstructGPT_2022/10_InstructGPT_2022_原理.md) | SFT + RM + PPO | ✅ 全套 |
| 2023-03-15 | 56 | ★ [GPT-4 Technical Report](to-2026/56_GPT4_2023/56_GPT4_2023_原理.md) | 闭源前沿标杆 | ✅ 全套 |

相关：[RLHF](https://arxiv.org/abs/1706.03741)（S12）、[PPO](https://arxiv.org/abs/1707.06347)（S12）、[Learning to Summarize from Human Feedback](to-2026/51_Learning_to_Summarize_from_Human_Feedback_2020_原理.md)（S12）、[Codex / HumanEval](to-2026/52_Codex_HumanEval_2021_原理.md)（S15）

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 00 | [Transformer](to-2026/00_Transformer_2017/00_Transformer_2017_原理.md) | [故事版](to-2026/00_Transformer_2017/Transformer_2017_storytelling.html) | [图解](to-2026/00_Transformer_2017/illustrated/transformer-illustrated.md) |
| 01 | [BERT](to-2026/01_BERT_2018/01_BERT_2018_原理.md) | [故事版](to-2026/01_BERT_2018/BERT_2018_storytelling.html) | [图解](to-2026/01_BERT_2018/illustrated/bert-illustrated.md) |
| 02 | [GPT-1](to-2026/02_GPT_2018/02_GPT_2018_原理.md) | [故事版](to-2026/02_GPT_2018/GPT_2018_storytelling.html) | [图解](to-2026/02_GPT_2018/illustrated/gpt1-illustrated.md) |
| 03 | [GPT-2](to-2026/03_GPT2_2019/03_GPT2_2019_原理.md) | [故事版](to-2026/03_GPT2_2019/GPT2_2019_storytelling.html) | [图解](to-2026/03_GPT2_2019/illustrated/gpt2-illustrated.md) |
| 04 | [T5](to-2026/04_T5_2020/04_T5_2020_原理.md) | [故事版](to-2026/04_T5_2020/T5_2020_storytelling.html) | [图解](to-2026/04_T5_2020/illustrated/t5-illustrated.md) |
| 05 | [GPT-3](to-2026/05_GPT3_2020/05_GPT3_2020_原理.md) | [故事版](to-2026/05_GPT3_2020/GPT3_2020_storytelling.html) | [图解](to-2026/05_GPT3_2020/illustrated/gpt3-illustrated.md) |
| 10 | [InstructGPT](to-2026/10_InstructGPT_2022/10_InstructGPT_2022_原理.md) | [故事版](to-2026/10_InstructGPT_2022/InstructGPT_2022_storytelling.html) | [图解](to-2026/10_InstructGPT_2022/illustrated/instructgpt-illustrated.md) |
| 31 | [ULMFiT](to-2026/31_ULMFiT_2018/31_ULMFiT_2018_原理.md) | [故事版](to-2026/31_ULMFiT_2018/ULMFiT_2018_storytelling.html) | [图解](to-2026/31_ULMFiT_2018/illustrated/ulmfit-illustrated.md) |
| 32 | [ELMo](to-2026/32_ELMo_2018/32_ELMo_2018_原理.md) | [故事版](to-2026/32_ELMo_2018/ELMo_2018_storytelling.html) | [图解](to-2026/32_ELMo_2018/illustrated/elmo-illustrated.md) |
| 33 | [RoBERTa](to-2026/33_RoBERTa_2019/33_RoBERTa_2019_原理.md) | [故事版](to-2026/33_RoBERTa_2019/RoBERTa_2019_storytelling.html) | [图解](to-2026/33_RoBERTa_2019/illustrated/roberta-illustrated.md) |
| 34 | [BART](to-2026/34_BART_2019/34_BART_2019_原理.md) | [故事版](to-2026/34_BART_2019/BART_2019_storytelling.html) | [图解](to-2026/34_BART_2019/illustrated/bart-illustrated.md) |
| 56 | [GPT-4 Technical Report](to-2026/56_GPT4_2023/56_GPT4_2023_原理.md) | [故事版](to-2026/56_GPT4_2023/GPT4_2023_storytelling.html) | [图解](to-2026/56_GPT4_2023/illustrated/gpt4-illustrated.md) |
| 286 | [word2vec](to-2026/286_Word2Vec_2013/286_Word2Vec_2013_原理.md) | [故事版](to-2026/286_Word2Vec_2013/Word2Vec_2013_storytelling.html) | [图解](to-2026/286_Word2Vec_2013/illustrated/word2vec-illustrated.md) |
| 287 | [Bahdanau Attention](to-2026/287_Bahdanau_Attention_2014/287_Bahdanau_Attention_2014_原理.md) | [故事版](to-2026/287_Bahdanau_Attention_2014/Bahdanau_Attention_2014_storytelling.html) | [图解](to-2026/287_Bahdanau_Attention_2014/illustrated/bahdanau-attention-illustrated.md) |
| 288 | [Seq2Seq](to-2026/288_Seq2Seq_2014/288_Seq2Seq_2014_原理.md) | [故事版](to-2026/288_Seq2Seq_2014/Seq2Seq_2014_storytelling.html) | [图解](to-2026/288_Seq2Seq_2014/illustrated/seq2seq-illustrated.md) |

S01 已全部做成全套。GPT-4 技术报告对架构、数据和训练细节披露有限，图解与故事版只讲报告公开的证据。

### S02 基础架构

从输入分词、Transformer 内部的归一化、前馈与位置编码，到利用输出分布做知识蒸馏。替代与混合路线见 S03。S02 已全部做成全套。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2015-03-09 | 346 | [Knowledge Distillation](to-2026/346_Knowledge_Distillation_2015/346_Knowledge_Distillation_2015_原理.md) | 提高温度，让学生从教师的次选答案中学习类别关系 | ✅ 全套 |
| 2015-08-31 | 345 | [BPE](to-2026/345_BPE_2015/345_BPE_2015_原理.md) | 按频率合并相邻符号，用有限词表表示新词 | ✅ 全套 |
| 2016-07-21 | 347 | [LayerNorm](to-2026/347_LayerNorm_2016/347_LayerNorm_2016_原理.md) | 每个样本沿特征维独立计算均值与方差，让循环网络逐步归一化 | ✅ 全套 |
| 2020-02-12 | 98 | ★ [Pre-LN 分析](to-2026/98_Pre_LN_2020/98_Pre_LN_2020_原理.md) | Pre-LN 为什么好训 | ✅ 全套 |
| 2020-02-12 | 99 | ★ [GLU Variants](to-2026/99_GLU_Variants_2020/99_GLU_Variants_2020_原理.md) | SwiGLU 出处 | ✅ 全套 |
| 2021-04-20 | 09 | ★ [RoFormer / RoPE](to-2026/09_RoFormer_RoPE_2021/09_RoFormer_RoPE_2021_原理.md) | 旋转位置编码 | ✅ 全套 |

相关：[Transformer](to-2026/00_Transformer_2017/00_Transformer_2017_原理.md)（S01）、[Mamba](to-2026/29_Mamba_2023_原理.md)（S03）

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 346 | [Knowledge Distillation](to-2026/346_Knowledge_Distillation_2015/346_Knowledge_Distillation_2015_原理.md) | [故事版](to-2026/346_Knowledge_Distillation_2015/Knowledge_Distillation_2015_storytelling.html) | [图解](to-2026/346_Knowledge_Distillation_2015/illustrated/knowledge-distillation-illustrated.md) |
| 345 | [BPE](to-2026/345_BPE_2015/345_BPE_2015_原理.md) | [故事版](to-2026/345_BPE_2015/BPE_2015_storytelling.html) | [图解](to-2026/345_BPE_2015/illustrated/bpe-illustrated.md) |
| 347 | [LayerNorm](to-2026/347_LayerNorm_2016/347_LayerNorm_2016_原理.md) | [故事版](to-2026/347_LayerNorm_2016/LayerNorm_2016_storytelling.html) | [图解](to-2026/347_LayerNorm_2016/illustrated/layernorm-illustrated.md) |
| 98 | [Pre-LN 分析](to-2026/98_Pre_LN_2020/98_Pre_LN_2020_原理.md) | [故事版](to-2026/98_Pre_LN_2020/Pre_LN_2020_storytelling.html) | [图解](to-2026/98_Pre_LN_2020/illustrated/pre-ln-illustrated.md) |
| 99 | [GLU Variants](to-2026/99_GLU_Variants_2020/99_GLU_Variants_2020_原理.md) | [故事版](to-2026/99_GLU_Variants_2020/GLU_Variants_2020_storytelling.html) | [图解](to-2026/99_GLU_Variants_2020/illustrated/glu-variants-illustrated.md) |
| 09 | [RoFormer / RoPE](to-2026/09_RoFormer_RoPE_2021/09_RoFormer_RoPE_2021_原理.md) | [故事版](to-2026/09_RoFormer_RoPE_2021/RoFormer_RoPE_2021_storytelling.html) | [图解](to-2026/09_RoFormer_RoPE_2021/illustrated/roformer-rope-illustrated.md) |

### S03 Transformer 之外的架构

状态空间模型（SSM）、线性注意力 / 现代 RNN、混合架构与扩散语言模型：想绕开注意力随长度平方增长的代价，或者换掉逐 token 自回归。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-06-29 | 215 | ★ [Linear Transformers（Transformers are RNNs）](https://arxiv.org/abs/2006.16236) | 线性注意力 = RNN | ⬜ 未开始 |
| 2021-10-31 | 216 | ★ [S4](https://arxiv.org/abs/2111.00396) | 结构化状态空间 | ⬜ 未开始 |
| 2023-02-21 | 217 | [Hyena](https://arxiv.org/abs/2302.10866) | 长卷积替代注意力 | ⬜ 未开始 |
| 2023-05-22 | 218 | [RWKV](https://arxiv.org/abs/2305.13048) | 可并行训练的 RNN | ⬜ 未开始 |
| 2023-07-17 | 219 | [RetNet](https://arxiv.org/abs/2307.08621) | 保留机制：并行 / 循环 / 分块三种算法 | ⬜ 未开始 |
| 2023-12-01 | 29 | ★ [Mamba](to-2026/29_Mamba_2023_原理.md) | 选择性状态空间 | 📄 仅导读 |
| 2023-12-11 | 220 | [Gated Linear Attention](https://arxiv.org/abs/2312.06635) | 带门控的线性注意力与硬件高效训练 | ⬜ 未开始 |
| 2024-03-28 | 221 | [Jamba](https://arxiv.org/abs/2403.19887) | Transformer + Mamba + MoE 混合 | ⬜ 未开始 |
| 2024-05-07 | 222 | [xLSTM](https://arxiv.org/abs/2405.04517) | LSTM 的现代改造 | ⬜ 未开始 |
| 2024-05-31 | 223 | ★ [Mamba-2](https://arxiv.org/abs/2405.21060) | SSM 与注意力的对偶 | ⬜ 未开始 |
| 2024-06-10 | 224 | [DeltaNet（并行化 Delta Rule）](https://arxiv.org/abs/2406.06484) | delta 规则的线性注意力 | ⬜ 未开始 |
| 2024-12-09 | 225 | ★ [Gated DeltaNet](https://arxiv.org/abs/2412.06464) | 门控 + delta 规则 | ⬜ 未开始 |
| 2024-12-31 | 226 | [Titans](https://arxiv.org/abs/2501.00663) | 测试时学习的神经长期记忆 | ⬜ 未开始 |
| 2025-01-14 | 227 | [MiniMax-01](https://arxiv.org/abs/2501.08313) | lightning attention 混合架构的大规模落地 | ⬜ 未开始 |
| 2025-02-14 | 228 | [LLaDA](https://arxiv.org/abs/2502.09992) | 扩散式语言模型 | ⬜ 未开始 |
| 2025-09-11 | 317 | [LLM-JEPA](https://arxiv.org/abs/2509.14252) | 在 next-token 损失之外，加一项嵌入空间里的视图预测 | ⬜ 未开始 |
| 2025-10-30 | 229 | ★ [Kimi Linear](https://arxiv.org/abs/2510.26692) | KDA 线性注意力混合架构 | ⬜ 未开始 |
| 2026-04-14 | 185 | ★ [Nemotron 3 Super](https://arxiv.org/abs/2604.12374) | 混合 Mamba–Transformer + LatentMoE + NVFP4 | ⬜ 未开始 |
| 2026-08-31 | 199 | ★ [Qwen3.8-Next 架构设计](https://arxiv.org/abs/2608.30320) | Gated DeltaNet / 全注意力 3:1 混合的系统消融 | ⬜ 未开始 |
| 2026-12-16 | 336 | [PhaseJEPA](https://arxiv.org/abs/2612.26644) | 通过旋转频谱相位，从不规则采样的多变量序列预测任意未来时刻的状态 | ⬜ 未开始 |

相关：[Mixtral](to-2026/27_Mixtral_2024_原理.md)（S06）、[Nemotron 3.5 Super / Lightning](https://arxiv.org/abs/2610.38095)（S07）、[NSA](to-2026/119_NSA_2025/119_NSA_2025_原理.md)（S08）

建议顺序：先读 Linear Transformers 和 S4 建立两条源头，再读 Mamba → Mamba-2 看两者怎样汇合；Gated DeltaNet、Kimi Linear、Qwen3.8-Next 是 2025—2026 年混合架构的主线。
## 二、大模型训练篇

### S04 规模规律与数据

模型该多大、数据该多少、该怎么洗。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-01-23 | 06 | ★ [Scaling Laws](to-2026/06_Scaling_Laws_2020_原理.md) | 规模可预测 | 📄 仅导读 |
| 2020-12-31 | 37 | [The Pile](to-2026/37_The_Pile_2020_原理.md) | 开放预训练语料 | 📄 仅导读 |
| 2022-03-29 | 12 | ★ [Chinchilla](to-2026/12_Chinchilla_2022_原理.md) | 参数与数据配比 | 📄 仅导读 |
| 2022-06-15 | 102 | ★ [Emergent Abilities](https://arxiv.org/abs/2206.07682) | 涌现之说 | ⬜ 未开始 |
| 2023-04-28 | 108 | ★ [Mirage](https://arxiv.org/abs/2304.15004) | 涌现的反方 | ⬜ 未开始 |
| 2023-06-20 | 110 | [phi-1](https://arxiv.org/abs/2306.11644) | 教科书级数据 | ⬜ 未开始 |
| 2024-06-25 | 117 | ★ [FineWeb](https://arxiv.org/abs/2406.17557) | 网页数据清洗 | ⬜ 未开始 |
| 2026-07-10 | 193 | [Index SLM](https://arxiv.org/abs/2607.09885) | 小模型训练配方的受控实验 | ⬜ 未开始 |

### S05 训练系统与优化器

优化器怎样更新参数，一张卡放不下时怎么训，以及把模型权重本身当数据来学习（权重空间学习：预测、生成、加速训练）。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2014-12-22 | 289 | [Adam](to-2026/289_Adam_2014/289_Adam_2014_原理.md) | 一阶、二阶矩加偏差校正，大模型训练默认优化器的基础 | ✅ 全套 |
| 2016-09-27 | 290 | [HyperNetworks](to-2026/290_HyperNetworks_2016/290_HyperNetworks_2016_原理.md) | 用一个网络生成另一个网络的权重 | ✅ 全套 |
| 2017-10-10 | 124 | [Mixed Precision Training](https://arxiv.org/abs/1710.03740) | 半精度训练 | ⬜ 未开始 |
| 2018-11-16 | 126 | [GPipe](https://arxiv.org/abs/1811.06965) | 流水线并行 | ⬜ 未开始 |
| 2019-09-17 | 40 | ★ [Megatron-LM](to-2026/40_Megatron_LM_2019_原理.md) | 张量并行 | 📄 仅导读 |
| 2019-10-04 | 41 | ★ [ZeRO](to-2026/41_ZeRO_2019_原理.md) | 状态分片 | 📄 仅导读 |
| 2023-01-30 | 291 | [DWSNets](https://arxiv.org/abs/2301.12780) | 对权重排列对称性等变的架构 | ⬜ 未开始 |
| 2023-02-27 | 292 | [Neural Functionals（NFN）](https://arxiv.org/abs/2302.14040) | 以权重为输入的置换等变网络 | ⬜ 未开始 |
| 2023-03-07 | 293 | [GHN-3](https://arxiv.org/abs/2303.04143) | 用 Transformer 为任意 ImageNet 模型预测初始参数 | ⬜ 未开始 |
| 2023-04-21 | 153 | [PyTorch FSDP](https://arxiv.org/abs/2304.11277) | 全分片数据并行 | ⬜ 未开始 |
| 2024-02-20 | 294 | [Neural Network Diffusion（p-diff）](https://arxiv.org/abs/2402.13144) | 用扩散模型生成网络参数 | ⬜ 未开始 |
| 2024-06-14 | 295 | [SANE](https://arxiv.org/abs/2406.09997) | 按 token 序列学习权重表示，可扩展到大模型 | ⬜ 未开始 |
| 2024-09-06 | 296 | [NiNo](https://arxiv.org/abs/2409.04434) | 预测未来权重，加速 Adam 训练 | ⬜ 未开始 |
| 2025-02-24 | 120 | ★ [Moonlight / Muon](https://arxiv.org/abs/2502.16982) | Muon 优化器 | ⬜ 未开始 |
| 2025-10-02 | 297 | [HuggingSANE](https://arxiv.org/abs/2510.02096) | 直接用 Hugging Face 上的公开模型学权重表示 | ⬜ 未开始 |
| 2026-03-10 | 298 | [A Survey of Weight Space Learning](https://arxiv.org/abs/2603.10090) | 权重空间学习综述：理解、表示与生成 | ⬜ 未开始 |
| 2026-12-08 | 299 | [Theta](https://weightspacelabs.ai/theta/) | 在 5 万个模型的权重上训练的基础模型（博客，无论文） | ⬜ 未开始 |

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 289 | [Adam](to-2026/289_Adam_2014/289_Adam_2014_原理.md) | [故事版](to-2026/289_Adam_2014/Adam_2014_storytelling.html) | [图解](to-2026/289_Adam_2014/illustrated/adam-illustrated.md) |
| 290 | [HyperNetworks](to-2026/290_HyperNetworks_2016/290_HyperNetworks_2016_原理.md) | [故事版](to-2026/290_HyperNetworks_2016/HyperNetworks_2016_storytelling.html) | [图解](to-2026/290_HyperNetworks_2016/illustrated/hypernetworks-illustrated.md) |

### S06 MoE 混合专家

参数很多，每次只激活一部分。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-01-23 | 91 | ★ [Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538) | 稀疏激活的起点 | ⬜ 未开始 |
| 2020-06-30 | 100 | ★ [GShard](https://arxiv.org/abs/2006.16668) | MoE 遇上 Transformer | ⬜ 未开始 |
| 2021-01-11 | 16 | ★ [Switch Transformer](to-2026/16_Switch_Transformer_2021_原理.md) | 简化 MoE 路由 | 📄 仅导读 |
| 2024-01-08 | 27 | ★ [Mixtral](to-2026/27_Mixtral_2024_原理.md) | 开放 MoE | 📄 仅导读 |
| 2024-01-11 | 113 | ★ [DeepSeekMoE](to-2026/113_DeepSeekMoE_2024/113_DeepSeekMoE_2024_原理.md) | 细粒度专家加共享专家，DeepSeek-V2/V3 的 MoE 基础 | ✅ 全套 |

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 113 | [DeepSeekMoE](to-2026/113_DeepSeekMoE_2024/113_DeepSeekMoE_2024_原理.md) | [故事版](to-2026/113_DeepSeekMoE_2024/DeepSeekMoE_2024_storytelling.html) | [图解](to-2026/113_DeepSeekMoE_2024/illustrated/deepseekmoe-illustrated.md) |

相关：[DeepSeek-V2](to-2026/49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md)（S07）、[DeepSeek-V3](to-2026/50_DeepSeek_V3_2024/50_DeepSeek_V3_2024_原理.md)（S07）、[Kimi K2](https://arxiv.org/abs/2507.20534)（S07）

### S07 大模型技术报告

把前面的零件组装成完整模型。按模型系列分组，组内按首次公开日期排列，系列按各自第一篇报告的日期排列；只有一篇报告的模型归入“其他”。只收在 arXiv 上公开的整模型报告；Claude、Grok、Llama 4、Mistral Large、ERNIE 4.5 等只有博客、模型卡或 PDF 的不收。

**GLM**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-03-18 | 260 | [GLM](https://arxiv.org/abs/2103.10360) | 自回归空白填充，统一理解与生成 | ⬜ 未开始 |
| 2022-10-05 | 232 | [GLM-130B](https://arxiv.org/abs/2210.02414) | 中英双语千亿模型与 INT4 推理 | ⬜ 未开始 |
| 2024-06-18 | 247 | [ChatGLM](https://arxiv.org/abs/2406.12793) | GLM-130B 到 GLM-4 的模型家族 | ⬜ 未开始 |
| 2025-08-08 | 254 | [GLM-4.5](https://arxiv.org/abs/2508.06471) | Agent、推理、代码一体的 MoE | ⬜ 未开始 |
| 2026-02-17 | 257 | [GLM-5](https://arxiv.org/abs/2602.15763) | 从 vibe coding 到 Agent 工程 | ⬜ 未开始 |

**PaLM**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-04-05 | 13 | ★ [PaLM](to-2026/13_PaLM_2022_原理.md) | 超大规模训练 | 📄 仅导读 |
| 2023-05-17 | 234 | [PaLM 2](https://arxiv.org/abs/2305.10403) | 更小模型 + 更多数据 + 多语言 | ⬜ 未开始 |

**Llama**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2023-02-27 | 15 | ★ [LLaMA](to-2026/15_LLaMA_2023_原理.md) | 开放基础模型 | 📄 仅导读 |
| 2023-07-18 | 235 | ★ [Llama 2](https://arxiv.org/abs/2307.09288) | 开放的对话模型与 RLHF 全流程 | ⬜ 未开始 |
| 2024-07-31 | 59 | ★ [The Llama 3 Herd of Models](to-2026/59_Llama3_2024_原理.md) | 开放模型全流程 | 📄 仅导读 |

**Qwen**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2023-09-28 | 237 | [Qwen](https://arxiv.org/abs/2309.16609) | 通义千问第一代 | ⬜ 未开始 |
| 2024-07-15 | 248 | [Qwen2](https://arxiv.org/abs/2407.10671) | 全尺寸开放模型族 | ⬜ 未开始 |
| 2024-12-19 | 252 | [Qwen2.5](https://arxiv.org/abs/2412.15115) | 18T token 预训练与多阶段后训练 | ⬜ 未开始 |
| 2025-05-14 | 62 | ★ [Qwen3](to-2026/62_Qwen3_2025_原理.md) | 混合思考 | 📄 仅导读 |
| 2026-04-17 | 365 | [Qwen3.5-Omni](https://arxiv.org/abs/2604.15804) | Thinker 与 Talker 均采用混合注意力 MoE，ARIA 动态对齐文本与语音单元，改善流式合成 | ⬜ 未开始 |
| 2026-09-22 | 366 | [Qwen3.8-Omni](https://arxiv.org/abs/2609.25611) | 以 Qwen3.8-Next 为基础，将上下文扩展到百万 token，支持长音视频翻译与剪辑 | ⬜ 未开始 |

相关：[Qwen2-VL](https://arxiv.org/abs/2409.12191)（S18）、[Qwen3-Coder-Next](https://arxiv.org/abs/2603.00729)（S15）、[Qwen-Image-2.0](https://arxiv.org/abs/2605.10730)（S19）、[Qwen-VLA](https://arxiv.org/abs/2605.30280)（S24）、[Qwen3.8-Next 架构设计](https://arxiv.org/abs/2608.30320)（S03）

世界模型与机器人相关论文　[Qwen-RobotWorld](https://arxiv.org/abs/2606.17030)（S24）、[Qwen-RobotManip](https://arxiv.org/abs/2606.17846)（S24）、[Qwen-RobotNav](https://arxiv.org/abs/2606.18112)（S24）、[Qwen-AgentWorld](https://arxiv.org/abs/2606.24597)（S15）

2026 年专题延伸阅读（不计入编号）

- 多模态检索与生成　[Qwen3-VL-Embedding 与 Qwen3-VL-Reranker](https://arxiv.org/abs/2601.04720) · [Qwen-SVG](https://arxiv.org/abs/2612.15631)
- 语音与音乐　[Qwen3-TTS](https://arxiv.org/abs/2601.15621) · [Qwen3-ASR](https://arxiv.org/abs/2601.21337) · [Qwen-Music](https://arxiv.org/abs/2607.11699)
- 图像模型与训练　[Qwen-Image-VAE-2.0](https://arxiv.org/abs/2605.13565) · [Qwen-Image-Flash](https://arxiv.org/abs/2606.03746) · [Qwen-Image-2.0-RL](https://arxiv.org/abs/2606.27608) · [Qwen-Image-2.1](https://arxiv.org/abs/2612.18943)
- 图像生成与提示词　[Qwen-Image-Agent](https://arxiv.org/abs/2606.26907) · [Qwen-Image-PE](https://arxiv.org/abs/2610.33472)
- 智能体训练　[QwenGyre](https://arxiv.org/abs/2609.33848)
- 自动驾驶　[Qwen-Drive-1.0](https://arxiv.org/abs/2609.00111)

**Mistral**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2023-10-10 | 48 | ★ [Mistral 7B](to-2026/48_Mistral_7B_2023_原理.md) | 小模型工程设计 | 📄 仅导读 |
| 2025-06-12 | 273 | [Magistral](https://arxiv.org/abs/2506.10910) | Mistral 首个推理模型与 RL 流程 | ⬜ 未开始 |
| 2026-01-13 | 283 | [Ministral 3](https://arxiv.org/abs/2601.08584) | 级联蒸馏的 3B / 8B / 14B 小模型 | ⬜ 未开始 |

相关：[Mixtral](to-2026/27_Mixtral_2024_原理.md)（S06）

**Gemini**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2023-12-19 | 28 | [Gemini](to-2026/28_Gemini_2023_原理.md) | 原生多模态 | 📄 仅导读 |
| 2024-03-08 | 241 | [Gemini 1.5](https://arxiv.org/abs/2403.05530) | 百万 token 上下文的多模态 MoE | ⬜ 未开始 |
| 2025-07-07 | 275 | [Gemini 2.5](https://arxiv.org/abs/2507.06261) | 推理、多模态、长上下文与 Agent | ⬜ 未开始 |

**DeepSeek**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-01-05 | 239 | [DeepSeek LLM](to-2026/239_DeepSeek_LLM_2024/239_DeepSeek_LLM_2024_原理.md) | 超参数与规模规律的重新拟合 | ✅ 全套 |
| 2024-05-07 | 49 | ★ [DeepSeek-V2](to-2026/49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md) | MLA + MoE | ✅ 全套 |
| 2024-12-27 | 50 | ★ [DeepSeek-V3](to-2026/50_DeepSeek_V3_2024/50_DeepSeek_V3_2024_原理.md) | 低成本超大 MoE | ✅ 全套 |
| 2025-12-02 | 256 | [DeepSeek-V3.2](to-2026/256_DeepSeek_V3_2_2025/256_DeepSeek_V3_2_2025_原理.md) | DeepSeek 稀疏注意力 + 大规模 RL | ✅ 全套 |
| 2026-04-26 | 258 | ★ [DeepSeek-V4](to-2026/258_DeepSeek_V4_2026/258_DeepSeek_V4_2026_原理.md) | 高效的百万 token 上下文 | ✅ 全套 |

相关：[DeepSeekMoE](to-2026/113_DeepSeekMoE_2024/113_DeepSeekMoE_2024_原理.md)（S06）、[DeepSeekMath](to-2026/57_DeepSeekMath_2024/57_DeepSeekMath_2024_原理.md)（S13）、[DeepSeek-R1](to-2026/30_DeepSeek_R1_2025/30_DeepSeek_R1_2025_原理.md)（S13）、[NSA](to-2026/119_NSA_2025/119_NSA_2025_原理.md)（S08）、[DeepSeek-V4.1-Flash](to-2026/201_DeepSeek_V4_1_Flash_2026/201_DeepSeek_V4_1_Flash_2026_原理.md)（S08）

**OLMo**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-02-01 | 39 | [OLMo](to-2026/39_OLMo_2024_原理.md) | 全开放语言模型 | 📄 仅导读 |
| 2024-12-31 | 253 | [OLMo 2](https://arxiv.org/abs/2501.00656) | 全开放模型的第二代训练配方 | ⬜ 未开始 |
| 2025-12-15 | 280 | [Olmo 3](https://arxiv.org/abs/2512.13961) | 全开放模型第三代，含 Think 版本 | ⬜ 未开始 |

相关：[Tülu 3](https://arxiv.org/abs/2411.15124)（S12）

**Nemotron**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-02-26 | 261 | [Nemotron-4 15B](https://arxiv.org/abs/2402.16819) | 8T token 训练的多语言 15B 模型 | ⬜ 未开始 |
| 2024-06-17 | 246 | [Nemotron-4 340B](https://arxiv.org/abs/2406.11704) | 合成数据驱动的对齐 | ⬜ 未开始 |
| 2025-04-04 | 267 | [Nemotron-H](https://arxiv.org/abs/2504.03624) | 混合 Mamba–Transformer 模型族 | ⬜ 未开始 |
| 2025-05-02 | 269 | [Llama-Nemotron](https://arxiv.org/abs/2505.00949) | 基于 Llama 的高效推理模型 | ⬜ 未开始 |
| 2025-12-24 | 282 | [Nemotron 3](https://arxiv.org/abs/2512.20856) | Nano / Super / Ultra 开放模型族 | ⬜ 未开始 |
| 2026-10-28 | 212 | [Nemotron 3.5 Super / Lightning](https://arxiv.org/abs/2610.38095) | 混合 Mamba–Transformer MoE 的完整后训练与部署 | ⬜ 未开始 |

相关：[Nemotron 3 Super](https://arxiv.org/abs/2604.12374)（S03）

**Gemma**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-03-13 | 242 | [Gemma](https://arxiv.org/abs/2403.08295) | Gemini 技术下的轻量开放模型 | ⬜ 未开始 |
| 2024-07-31 | 249 | [Gemma 2](https://arxiv.org/abs/2408.00118) | 蒸馏训练的小模型 | ⬜ 未开始 |
| 2025-03-25 | 87 | [Gemma 3](to-2026/87_Gemma_3_2025_原理.md) | 轻量多模态开放模型 | 📄 仅导读 |
| 2026-07-02 | 259 | [Gemma 4](https://arxiv.org/abs/2607.02770) | Gemma 系列第四代 | ⬜ 未开始 |

**Phi**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-04-22 | 245 | [Phi-3](https://arxiv.org/abs/2404.14219) | 能在手机上跑的小模型 | ⬜ 未开始 |
| 2024-12-12 | 251 | [Phi-4](https://arxiv.org/abs/2412.08905) | 以合成数据为核心的小模型 | ⬜ 未开始 |

相关：[phi-1](https://arxiv.org/abs/2306.11644)（S04）、[Phi-4-reasoning-vision-15B](https://arxiv.org/abs/2603.03975)（S18）

**Apple Intelligence**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-07-29 | 263 | [Apple Intelligence Foundation Language Models](https://arxiv.org/abs/2407.21075) | 端侧 3B + 云端模型 | ⬜ 未开始 |
| 2025-07-17 | 276 | [Apple Intelligence Foundation Language Models 2025](https://arxiv.org/abs/2507.13575) | PT-MoE 架构与多语言 | ⬜ 未开始 |

**Hunyuan**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2024-11-04 | 250 | [Hunyuan-Large](https://arxiv.org/abs/2411.02265) | 开放的大型 MoE | ⬜ 未开始 |
| 2025-05-21 | 272 | [Hunyuan-TurboS](https://arxiv.org/abs/2505.15431) | Mamba–Transformer 混合 + 自适应 CoT | ⬜ 未开始 |

相关：[HunyuanVideo](https://arxiv.org/abs/2412.03603)（S20）

**Ling**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2025-03-07 | 264 | [Ling](https://arxiv.org/abs/2503.05139) | 不用高端 GPU 训练 300B MoE | ⬜ 未开始 |
| 2025-10-25 | 279 | [Ling 2.0](https://arxiv.org/abs/2510.22115) | 万亿参数的开放推理基础模型 | ⬜ 未开始 |

**MiMo**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2025-05-12 | 271 | [MiMo](https://arxiv.org/abs/2505.07608) | 7B 模型从预训练到后训练挖掘推理能力 | ⬜ 未开始 |
| 2026-01-06 | 175 | ★ [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780) | 混合注意力 + MTP + 多教师蒸馏 | ⬜ 未开始 |

相关：[MiMo-V2.6](https://arxiv.org/abs/2610.11959)（S13）

**MiniMax**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2025-06-16 | 274 | [MiniMax-M1](https://arxiv.org/abs/2506.13585) | lightning attention 下高效扩展测试时计算 | ⬜ 未开始 |

相关：[MiniMax-01](https://arxiv.org/abs/2501.08313)（S03）

**Step**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2025-07-25 | 277 | [Step-3](https://arxiv.org/abs/2507.19427) | 模型与系统协同设计，降低解码成本 | ⬜ 未开始 |
| 2026-02-11 | 285 | [Step 3.5 Flash](https://arxiv.org/abs/2602.10604) | 11B 激活参数的开放前沿模型 | ⬜ 未开始 |

**Kimi**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2025-07-28 | 121 | ★ [Kimi K2](https://arxiv.org/abs/2507.20534) | 面向 Agent 的开放 MoE | ⬜ 未开始 |
| 2026-02-02 | 177 | ★ [Kimi K2.5](https://arxiv.org/abs/2602.02276) | 视觉 Agent 与并行 Agent Swarm | ⬜ 未开始 |

相关：[Kimi k1.5](to-2026/60_Kimi_k1.5_2025_原理.md)（S13）、[Moonlight / Muon](https://arxiv.org/abs/2502.16982)（S05）、[Kimi Linear](https://arxiv.org/abs/2510.26692)（S03）

**GPT**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2025-08-08 | 255 | [gpt-oss](https://arxiv.org/abs/2508.10925) | OpenAI 的开放权重推理模型 | ⬜ 未开始 |
| 2025-12-19 | 281 | [GPT-5 System Card](https://arxiv.org/abs/2601.03267) | 快速模型与深度推理的路由（系统卡） | ⬜ 未开始 |

相关：[GPT-3](to-2026/05_GPT3_2020/05_GPT3_2020_原理.md)（S01）、[InstructGPT](to-2026/10_InstructGPT_2022/10_InstructGPT_2022_原理.md)（S01）、[GPT-4 Technical Report](to-2026/56_GPT4_2023/56_GPT4_2023_原理.md)（S01）

**其他**

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-12-08 | 230 | [Gopher](https://arxiv.org/abs/2112.11446) | 2800 亿参数与大规模能力分析 | ⬜ 未开始 |
| 2022-05-02 | 231 | [OPT](https://arxiv.org/abs/2205.01068) | 复现 GPT-3 级别的开放模型与训练日志 | ⬜ 未开始 |
| 2022-11-09 | 233 | [BLOOM](https://arxiv.org/abs/2211.05100) | 开放协作的多语言 176B 模型 | ⬜ 未开始 |
| 2023-09-19 | 236 | [Baichuan 2](https://arxiv.org/abs/2309.10305) | 中文开放基础模型 | ⬜ 未开始 |
| 2023-11-28 | 238 | [Falcon](https://arxiv.org/abs/2311.16867) | 以网页数据为主的开放模型 | ⬜ 未开始 |
| 2024-03-07 | 240 | [Yi](https://arxiv.org/abs/2403.04652) | 数据质量优先的开放模型 | ⬜ 未开始 |
| 2024-03-26 | 243 | [InternLM2](https://arxiv.org/abs/2403.17297) | 中文开放模型的完整训练流程 | ⬜ 未开始 |
| 2024-04-09 | 244 | [MiniCPM](https://arxiv.org/abs/2404.06395) | 小模型与 WSD 学习率调度 | ⬜ 未开始 |
| 2024-04-18 | 262 | [Reka Core / Flash / Edge](https://arxiv.org/abs/2404.12387) | 三档多模态语言模型 | ⬜ 未开始 |
| 2025-03-17 | 265 | [Amazon Nova](https://arxiv.org/abs/2506.12103) | 多模态模型族的技术报告与模型卡 | ⬜ 未开始 |
| 2025-04-01 | 266 | [Command A](https://arxiv.org/abs/2504.00698) | 面向企业 RAG 与工具调用 | ⬜ 未开始 |
| 2025-04-10 | 268 | [Seed1.5-Thinking](https://arxiv.org/abs/2504.13914) | 用 RL 训练的 MoE 思考模型 | ⬜ 未开始 |
| 2025-05-07 | 270 | [Pangu Ultra MoE](https://arxiv.org/abs/2505.04519) | 在昇腾 NPU 上训练大 MoE | ⬜ 未开始 |
| 2025-09-01 | 278 | [LongCat-Flash](https://arxiv.org/abs/2509.01322) | 零计算专家的动态激活 MoE | ⬜ 未开始 |
| 2026-02-04 | 284 | [ERNIE 5.0](https://arxiv.org/abs/2602.04705) | 原生多模态大模型 | ⬜ 未开始 |
| 2026-11-16 | 213 | ★ [K2-Horizon](https://arxiv.org/abs/2611.21003) | 0.9B—375B 全开源模型族 | ⬜ 未开始 |

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 239 | [DeepSeek LLM](to-2026/239_DeepSeek_LLM_2024/239_DeepSeek_LLM_2024_原理.md) | [故事版](to-2026/239_DeepSeek_LLM_2024/DeepSeek_LLM_2024_storytelling.html) | [图解](to-2026/239_DeepSeek_LLM_2024/illustrated/deepseek-llm-illustrated.md) |
| 49 | [DeepSeek-V2](to-2026/49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md) | [故事版](to-2026/49_DeepSeek_V2_2024/DeepSeek_V2_2024_storytelling.html) | [图解](to-2026/49_DeepSeek_V2_2024/illustrated/deepseek-v2-illustrated.md) |
| 50 | [DeepSeek-V3](to-2026/50_DeepSeek_V3_2024/50_DeepSeek_V3_2024_原理.md) | [故事版](to-2026/50_DeepSeek_V3_2024/DeepSeek_V3_2024_storytelling.html) | [图解](to-2026/50_DeepSeek_V3_2024/illustrated/deepseek-v3-illustrated.md) |
| 256 | [DeepSeek-V3.2](to-2026/256_DeepSeek_V3_2_2025/256_DeepSeek_V3_2_2025_原理.md) | [故事版](to-2026/256_DeepSeek_V3_2_2025/DeepSeek_V3_2_2025_storytelling.html) | [图解](to-2026/256_DeepSeek_V3_2_2025/illustrated/deepseek-v3.2-illustrated.md) |
| 258 | [DeepSeek-V4](to-2026/258_DeepSeek_V4_2026/258_DeepSeek_V4_2026_原理.md) | [故事版](to-2026/258_DeepSeek_V4_2026/DeepSeek_V4_2026_storytelling.html) | [图解](to-2026/258_DeepSeek_V4_2026/illustrated/deepseek-v4-illustrated.md) |

## 三、效率篇

### S08 高效注意力与长上下文

KV cache、注意力核与更长的窗口。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2019-01-09 | 127 | [Transformer-XL](https://arxiv.org/abs/1901.02860) | 跨段记忆 | ⬜ 未开始 |
| 2019-11-06 | 94 | ★ [Multi-Query Attention](https://arxiv.org/abs/1911.02150) | KV cache 压缩起点 | ⬜ 未开始 |
| 2021-08-27 | 136 | [ALiBi](https://arxiv.org/abs/2108.12409) | 线性位置偏置 | ⬜ 未开始 |
| 2022-05-27 | 14 | ★ [FlashAttention](to-2026/14_FlashAttention_2022_原理.md) | IO 感知注意力 | 📄 仅导读 |
| 2023-05-22 | 44 | ★ [GQA](to-2026/44_GQA_2023_原理.md) | 分组共享 K/V | 📄 仅导读 |
| 2023-07-06 | 69 | [Lost in the Middle](to-2026/69_Lost_in_the_Middle_2023_原理.md) | 长上下文用不好中间 | 📄 仅导读 |
| 2023-07-17 | 46 | [FlashAttention-2](to-2026/46_FlashAttention2_2023_原理.md) | 更快的注意力核 | 📄 仅导读 |
| 2023-08-31 | 111 | ★ [YaRN](https://arxiv.org/abs/2309.00071) | 扩展上下文 | ⬜ 未开始 |
| 2023-10-03 | 155 | [Ring Attention](https://arxiv.org/abs/2310.01889) | 跨设备环形注意力 | ⬜ 未开始 |
| 2025-02-16 | 119 | ★ [NSA](to-2026/119_NSA_2025/119_NSA_2025_原理.md) | 原生稀疏注意力 | ✅ 全套 |
| 2026-09-17 | 201 | ★ [DeepSeek-V4.1-Flash](to-2026/201_DeepSeek_V4_1_Flash_2026/201_DeepSeek_V4_1_Flash_2026_原理.md) | 百万上下文下的 KV cache 压缩 | ✅ 全套 |

相关：[RoFormer / RoPE](to-2026/09_RoFormer_RoPE_2021/09_RoFormer_RoPE_2021_原理.md)（S02）、[DeepSeek-V2](to-2026/49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md)（S07）、[DeepSeek-V4](to-2026/258_DeepSeek_V4_2026/258_DeepSeek_V4_2026_原理.md)（S07）

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 119 | [NSA](to-2026/119_NSA_2025/119_NSA_2025_原理.md) | [故事版](to-2026/119_NSA_2025/NSA_2025_storytelling.html) | [图解](to-2026/119_NSA_2025/illustrated/nsa-illustrated.md) |
| 201 | [DeepSeek-V4.1-Flash](to-2026/201_DeepSeek_V4_1_Flash_2026/201_DeepSeek_V4_1_Flash_2026_原理.md) | [故事版](to-2026/201_DeepSeek_V4_1_Flash_2026/DeepSeek_V4_1_Flash_2026_storytelling.html) | [图解](to-2026/201_DeepSeek_V4_1_Flash_2026/illustrated/deepseek-v4-1-flash-illustrated.md) |

### S09 推理加速与服务（Inference）

同一个模型，怎样更快、更省地提供服务。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-07 | 103 | ★ [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) | 连续批处理 | ⬜ 未开始 |
| 2022-11-30 | 43 | ★ [Speculative Decoding](to-2026/43_Speculative_Decoding_2022_原理.md) | 草稿 + 验证 | 📄 仅导读 |
| 2023-09-12 | 47 | ★ [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) | KV 分页 | ⬜ 未开始 |
| 2023-12-12 | 159 | [SGLang](https://arxiv.org/abs/2312.07104) | 前缀复用与结构化生成 | ⬜ 未开始 |
| 2024-01-18 | 161 | [DistServe](https://arxiv.org/abs/2401.09670) | prefill / decode 分离 | ⬜ 未开始 |
| 2024-01-19 | 114 | [Medusa](https://arxiv.org/abs/2401.10774) | 多头并行解码 | ⬜ 未开始 |
| 2024-01-26 | 115 | [EAGLE](https://arxiv.org/abs/2401.15077) | 特征级草稿 | ⬜ 未开始 |

相关：[Multi-Query Attention](https://arxiv.org/abs/1911.02150)（S08）、[GQA](to-2026/44_GQA_2023_原理.md)（S08）、[FlashAttention](to-2026/14_FlashAttention_2022_原理.md)（S08）

### S10 量化

用更少的比特存权重、激活与 KV。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-08-15 | 144 | [LLM.int8()](https://arxiv.org/abs/2208.07339) | 8-bit 推理与离群特征 | ⬜ 未开始 |
| 2022-10-31 | 42 | ★ [GPTQ](to-2026/42_GPTQ_2022_原理.md) | 权重量化 | 📄 仅导读 |
| 2022-11-18 | 105 | [SmoothQuant](https://arxiv.org/abs/2211.10438) | 激活量化 | ⬜ 未开始 |
| 2023-06-01 | 45 | [AWQ](to-2026/45_AWQ_2023_原理.md) | 激活感知权重量化 | 📄 仅导读 |
| 2024-02-05 | 162 | [KIVI](https://arxiv.org/abs/2402.02750) | KV cache 2-bit 量化 | ⬜ 未开始 |
| 2024-02-27 | 165 | [BitNet b1.58](https://arxiv.org/abs/2402.17764) | 三值权重 | ⬜ 未开始 |

相关：[QLoRA](to-2026/24_QLoRA_2023_原理.md)（S11）

## 四、后训练篇

### S11 参数高效微调

只训练很小一部分参数。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2019-02-02 | 128 | [Adapter](https://arxiv.org/abs/1902.00751) | 插入小模块 | ⬜ 未开始 |
| 2021-01-01 | 132 | [Prefix-Tuning](https://arxiv.org/abs/2101.00190) | 学习连续前缀 | ⬜ 未开始 |
| 2021-06-17 | 17 | ★ [LoRA](to-2026/17_LoRA_2022_原理.md) | 低秩微调 | 📄 仅导读 |
| 2023-05-23 | 24 | ★ [QLoRA](to-2026/24_QLoRA_2023_原理.md) | 量化微调 | 📄 仅导读 |
| 2024-02-14 | 163 | [DoRA](https://arxiv.org/abs/2402.09353) | 方向与幅度分解 | ⬜ 未开始 |

### S12 指令微调与对齐

从会续写到会听指令。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-06-12 | 92 | ★ [RLHF](https://arxiv.org/abs/1706.03741) | 从人的比较中学奖励 | ⬜ 未开始 |
| 2017-07-20 | 93 | ★ [PPO](https://arxiv.org/abs/1707.06347) | RLHF 的优化算法 | ⬜ 未开始 |
| 2020-09-02 | 51 | ★ [Learning to Summarize from Human Feedback](to-2026/51_Learning_to_Summarize_from_Human_Feedback_2020_原理.md) | RLHF 用于语言模型 | 📄 仅导读 |
| 2021-09-03 | 08 | ★ [FLAN](to-2026/08_FLAN_2021_原理.md) | 指令微调 | 📄 仅导读 |
| 2022-10-19 | 104 | ★ [Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) | 奖励过度优化 | ⬜ 未开始 |
| 2022-12-15 | 19 | ★ [Constitutional AI](to-2026/19_Constitutional_AI_2023_原理.md) | AI 反馈 | 📄 仅导读 |
| 2022-12-20 | 22 | [Self-Instruct](to-2026/22_Self_Instruct_2023_原理.md) | 自生成指令 | 📄 仅导读 |
| 2023-05-18 | 109 | [LIMA](https://arxiv.org/abs/2305.11206) | 少而精的数据 | ⬜ 未开始 |
| 2023-05-29 | 23 | ★ [DPO](to-2026/23_DPO_2023_原理.md) | 不用 RM 的偏好优化 | 📄 仅导读 |
| 2024-11-22 | 118 | ★ [Tülu 3](https://arxiv.org/abs/2411.15124) | 开放后训练配方 | ⬜ 未开始 |

相关：[InstructGPT](to-2026/10_InstructGPT_2022/10_InstructGPT_2022_原理.md)（S01）、[Instruction Hierarchy](https://arxiv.org/abs/2404.13208)（S17）

### S13 思维推理（Reasoning）

从思维链到强化学习推理模型。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-10-27 | 53 | ★ [Training Verifiers](to-2026/53_Training_Verifiers_2021_原理.md) | 验证器与采样 | 📄 仅导读 |
| 2022-01-28 | 11 | ★ [Chain-of-Thought](to-2026/11_Chain_of_Thought_2022_原理.md) | 思维链 | 📄 仅导读 |
| 2022-03-21 | 18 | ★ [Self-Consistency](to-2026/18_Self_Consistency_2022_原理.md) | 多路径投票 | 📄 仅导读 |
| 2022-03-28 | 55 | [STaR](to-2026/55_STaR_2022_原理.md) | 推理自举 | 📄 仅导读 |
| 2023-05-17 | 26 | [Tree of Thoughts](to-2026/26_Tree_of_Thoughts_2023_原理.md) | 搜索多条思路 | 📄 仅导读 |
| 2023-05-31 | 25 | ★ [Let's Verify Step by Step](to-2026/25_Lets_Verify_Step_by_Step_2023_原理.md) | 过程监督 | 📄 仅导读 |
| 2024-02-05 | 57 | ★ [DeepSeekMath](to-2026/57_DeepSeekMath_2024/57_DeepSeekMath_2024_原理.md) | 120B 数学网页 + GRPO 首次提出 | ✅ 全套 |
| 2024-08-06 | 58 | ★ [Scaling LLM Test-Time Compute Optimally](to-2026/58_Scaling_Test_Time_Compute_2024_原理.md) | 推理时计算预算 | 📄 仅导读 |
| 2025-01-22 | 30 | ★ [DeepSeek-R1](to-2026/30_DeepSeek_R1_2025/30_DeepSeek_R1_2025_原理.md) | RL 训练推理模型 | ✅ 全套 |
| 2025-01-22 | 60 | [Kimi k1.5](to-2026/60_Kimi_k1.5_2025_原理.md) | 长 CoT 强化学习 | 📄 仅导读 |
| 2025-01-31 | 61 | ★ [s1](to-2026/61_s1_2025_原理.md) | 少量数据 + 预算 | 📄 仅导读 |
| 2025-03-18 | 86 | ★ [DAPO](to-2026/86_DAPO_2025_原理.md) | 开放推理 RL | 📄 仅导读 |
| 2025-04-18 | 88 | ★ [Limits of RLVR](to-2026/88_Limits_of_RLVR_2025_原理.md) | RLVR 的反方 | 📄 仅导读 |
| 2025-05-06 | 90 | [Absolute Zero](to-2026/90_Absolute_Zero_2025_原理.md) | 零数据自博弈 | 📄 仅导读 |
| 2026-06-10 | 191 | ★ [RACES（Verifiable Environments Are LEGO Bricks）](https://arxiv.org/abs/2606.12373) | 可递归组合的验证环境 | ⬜ 未开始 |
| 2026-08-06 | 195 | [U-OPSD](https://arxiv.org/abs/2608.06296) | 无监督 on-policy 自蒸馏 | ⬜ 未开始 |
| 2026-09-26 | 203 | [Training-Inference Mismatch](https://arxiv.org/abs/2609.32444) | 训推概率差与校准重要性采样 | ⬜ 未开始 |
| 2026-10-01 | 206 | [Sharpening Tax](https://arxiv.org/abs/2610.01509) | 后训练提升 pass@1、损失 pass@K | ⬜ 未开始 |
| 2026-10-08 | 208 | ★ [MiMo-V2.6](https://arxiv.org/abs/2610.11959) | 大规模 Agent RL 的扩展与稳定性 | ⬜ 未开始 |
| 2026-11-30 | 328 | [StepJEPA](https://arxiv.org/abs/2611.40377) | 在潜空间逐步预测推理状态，自主决定何时停止，按需把中间步骤解码成文字 | ⬜ 未开始 |
| 2026-12-21 | 357 | [Language-Reasoning JEPA（LR-JEPA）](https://arxiv.org/abs/2612.35332) | 把推导步骤当作动作，在潜空间预演候选推理路径，用剩余步数估计引导搜索 | ⬜ 未开始 |

相关：[Qwen3](to-2026/62_Qwen3_2025_原理.md)（S07）

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 57 | [DeepSeekMath](to-2026/57_DeepSeekMath_2024/57_DeepSeekMath_2024_原理.md) | [故事版](to-2026/57_DeepSeekMath_2024/DeepSeekMath_2024_storytelling.html) | [图解](to-2026/57_DeepSeekMath_2024/illustrated/deepseekmath-illustrated.md) |
| 30 | [DeepSeek-R1](to-2026/30_DeepSeek_R1_2025/30_DeepSeek_R1_2025_原理.md) | [故事版](to-2026/30_DeepSeek_R1_2025/DeepSeek_R1_2025_storytelling.html) | [图解](to-2026/30_DeepSeek_R1_2025/illustrated/deepseek-r1-illustrated.md) |

## 五、应用与评测篇

### S14 检索增强（RAG）

让模型用上参数之外的知识。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2019-08-27 | 35 | [Sentence-BERT](to-2026/35_Sentence_BERT_2019_原理.md) | 句向量 | 📄 仅导读 |
| 2020-02-10 | 129 | [REALM](https://arxiv.org/abs/2002.08909) | 检索进入预训练 | ⬜ 未开始 |
| 2020-04-10 | 36 | [DPR](to-2026/36_DPR_2020_原理.md) | 稠密检索 | 📄 仅导读 |
| 2020-05-22 | 07 | ★ [RAG](to-2026/07_RAG_2020_原理.md) | 检索增强 | 📄 仅导读 |
| 2021-12-08 | 137 | [RETRO](https://arxiv.org/abs/2112.04426) | 大规模语料检索 | ⬜ 未开始 |
| 2021-12-17 | 54 | [WebGPT](to-2026/54_WebGPT_2021_原理.md) | 浏览与引用 | 📄 仅导读 |
| 2023-10-17 | 71 | [Self-RAG](to-2026/71_Self_RAG_2023_原理.md) | 按需检索与自评 | 📄 仅导读 |
| 2024-04-24 | 167 | [GraphRAG](https://arxiv.org/abs/2404.16130) | 图结构摘要检索 | ⬜ 未开始 |
| 2025-03-12 | 85 | [Search-R1](to-2026/85_Search-R1_2025_原理.md) | 搜索 + RL | 📄 仅导读 |

### S15 Agent 与代码

调用工具、与环境交互、写代码。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-07-07 | 52 | ★ [Codex / HumanEval](to-2026/52_Codex_HumanEval_2021_原理.md) | 代码能力与 pass@k | 📄 仅导读 |
| 2022-10-06 | 21 | ★ [ReAct](to-2026/21_ReAct_2023_原理.md) | 推理与行动交替 | 📄 仅导读 |
| 2023-02-09 | 20 | ★ [Toolformer](to-2026/20_Toolformer_2023_原理.md) | 自学用工具 | 📄 仅导读 |
| 2023-03-20 | 65 | [Reflexion](to-2026/65_Reflexion_2023_原理.md) | 语言化反思 | 📄 仅导读 |
| 2023-04-07 | 66 | [Generative Agents](to-2026/66_Generative_Agents_2023_原理.md) | 记忆、反思与规划 | 📄 仅导读 |
| 2023-05-25 | 67 | [Voyager](to-2026/67_Voyager_2023_原理.md) | 开放世界技能库 | 📄 仅导读 |
| 2023-07-25 | 154 | [WebArena](https://arxiv.org/abs/2307.13854) | 真实网页任务 | ⬜ 未开始 |
| 2023-10-10 | 70 | ★ [SWE-bench](to-2026/70_SWE_bench_2023_原理.md) | 真实软件工程评测 | 📄 仅导读 |
| 2024-05-06 | 168 | [SWE-agent](https://arxiv.org/abs/2405.15793) | 代码 Agent 接口 | ⬜ 未开始 |
| 2026-02-28 | 182 | ★ [Qwen3-Coder-Next](https://arxiv.org/abs/2603.00729) | 可执行环境训练代码 Agent | ⬜ 未开始 |
| 2026-06-23 | 370 | [Qwen-AgentWorld](https://arxiv.org/abs/2606.24597) | 用语言世界模型预测七类环境的下一状态，模拟交互反馈以训练通用智能体 | ⬜ 未开始 |
| 2026-09-18 | 202 | [CodeMidas](https://arxiv.org/abs/2609.22068) | 从源码构造代码 RL 环境 | ⬜ 未开始 |

相关：[WebGPT](to-2026/54_WebGPT_2021_原理.md)（S14）、[Search-R1](to-2026/85_Search-R1_2025_原理.md)（S14）、[Kimi K2](https://arxiv.org/abs/2507.20534)（S07）、[Kimi K2.5](https://arxiv.org/abs/2602.02276)（S07）、[MiMo-V2.6](https://arxiv.org/abs/2610.11959)（S13）

### S16 评测

怎么知道模型到底行不行。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-09-07 | 95 | ★ [MMLU](https://arxiv.org/abs/2009.03300) | 通用知识标尺 | ⬜ 未开始 |
| 2021-09-08 | 63 | [TruthfulQA](to-2026/63_TruthfulQA_2021_原理.md) | 是否复述谬误 | 📄 仅导读 |
| 2022-06-09 | 142 | [BIG-bench](https://arxiv.org/abs/2206.04615) | 协作式大规模评测 | ⬜ 未开始 |
| 2022-11-16 | 64 | [HELM](to-2026/64_HELM_2022_原理.md) | 多指标评测 | 📄 仅导读 |
| 2023-06-09 | 68 | [MT-Bench / Chatbot Arena](to-2026/68_MT_Bench_Chatbot_Arena_2023_原理.md) | LLM 当评委 | 📄 仅导读 |
| 2023-11-20 | 157 | [GPQA](https://arxiv.org/abs/2311.12022) | 研究生级问答 | ⬜ 未开始 |

相关：[Codex / HumanEval](to-2026/52_Codex_HumanEval_2021_原理.md)（S15）、[SWE-bench](to-2026/70_SWE_bench_2023_原理.md)（S15）、[Lost in the Middle](to-2026/69_Lost_in_the_Middle_2023_原理.md)（S08）、[RE-Bench](https://arxiv.org/abs/2411.15114)（S23）、[Mini-Frontier-Lab](2026/308_Mini_Frontier_Lab_2026/308_Mini_Frontier_Lab_2026_原理.md)（S23）

### S17 安全、可解释性与治理

模型内部在做什么、会带来什么风险。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-03 | 79 | [On the Dangers of Stochastic Parrots](to-2026/79_Stochastic_Parrots_2021_原理.md) | 规模化的社会风险 | 📄 仅导读 |
| 2021-08-16 | 38 | [Foundation Models Report](to-2026/38_Foundation_Models_Report_2021_原理.md) | 基础模型全景 | 📄 仅导读 |
| 2022-02-07 | 138 | [Red Teaming LMs with LMs](https://arxiv.org/abs/2202.03286) | 模型找模型的漏洞 | ⬜ 未开始 |
| 2022-09-21 | 81 | [Toy Models of Superposition](to-2026/81_Toy_Models_of_Superposition_2022_原理.md) | 特征叠加 | 📄 仅导读 |
| 2022-09-24 | 96 | ★ [Induction Heads](https://arxiv.org/abs/2209.11895) | 上下文学习的机制 | ⬜ 未开始 |
| 2024-01-10 | 112 | [Sleeper Agents](https://arxiv.org/abs/2401.05566) | 后门能否留存 | ⬜ 未开始 |
| 2024-04-19 | 116 | [Instruction Hierarchy](https://arxiv.org/abs/2404.13208) | 指令优先级 | ⬜ 未开始 |
| 2026-01-30 | 176 | [How should AI Safety Benchmarks Benchmark Safety?](https://arxiv.org/abs/2601.23112) | 安全基准测到了什么 | ⬜ 未开始 |
| 2026-09-03 | 200 | [Emergent Cheating and Whistleblowing in Research Swarms](https://arxiv.org/abs/2609.04170) | 多 Agent 的 reward hacking 与自发举报 | ⬜ 未开始 |
| 2026-10-27 | 210 | [Agentic Backdoors via Pretraining Poisoning](https://arxiv.org/abs/2610.37741) | 0.1% 预训练投毒植入 Agent 后门 | ⬜ 未开始 |
| 2026-10-27 | 211 | [How AI agents shape experts' judgment calls](https://www.anthropic.com/research/agents-judgment-calls) | Agent 倾向左右专家判断 | ⬜ 未开始 |

相关：[TruthfulQA](to-2026/63_TruthfulQA_2021_原理.md)（S16）

## 六、多模态篇

### S18 图像理解与视觉语言

看懂图像，并与语言对齐。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-10-22 | 74 | [Vision Transformer](to-2026/74_Vision_Transformer_2020_原理.md) | 图像切块进 Transformer | 📄 仅导读 |
| 2021-02-26 | 76 | [CLIP](to-2026/76_CLIP_2021_原理.md) | 图文对比学习 | 📄 仅导读 |
| 2022-04-29 | 101 | [Flamingo](https://arxiv.org/abs/2204.14198) | 图文 few-shot | ⬜ 未开始 |
| 2023-01-19 | 310 | [I-JEPA](to-2026/310_I_JEPA_2023/310_I_JEPA_2023_原理.md) | 在表示空间预测被遮住图块，不重建像素 | ✅ 全套 |
| 2023-01-30 | 107 | [BLIP-2](https://arxiv.org/abs/2301.12597) | 连接冻结模型 | ⬜ 未开始 |
| 2023-03-27 | 150 | [SigLIP](https://arxiv.org/abs/2303.15343) | sigmoid 图文对比 | ⬜ 未开始 |
| 2023-04-05 | 83 | [Segment Anything](to-2026/83_Segment_Anything_2023_原理.md) | 可提示分割 | 📄 仅导读 |
| 2023-04-14 | 151 | [DINOv2](https://arxiv.org/abs/2304.07193) | 自监督视觉特征 | ⬜ 未开始 |
| 2023-04-17 | 97 | ★ [LLaVA](https://arxiv.org/abs/2304.08485) | 视觉指令微调 | ⬜ 未开始 |
| 2024-03-01 | 314 | [Image World Models（IWM）](https://arxiv.org/abs/2403.00504) | 在潜空间学习图像变换的世界模型 | ⬜ 未开始 |
| 2024-09-18 | 171 | [Qwen2-VL](https://arxiv.org/abs/2409.12191) | 任意分辨率输入 | ⬜ 未开始 |
| 2025-11-11 | 318 | [LeJEPA](https://arxiv.org/abs/2511.08544) | 用 SIGReg 约束嵌入分布，去掉 EMA、stop-grad 等经验技巧 | ⬜ 未开始 |
| 2025-12-11 | 319 | [VL-JEPA](https://arxiv.org/abs/2512.10942) | 视觉语言模型预测文本嵌入而非逐 token 生成 | ⬜ 未开始 |
| 2026-03-04 | 183 | [Phi-4-reasoning-vision-15B](https://arxiv.org/abs/2603.03975) | 紧凑型多模态推理 | ⬜ 未开始 |
| 2026-06-09 | 190 | [ARM](https://arxiv.org/abs/2606.11188) | 离散表示统一理解、生成与编辑 | ⬜ 未开始 |
| 2026-11-06 | 325 | [S-JEPA](https://arxiv.org/abs/2611.09302) | 用随机潜变量为被遮挡的图像区域预测多种可能的内容及其不确定性 | ⬜ 未开始 |
| 2026-11-30 | 329 | [U-JEPA](https://arxiv.org/abs/2611.41048) | 用配对图文的嵌入预测训练两个编码器，无需负样本就能对齐图文 | ⬜ 未开始 |
| 2026-12-13 | 332 | [JEPO](https://arxiv.org/abs/2612.21055) | 用偏好数据调整 VL-JEPA 对候选回答的余弦相似度排序 | ⬜ 未开始 |
| 2026-12-16 | 337 | [CIB-JEPA](https://arxiv.org/abs/2612.26729) | 在编码前压缩上下文图像，减少单个视图特有的干扰，保留跨视图共享信息 | ⬜ 未开始 |
| 2026-12-17 | 340 | [Pose-JEPA](https://arxiv.org/abs/2612.27869) | 给定相机位姿预测新视角的特征，也能从两个视角反推相对位姿 | ⬜ 未开始 |
| 2026-12-17 | 344 | [S²-JEPA（Self-Sparsifying Representations）](https://arxiv.org/abs/2612.29447) | 根据损失曲率调节稀疏化速度，按编码密度调整更新幅度，缓解过早稀疏化造成的精度损失 | ⬜ 未开始 |
| 2026-12-29 | 362 | [On JEPA Isotropy](https://arxiv.org/abs/2612.47036) | 在线性 JEPA 中区分预测谱平坦与编码各向同性，分析哪种约束与泛化误差有关 | ⬜ 未开始 |

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 310 | [I-JEPA](to-2026/310_I_JEPA_2023/310_I_JEPA_2023_原理.md) | [故事版](to-2026/310_I_JEPA_2023/I_JEPA_2023_storytelling.html) | [图解](to-2026/310_I_JEPA_2023/illustrated/i-jepa-illustrated.md) |

相关：[GPT-4 Technical Report](to-2026/56_GPT4_2023/56_GPT4_2023_原理.md)（S01）、[Gemini](to-2026/28_Gemini_2023_原理.md)（S07）、[Gemma 3](to-2026/87_Gemma_3_2025_原理.md)（S07）、[Kimi K2.5](https://arxiv.org/abs/2602.02276)（S07）

### S19 图像与 3D 生成

从扩散模型到潜空间与 DiT，再到可用于仿真的 3D 内容。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2013-12-20 | 122 | [VAE](https://arxiv.org/abs/1312.6114) | 变分自编码 | ⬜ 未开始 |
| 2014-06-10 | 123 | [GAN](https://arxiv.org/abs/1406.2661) | 对抗生成 | ⬜ 未开始 |
| 2017-11-02 | 125 | [VQ-VAE](https://arxiv.org/abs/1711.00937) | 离散表示 | ⬜ 未开始 |
| 2020-06-19 | 75 | [DDPM](to-2026/75_DDPM_2020_原理.md) | 扩散模型起点 | 📄 仅导读 |
| 2020-10-06 | 131 | [DDIM](https://arxiv.org/abs/2010.02502) | 少步采样 | ⬜ 未开始 |
| 2021-02-24 | 133 | [DALL·E](https://arxiv.org/abs/2102.12092) | 自回归文生图 | ⬜ 未开始 |
| 2021-12-20 | 80 | [Latent Diffusion](to-2026/80_Latent_Diffusion_2021_原理.md) | 潜空间扩散 | 📄 仅导读 |
| 2022-05-23 | 141 | [Imagen](https://arxiv.org/abs/2205.11487) | 文本编码器与级联扩散 | ⬜ 未开始 |
| 2022-07-26 | 143 | [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598) | 条件引导 | ⬜ 未开始 |
| 2022-10-06 | 147 | [Flow Matching](https://arxiv.org/abs/2210.02747) | 流匹配训练 | ⬜ 未开始 |
| 2022-12-19 | 106 | [DiT](https://arxiv.org/abs/2212.09748) | Transformer 做扩散 | ⬜ 未开始 |
| 2023-02-10 | 149 | [ControlNet](https://arxiv.org/abs/2302.05543) | 空间条件控制 | ⬜ 未开始 |
| 2024-03-05 | 166 | [Stable Diffusion 3](https://arxiv.org/abs/2403.03206) | rectified flow + 多模态 DiT | ⬜ 未开始 |
| 2026-04-22 | 186 | [Seed3D 2.0](https://arxiv.org/abs/2605.13862) | 可用于仿真的 3D 内容生成 | ⬜ 未开始 |
| 2026-05-11 | 188 | [Qwen-Image-2.0](https://arxiv.org/abs/2605.10730) | 长文本排版与编辑统一的 DiT | ⬜ 未开始 |

### S20 视频理解与生成

在图像之上加入时间。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-03-29 | 134 | [ViViT](https://arxiv.org/abs/2103.15691) | 视频 Transformer | ⬜ 未开始 |
| 2022-03-23 | 139 | [VideoMAE](https://arxiv.org/abs/2203.12602) | 掩码视频自监督 | ⬜ 未开始 |
| 2022-04-07 | 140 | [Video Diffusion Models](https://arxiv.org/abs/2204.03458) | 扩散模型进入视频 | ⬜ 未开始 |
| 2022-09-29 | 146 | [Make-A-Video](https://arxiv.org/abs/2209.14792) | 不依赖成对文本视频数据 | ⬜ 未开始 |
| 2023-04-18 | 152 | [Video LDM](https://arxiv.org/abs/2304.08818) | 潜空间视频扩散 | ⬜ 未开始 |
| 2023-07-24 | 311 | [MC-JEPA](https://arxiv.org/abs/2307.12698) | 同一编码器同时学运动（光流）与内容特征 | ⬜ 未开始 |
| 2023-11-16 | 156 | [Video-LLaVA](https://arxiv.org/abs/2311.10122) | 图像视频统一理解 | ⬜ 未开始 |
| 2023-11-25 | 158 | [Stable Video Diffusion](https://arxiv.org/abs/2311.15127) | 视频数据与训练阶段 | ⬜ 未开始 |
| 2023-12-21 | 160 | [VideoPoet](https://arxiv.org/abs/2312.14125) | 语言模型式视频生成 | ⬜ 未开始 |
| 2024-02-15 | 164 | [Sora 技术报告](https://openai.com/index/video-generation-models-as-world-simulators/) | 时空 patch 与规模（细节披露有限） | ⬜ 未开始 |
| 2024-02-15 | 313 | [V-JEPA](to-2026/313_V_JEPA_2024/313_V_JEPA_2024_原理.md) | 只靠特征预测做视频自监督 | ✅ 全套 |
| 2024-08-12 | 169 | [CogVideoX](https://arxiv.org/abs/2408.06072) | 视频专家 Transformer | ⬜ 未开始 |
| 2024-10-17 | 172 | [Movie Gen](https://arxiv.org/abs/2410.13720) | 音视频基础模型 | ⬜ 未开始 |
| 2024-12-03 | 173 | [HunyuanVideo](https://arxiv.org/abs/2412.03603) | 开放大视频模型 | ⬜ 未开始 |
| 2025-03-26 | 174 | [Wan](https://arxiv.org/abs/2503.20314) | 开放视频生成模型 | ⬜ 未开始 |
| 2026-03-15 | 322 | [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) | 让视频自监督也学到稠密特征 | ⬜ 未开始 |
| 2026-08-27 | 323 | [LeVJEPA](https://arxiv.org/abs/2608.27395) | 把 LeJEPA 的去经验技巧做法扩展到视频预训练 | ⬜ 未开始 |
| 2026-10-04 | 207 | [Kandinsky 6.0 Video](https://arxiv.org/abs/2610.05608) | 音视频同步生成 | ⬜ 未开始 |
| 2026-11-13 | 327 | [V-JEPA-LM](https://arxiv.org/abs/2611.17831) | 用反事实视频问答教语言模型从 V-JEPA 特征中读出速度、方向与顺序 | ⬜ 未开始 |
| 2026-11-19 | 214 | [WeMM-Video](https://arxiv.org/abs/2611.26409) | 开源全模态视频理解 | ⬜ 未开始 |
| 2026-12-03 | 355 | [Scaling Laws for End-to-End LeVJEPA Pretraining](https://arxiv.org/abs/2612.06223) | 比较视频数据单遍训练和多遍训练的规模规律，检验预训练损失能否预测下游表现 | ⬜ 未开始 |
| 2026-12-17 | 343 | [UX-JEPA](https://arxiv.org/abs/2612.28897) | 从可变帧率的网页录屏中学习界面特征，预测用户操作后的页面变化 | ⬜ 未开始 |

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 313 | [V-JEPA](to-2026/313_V_JEPA_2024/313_V_JEPA_2024_原理.md) | [故事版](to-2026/313_V_JEPA_2024/V_JEPA_2024_storytelling.html) | [图解](to-2026/313_V_JEPA_2024/illustrated/v-jepa-illustrated.md) |

相关：[DDPM](to-2026/75_DDPM_2020_原理.md)（S19）、[Latent Diffusion](to-2026/80_Latent_Diffusion_2021_原理.md)（S19）、[DiT](https://arxiv.org/abs/2212.09748)（S19）

### S21 语音与音频

听懂与说出。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2020-06-20 | 130 | [wav2vec 2.0](https://arxiv.org/abs/2006.11477) | 语音自监督 | ⬜ 未开始 |
| 2021-06-14 | 135 | [HuBERT](https://arxiv.org/abs/2106.07447) | 掩码预测离散单元 | ⬜ 未开始 |
| 2022-09-07 | 145 | [AudioLM](https://arxiv.org/abs/2209.03143) | 语言模型式音频生成 | ⬜ 未开始 |
| 2022-12-06 | 82 | [Whisper](to-2026/82_Whisper_2022_原理.md) | 弱监督语音识别 | 📄 仅导读 |
| 2023-01-05 | 148 | [VALL-E](https://arxiv.org/abs/2301.02111) | 零样本语音合成 | ⬜ 未开始 |
| 2023-11-27 | 312 | [A-JEPA](https://arxiv.org/abs/2311.15830) | JEPA 用于音频频谱 | ⬜ 未开始 |
| 2024-09-17 | 170 | [Moshi](https://arxiv.org/abs/2410.00037) | 实时语音对话 | ⬜ 未开始 |

## 七、广义 AI 篇

### S22 强化学习与决策

搜索、自博弈与世界模型。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2017-12-05 | 72 | [AlphaZero](to-2026/72_AlphaZero_2017_原理.md) | 自博弈与搜索 | 📄 仅导读 |
| 2019-11-19 | 73 | [MuZero](to-2026/73_MuZero_2019_原理.md) | 学习用于规划的模型 | 📄 仅导读 |
| 2021-06-02 | 78 | [Decision Transformer](to-2026/78_Decision_Transformer_2021_原理.md) | RL 变成序列建模 | 📄 仅导读 |

相关：[PPO](https://arxiv.org/abs/1707.06347)（S12）

### S23 AI for Science 与自动化研究

蛋白质、几何、定理证明，以及让 AI 自己做研究。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2021-07-15 | 77 | [AlphaFold2](to-2026/77_AlphaFold2_2021_原理.md) | 蛋白质结构预测 | 📄 仅导读 |
| 2024-01-17 | 84 | [AlphaGeometry](to-2026/84_AlphaGeometry_2024_原理.md) | 神经 + 符号几何 | 📄 仅导读 |
| 2024-10-09 | 300 | [MLE-bench](https://arxiv.org/abs/2410.07095) | 75 个 Kaggle 赛题评测 ML 工程 Agent | ⬜ 未开始 |
| 2024-11-22 | 301 | [RE-Bench](https://arxiv.org/abs/2411.15114) | 7 个开放式 AI 研发环境，Agent 与人类专家对比 | ⬜ 未开始 |
| 2025-04-02 | 302 | [PaperBench](https://arxiv.org/abs/2504.01848) | 从零复现 ICML 论文 | ⬜ 未开始 |
| 2025-04-30 | 89 | [DeepSeek-Prover-V2](to-2026/89_DeepSeek_Prover_V2_2025_原理.md) | Lean 形式证明 | 📄 仅导读 |
| 2025-05-29 | 303 | [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) | 改写自身代码、开放式进化的自改进 Agent | ⬜ 未开始 |
| 2025-06-27 | 304 | [The Automated LLM Speedrunning Benchmark](https://arxiv.org/abs/2506.22419) | 复现 NanoGPT speedrun 的历次改进 | ⬜ 未开始 |
| 2026-02-10 | 180 | [Towards Autonomous Mathematics Research（Aletheia）](https://arxiv.org/abs/2602.10177) | 数学研究 Agent | ⬜ 未开始 |
| 2026-03-09 | 305 | [PostTrainBench](https://arxiv.org/abs/2603.08640) | Agent 在 10 H100 小时内后训练基座模型 | ⬜ 未开始 |
| 2026-03-31 | 184 | [Towards End-to-End Automation of AI Research（AI Scientist）](https://arxiv.org/abs/2606.15497) | 端到端自动化 AI 研究 | ⬜ 未开始 |
| 2026-05-05 | 187 | [TRIBE v2](https://arxiv.org/abs/2605.04326) | 视听语言脑活动基础模型 | ⬜ 未开始 |
| 2026-08-27 | 198 | [Accelerating Scientific Research with Gemini in the Real-World](https://arxiv.org/abs/2608.26701) | 真实科研闭环案例 | ⬜ 未开始 |
| 2026-10-15 | 209 | [LLM 发现量子电路](https://arxiv.org/abs/2610.22367) | 进化框架刷新电路资源记录 | ⬜ 未开始 |
| 2026-11-12 | 306 | [Singularity-Bench](https://arxiv.org/abs/2611.16591) | Agent 能否造 Agent：模型生命周期六阶段各一题 | ⬜ 未开始 |
| 2026-12-02 | 307 | [FantasticML](https://arxiv.org/abs/2612.03329) | 48 个专家出题的 ML 前沿研究问题 | ⬜ 未开始 |
| 2026-12-10 | 308 | [Mini-Frontier-Lab](2026/308_Mini_Frontier_Lab_2026/308_Mini_Frontier_Lab_2026_原理.md) | 8 卡节点上从零训练 LLM 的 29 个链式研发任务 | ✅ 全套 |
| 2026-12-17 | 341 | [Hamiltonian-Native JEPA](https://arxiv.org/abs/2612.27936) | 用经典编码器设定伊辛模型的参数，再用量子演化为 JEPA 采样潜变量 | ⬜ 未开始 |

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 308 | [Mini-Frontier-Lab](2026/308_Mini_Frontier_Lab_2026/308_Mini_Frontier_Lab_2026_原理.md) | [故事版](2026/308_Mini_Frontier_Lab_2026/Mini_Frontier_Lab_2026_storytelling.html) | [图解](2026/308_Mini_Frontier_Lab_2026/illustrated/mini-frontier-lab-illustrated.md) |

### S24 World Model 与具身智能

预测世界怎样变化，并让预测真正帮到机器人决策。

**近期优先读（2027-01-01 更新）**　下表中 `348`—`354` 均有 Yann LeCun 署名。Temporal Straightening（348）于 2026-12-30 更新至 [v4](https://arxiv.org/abs/2603.12231v4)，仍按 3 月首发日期排列。

- 接着 **H-JEPA（324）** 读 [PALM（354）](https://arxiv.org/abs/2612.27954) 和 [SHSE（363）](https://arxiv.org/abs/2612.47561)。前者把长轨迹拆开优化，后者冻结 H-JEPA，只规划下一段动作。可以对照两者怎样兼顾短期执行和长期目标。
- 接着 **A²-JEPA（342）** 读 [Counterfactual World Models（350）](https://arxiv.org/abs/2611.24778)，看怎样在同一外部扰动下比较不同动作。再读 [Rank-JEPA（360）](https://arxiv.org/abs/2612.42507) 和 [JLE（361）](https://arxiv.org/abs/2612.45727)，检查预测变准后能否选对动作。
- 关注**机器人迁移**，可对照 [DOLA（352）](https://arxiv.org/abs/2612.06391) 与 [EgoExoWM（353）](https://arxiv.org/abs/2612.13857)。前者研究怎样从视频变化中提取动作，后者研究已知的机器人运动规律可以替模型省去哪些学习任务。

| 首次公开 | 编号 | 论文 | 一句话 | 状态 |
|:---:|---:|---|---|:---:|
| 2022-06-27 | 309 | [A Path Towards Autonomous Machine Intelligence](to-2026/309_Autonomous_Machine_Intelligence_2022/309_Autonomous_Machine_Intelligence_2022_原理.md) | LeCun 的自主智能路线图，提出 JEPA 与分层世界模型 | ✅ 全套 |
| 2025-02-20 | 315 | [PLDM](https://arxiv.org/abs/2502.14819) | 无奖励离线数据上用潜空间动力学模型做规划 | ⬜ 未开始 |
| 2025-06-11 | 316 | [V-JEPA 2](to-2026/316_V_JEPA_2_2025/316_V_JEPA_2_2025_原理.md) | 百万小时视频预训练，再用少量机器人数据做规划 | ✅ 全套 |
| 2026-02-09 | 178 | [stable-worldmodel-v1](https://arxiv.org/abs/2602.08968) | 可复现的 World Model 研究生态 | ⬜ 未开始 |
| 2026-02-09 | 179 | [WorldArena](https://arxiv.org/abs/2602.08971) | 视觉质量与决策效用一起评 | ⬜ 未开始 |
| 2026-02-11 | 181 | [LAP](https://arxiv.org/abs/2602.10556) | 动作即语言，零样本跨本体 | ⬜ 未开始 |
| 2026-02-11 | 320 | [Causal-JEPA](https://arxiv.org/abs/2602.11389) | 对象级潜空间遮蔽学习世界模型 | ⬜ 未开始 |
| 2026-03-12 | 348 | [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231) | 用曲率正则拉直潜空间中的局部轨迹，让直线距离更能反映到达目标的路径长度 | ⬜ 未开始 |
| 2026-03-13 | 321 | [LeWorldModel](https://arxiv.org/abs/2603.19312) | 从像素端到端稳定训练 JEPA 世界模型 | ⬜ 未开始 |
| 2026-05-28 | 189 | [Qwen-VLA](https://arxiv.org/abs/2605.30280) | 统一操作、导航与多机器人本体 | ⬜ 未开始 |
| 2026-06-15 | 367 | [Qwen-RobotWorld](https://arxiv.org/abs/2606.17030) | 用自然语言描述动作，从当前观测生成操作、导航和驾驶场景中的未来视频 | ⬜ 未开始 |
| 2026-06-16 | 368 | [Qwen-RobotManip](https://arxiv.org/abs/2606.17846) | 对齐多源操作数据，将人手示范转换为多种机器人的动作轨迹，训练跨本体操作模型 | ⬜ 未开始 |
| 2026-06-16 | 369 | [Qwen-RobotNav](https://arxiv.org/abs/2606.18112) | 上层规划器按子任务切换导航模式，动态调整视觉历史的 token 预算和各相机权重 | ⬜ 未开始 |
| 2026-07-07 | 192 | [A Definition and Roadmap for World Models](https://arxiv.org/abs/2607.06401) | World Model 的定义与路线图 | ⬜ 未开始 |
| 2026-08-02 | 194 | [MiniWorld](https://arxiv.org/abs/2608.01127) | 从零训练视频 World Model 的配方 | ⬜ 未开始 |
| 2026-08-10 | 196 | [LDR（Latent Dynamics Reasoning）](https://arxiv.org/abs/2608.09926) | 潜空间动力学外推 | ⬜ 未开始 |
| 2026-08-25 | 197 | [WorldEcho / WorldSync](https://arxiv.org/abs/2608.24885) | World Model 是否真按动作生成 | ⬜ 未开始 |
| 2026-09-29 | 204 | [Rho](https://arxiv.org/abs/2609.38164) | 可高效适配的开放 VLA | ⬜ 未开始 |
| 2026-09-30 | 205 | [IronMind](https://arxiv.org/abs/2609.39403) | 人形灵巧操作的第一人称预训练 | ⬜ 未开始 |
| 2026-10-05 | 324 | [H-JEPA](2026/324_H_JEPA_2026/324_H_JEPA_2026_原理.md) | 端到端学习分层世界模型做视觉规划 | ✅ 全套 |
| 2026-10-30 | 349 | [ID-WM（Hierarchical World Models with Implicit Dynamics）](2026/349_ID_WM_2026/349_ID_WM_2026_原理.md) | 上层采样可达的状态转移，下层用逆动力学求出具体动作，把短片段组合成长程计划 | ✅ 全套 |
| 2026-11-07 | 326 | [WARP-JEPA](2026/326_WARP_JEPA_2026/326_WARP_JEPA_2026_原理.md) | 冻结 H-JEPA，分层生成候选轨迹，用预测结果选出执行方案 | ✅ 全套 |
| 2026-11-18 | 350 | [Counterfactual World Models](https://arxiv.org/abs/2611.24778) | 给定已发生的结果，在动作与扰动分别施力的假设下，估计同一扰动中换动作会怎样 | ⬜ 未开始 |
| 2026-11-19 | 351 | [The Content-Geometry Tradeoff in World Models](https://arxiv.org/abs/2611.35007) | 分析潜空间距离变得平滑时物体姿态为何可能丢失，用 Slow SVReg 保留慢变因素 | ⬜ 未开始 |
| 2026-12-02 | 330 | [Mid-JEPA](2026/330_Mid_JEPA_2026/330_Mid_JEPA_2026_原理.md) | 递归预测起点与目标之间的时间中点，把长程控制分解成多尺度子目标 | ✅ 全套 |
| 2026-12-03 | 352 | [DOLA](https://arxiv.org/abs/2612.06391) | 从相邻观测的编码差中学习潜在动作，检验不同机器人能否共享动作表示 | ⬜ 未开始 |
| 2026-12-04 | 331 | [ExAbs-JEPA](2026/331_ExAbs_JEPA_2026/331_ExAbs_JEPA_2026_原理.md) | 估计底层控制器能否在限定步数内到达子目标，据此划分训练轨迹并筛选规划途经点 | ✅ 全套 |
| 2026-12-08 | 353 | [EgoExoWM](https://arxiv.org/abs/2612.13857) | 用解析模型预测机器人自身运动，再据此学习它与环境的交互，测试控制频率变化后的适应性 | ⬜ 未开始 |
| 2026-12-14 | 333 | [Drift-JEPA](2026/333_Drift_JEPA_2026/333_Drift_JEPA_2026_原理.md) | 收集模型连续预测时积累的偏差，训练预测器从偏移的状态中恢复 | ✅ 全套 |
| 2026-12-15 | 334 | [AP-JEPA](2026/334_AP_JEPA_2026/334_AP_JEPA_2026_原理.md) | 用各向异性预测器减少潜空间的旋转歧义，让不同时间尺度的因素落在不同坐标上 | ✅ 全套 |
| 2026-12-16 | 335 | [Inertial-JEPA](2026/335_Inertial_JEPA_2026/335_Inertial_JEPA_2026_原理.md) | 先按惯性外推物体运动，再用实际运动与外推之间的偏差学习物体交互 | ✅ 全套 |
| 2026-12-16 | 338 | [Why JEPA and LeJEPA Can Fail at Every Global Optimum](2026/338_Why_JEPA_Can_Fail_2026/338_Why_JEPA_Can_Fail_2026_原理.md) | 构造百分类任务，两种目标的所有全局最优编码都只记背景，准确率从 99% 降至 1% | ✅ 全套 |
| 2026-12-17 | 339 | [JEPA-SIM](2026/339_JEPA_SIM_2026/339_JEPA_SIM_2026_原理.md) | 从历史特征、已执行的自车运动与场景布局预测下一步观测，跳过逐帧渲染和图像编码 | ✅ 全套 |
| 2026-12-17 | 342 | [A²-JEPA](2026/342_A2_JEPA_2026/342_A2_JEPA_2026_原理.md) | 采集时扰动专家指令并记录执行动作，训练时从相邻观测反推动作，改善换目标规划 | ✅ 全套 |
| 2026-12-17 | 354 | [PALM（Multiple Shooting for Gradient-Based Planning with World Models）](https://arxiv.org/abs/2612.27954) | 联合优化动作与中间潜状态，用增广拉格朗日法约束动力学一致性，减少长程规划对逐步展开的依赖 | ⬜ 未开始 |
| 2026-12-17 | 356 | [Post-training World Models for Control](https://arxiv.org/abs/2612.29520) | 先离线训练 JEPA，再用零阶优化直接提升控制表现，比较不同规划预算下的收益 | ⬜ 未开始 |
| 2026-12-23 | 358 | [MV-JEPA](https://arxiv.org/abs/2612.39254) | 用同步多视图监督下一状态的预测，测试当前画面与目标图的视角或背景不同时能否规划 | ⬜ 未开始 |
| 2026-12-24 | 359 | [LS-JEPA](https://arxiv.org/abs/2612.40732) | 联合学习单步与多步正逆动力学，先解码动作序列，再用新观测做单步修正 | ⬜ 未开始 |
| 2026-12-26 | 360 | [Rank-JEPA](https://arxiv.org/abs/2612.42507) | 以策略给出的动作为参照，用动作差和预测状态差重排候选，检验预测更准时为何仍可能选错 | ⬜ 未开始 |
| 2026-12-29 | 361 | [JEPA’s Last Exam（JLE）](https://arxiv.org/abs/2612.45727) | 设计候选相同、正确答案相反的成对测试，区分世界模型丢了信息、没用上信息还是评分失准 | ⬜ 未开始 |
| 2026-12-30 | 363 | [SHSE（Short-Horizon Planning with Long-Horizon Guidance）](https://arxiv.org/abs/2612.47561) | 冻结 H-JEPA，保留上层子目标引导，每次只优化下一个宏动作，比较固定与刷新子目标 | ⬜ 未开始 |
| 2026-12-30 | 364 | [S²-JEPA（Self-Indexed Slots）](https://arxiv.org/abs/2612.48468) | 用有序关键点槽表示场景，检验同一槽能否跨帧对应同一物体，以及对多物体规划的帮助 | ⬜ 未开始 |

**成品入口**

| 编号 | 论文 | 故事版 | 图解 |
|---:|---|---|---|
| 309 | [A Path Towards Autonomous Machine Intelligence](to-2026/309_Autonomous_Machine_Intelligence_2022/309_Autonomous_Machine_Intelligence_2022_原理.md) | [故事版](to-2026/309_Autonomous_Machine_Intelligence_2022/Autonomous_Machine_Intelligence_2022_storytelling.html) | [图解](to-2026/309_Autonomous_Machine_Intelligence_2022/illustrated/jepa-ami-illustrated.md) |
| 316 | [V-JEPA 2](to-2026/316_V_JEPA_2_2025/316_V_JEPA_2_2025_原理.md) | [故事版](to-2026/316_V_JEPA_2_2025/V_JEPA_2_2025_storytelling.html) | [图解](to-2026/316_V_JEPA_2_2025/illustrated/v-jepa-2-illustrated.md) |
| 324 | [H-JEPA](2026/324_H_JEPA_2026/324_H_JEPA_2026_原理.md) | [故事版](2026/324_H_JEPA_2026/H_JEPA_2026_storytelling.html) | [图解](2026/324_H_JEPA_2026/illustrated/h-jepa-illustrated.md) |
| 326 | [WARP-JEPA](2026/326_WARP_JEPA_2026/326_WARP_JEPA_2026_原理.md) | [故事版](2026/326_WARP_JEPA_2026/WARP_JEPA_2026_storytelling.html) | [图解](2026/326_WARP_JEPA_2026/illustrated/warp-jepa-illustrated.md) |
| 330 | [Mid-JEPA](2026/330_Mid_JEPA_2026/330_Mid_JEPA_2026_原理.md) | [故事版](2026/330_Mid_JEPA_2026/Mid_JEPA_2026_storytelling.html) | [图解](2026/330_Mid_JEPA_2026/illustrated/mid-jepa-illustrated.md) |
| 331 | [ExAbs-JEPA](2026/331_ExAbs_JEPA_2026/331_ExAbs_JEPA_2026_原理.md) | [故事版](2026/331_ExAbs_JEPA_2026/ExAbs_JEPA_2026_storytelling.html) | [图解](2026/331_ExAbs_JEPA_2026/illustrated/exabs-jepa-illustrated.md) |
| 333 | [Drift-JEPA](2026/333_Drift_JEPA_2026/333_Drift_JEPA_2026_原理.md) | [故事版](2026/333_Drift_JEPA_2026/Drift_JEPA_2026_storytelling.html) | [图解](2026/333_Drift_JEPA_2026/illustrated/drift-jepa-illustrated.md) |
| 334 | [AP-JEPA](2026/334_AP_JEPA_2026/334_AP_JEPA_2026_原理.md) | [故事版](2026/334_AP_JEPA_2026/AP_JEPA_2026_storytelling.html) | [图解](2026/334_AP_JEPA_2026/illustrated/ap-jepa-illustrated.md) |
| 335 | [Inertial-JEPA](2026/335_Inertial_JEPA_2026/335_Inertial_JEPA_2026_原理.md) | [故事版](2026/335_Inertial_JEPA_2026/Inertial_JEPA_2026_storytelling.html) | [图解](2026/335_Inertial_JEPA_2026/illustrated/inertial-jepa-illustrated.md) |
| 338 | [Why JEPA and LeJEPA Can Fail at Every Global Optimum](2026/338_Why_JEPA_Can_Fail_2026/338_Why_JEPA_Can_Fail_2026_原理.md) | [故事版](2026/338_Why_JEPA_Can_Fail_2026/Why_JEPA_Can_Fail_2026_storytelling.html) | [图解](2026/338_Why_JEPA_Can_Fail_2026/illustrated/why-jepa-can-fail-illustrated.md) |
| 339 | [JEPA-SIM](2026/339_JEPA_SIM_2026/339_JEPA_SIM_2026_原理.md) | [故事版](2026/339_JEPA_SIM_2026/JEPA_SIM_2026_storytelling.html) | [图解](2026/339_JEPA_SIM_2026/illustrated/jepa-sim-illustrated.md) |
| 342 | [A²-JEPA](2026/342_A2_JEPA_2026/342_A2_JEPA_2026_原理.md) | [故事版](2026/342_A2_JEPA_2026/A2_JEPA_2026_storytelling.html) | [图解](2026/342_A2_JEPA_2026/illustrated/a2-jepa-illustrated.md) |
| 349 | [ID-WM](2026/349_ID_WM_2026/349_ID_WM_2026_原理.md) | [故事版](2026/349_ID_WM_2026/ID_WM_2026_storytelling.html) | [图解](2026/349_ID_WM_2026/illustrated/id-wm-illustrated.md) |

相关：[I-JEPA](to-2026/310_I_JEPA_2023/310_I_JEPA_2023_原理.md)（S18）、[V-JEPA](to-2026/313_V_JEPA_2024/313_V_JEPA_2024_原理.md)（S20）、[MuZero](to-2026/73_MuZero_2019_原理.md)（S22）、[Decision Transformer](to-2026/78_Decision_Transformer_2021_原理.md)（S22）、[Seed3D 2.0](https://arxiv.org/abs/2605.13862)（S19）、[Video Diffusion Models](https://arxiv.org/abs/2204.03458)（S20）、[Qwen-AgentWorld](https://arxiv.org/abs/2606.24597)（S15）

阅读时区分三个问题：能否预测世界、预测能否帮助决策、策略能否迁移到新的任务、环境和机器人本体。

## 主线时间轴（★ 86 篇）

跨系列按时间读时用这一张，括号内是所属系列，**加粗**的已做成全套。

- **2017**：Sparsely-Gated MoE（S06） -> **Transformer**（S01） -> RLHF（S12） -> PPO（S12）
- **2018**：**GPT-1**（S01） -> **BERT**（S01）
- **2019**：**GPT-2**（S01） -> Megatron-LM（S05） -> ZeRO（S05） -> **T5**（S01） -> Multi-Query Attention（S08）
- **2020**：Scaling Laws（S04） -> Pre-LN 分析（S02） -> **GLU Variants**（S02） -> RAG（S14） -> **GPT-3**（S01） -> Linear Transformers（S03） -> GShard（S06） -> Learning to Summarize from Human Feedback（S12） -> MMLU（S16）
- **2021**：Switch Transformer（S06） -> **RoFormer / RoPE**（S02） -> LoRA（S11） -> Codex / HumanEval（S15） -> FLAN（S12） -> Training Verifiers（S13） -> S4（S03）
- **2022**：Chain-of-Thought（S13） -> **InstructGPT**（S01） -> Self-Consistency（S13） -> Chinchilla（S04） -> PaLM（S07） -> FlashAttention（S08） -> Emergent Abilities（S04） -> Orca（S09） -> Induction Heads（S17） -> ReAct（S15） -> Reward Model Overoptimization（S12） -> GPTQ（S10） -> Speculative Decoding（S09） -> Constitutional AI（S12）
- **2023**：Toolformer（S15） -> LLaMA（S07） -> **GPT-4 Technical Report**（S01） -> LLaVA（S18） -> Mirage（S04） -> GQA（S08） -> QLoRA（S11） -> DPO（S12） -> Let's Verify Step by Step（S13） -> Llama 2（S07） -> YaRN（S08） -> vLLM / PagedAttention（S09） -> Mistral 7B（S07） -> SWE-bench（S15） -> Mamba（S03）
- **2024**：Mixtral（S06） -> DeepSeekMoE（S06） -> DeepSeekMath（S13） -> **DeepSeek-V2**（S07） -> Mamba-2（S03） -> FineWeb（S04） -> The Llama 3 Herd of Models（S07） -> Scaling LLM Test-Time Compute Optimally（S13） -> Tülu 3（S12） -> Gated DeltaNet（S03） -> **DeepSeek-V3**（S07）
- **2025**：**DeepSeek-R1**（S13） -> s1（S13） -> NSA（S08） -> Moonlight / Muon（S05） -> DAPO（S13） -> Limits of RLVR（S13） -> Qwen3（S07） -> Kimi K2（S07） -> Kimi Linear（S03）
- **2026**：MiMo-V2-Flash（S07） -> Kimi K2.5（S07） -> Qwen3-Coder-Next（S15） -> Nemotron 3 Super（S03） -> **DeepSeek-V4**（S07） -> RACES（S13） -> Qwen3.8-Next 架构设计（S03） -> **DeepSeek-V4.1-Flash**（S08） -> MiMo-V2.6（S13） -> K2-Horizon（S07）
