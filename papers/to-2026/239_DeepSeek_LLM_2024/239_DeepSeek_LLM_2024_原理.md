# DeepSeek LLM 详解：先把规模规律重新拟合一遍，再训练 7B 与 67B

![DeepSeek LLM 图解封面：超参数缩放律、M 表示的模型规模、IsoFLOP 最优分配、数据质量改变分配指数](illustrated/00-cover.png)

> **论文**：*DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*<br>
> **作者**：DeepSeek-AI（Xiao Bi、Deli Chen、Guanting Chen 等，按姓氏字母排序）<br>
> **首次公开**：2024-01-05（arXiv v1）；7B / 67B 模型权重先于论文在 2023 年 11 月开放<br>
> **本文依据**：[arXiv:2401.02954v1](https://arxiv.org/abs/2401.02954v1) · 本地 PDF：[DeepSeek_LLM_..._arXiv_v1.pdf](DeepSeek_LLM_Scaling_Open-Source_Language_Models_with_Longtermism_arXiv_v1.pdf)<br>
> **官方资源**：[GitHub: deepseek-ai/DeepSeek-LLM](https://github.com/deepseek-ai/DeepSeek-LLM) · [Hugging Face: deepseek-llm-67b-base](https://huggingface.co/deepseek-ai/deepseek-llm-67b-base)<br>
> **关键词**：Scaling Laws、Hyperparameter Scaling、Non-embedding FLOPs/token、IsoFLOP、Data Quality、Multi-step LR、SFT、DPO<br>
> **配套**：[故事版](DeepSeek_LLM_2024_storytelling.html) · [方法图解（8 张）](illustrated/deepseek-llm-illustrated.md) · [零依赖代码：缩放律公式与 IsoFLOP 拟合](../code/deepseek_llm_scaling_minimal.py)<br>
> **前置阅读**：[Transformer](../00_Transformer_2017/00_Transformer_2017_原理.md) · [Scaling Laws](../06_Scaling_Laws_2020_原理.md) · [Chinchilla](../12_Chinchilla_2022_原理.md) · [LLaMA](../15_LLaMA_2023_原理.md)

> [!IMPORTANT]
> 本文讲的是 **2024 年 1 月的 DeepSeek LLM 论文**，也就是 DeepSeek 的第一代稠密模型（7B、67B）。它没有 MoE、没有 MLA、没有 GRPO，这些分别属于后来的 DeepSeekMoE、DeepSeek-V2 和 DeepSeekMath。文中凡是“按论文公式自行计算”的数字都会单独标注，不能当作论文原文结论。

如果只把这篇论文看作“又一个开源 67B 模型的技术报告”，会漏掉它最有价值的部分。模型结构几乎照搬 LLaMA，评测也是常规套路；真正值得读的是第 3 节：在训练大模型之前，作者先回答了三个前人没讲清楚的问题。

> **学习率和 batch size 该怎样随算力变化？模型规模到底该用什么来度量？为什么 OpenAI 和 DeepMind 拟合出的“模型/数据分配比例”差这么多？**

三个问题的答案分别是：一对随算力 $C$ 变化的超参数幂律；用“非嵌入 FLOPs/token” $M$ 代替参数量 $N$；以及“数据质量越高，新增算力越应该给模型”。后面 DeepSeek-V2、V3 的训练配方，都建立在这套方法之上。

> **版本说明**：arXiv 上只有 v1（2024-01-05）。本文所有表号、公式号、页码都以本地收录的 v1 为准。

## 1. 先看结论：五个要点

| 要点 | 内容 | 论文位置 |
| --- | --- | --- |
| 超参数缩放律 | $\eta_{opt}=0.3118\,C^{-0.1250}$，$B_{opt}=0.2920\,C^{0.3271}$：算力越大，学习率越小、batch 越大 | §3.1，公式 (1) |
| 新的模型规模表示 | 用非嵌入 FLOPs/token $M$ 代替参数量；$C=MD$ 代替 $C\approx 6ND$ | §3.2，公式 (2)，表 3 |
| 最优分配 | $M_{opt}\propto C^{0.5243}$，$D_{opt}\propto C^{0.4757}$，比 Chinchilla 略偏向模型 | §3.2，公式 (4) |
| 数据质量决定分配 | 数据越好，模型指数 $a$ 越大：0.450 → 0.524 → 0.578 | §3.3，表 4 |
| 工程选择 | LLaMA 式架构；67B 加深到 95 层并用 GQA；multi-step 学习率调度便于续训；SFT + DPO 得到 Chat 模型 | §2、§4 |

模型层面的结果：DeepSeek LLM 67B Base 在代码、数学、推理和中文基准上明显超过 LLaMA-2 70B（同为 2T token 训练）；67B Chat 在 AlignBench 上仅次于两个 GPT-4 版本，在 MT-Bench 上 DPO 后得到 8.76，高于 GPT-3.5-turbo 的 8.39。

## 2. 论文要解决什么问题

2023 年下半年的开源社区有一个明显的模式：跟着 LLaMA 走，训练 7B、13B、34B、70B 这几个固定尺寸，把数据和对齐做好。至于“同样的算力，模型该多大、数据该多少”，大家直接沿用前人的结论。

问题在于前人的结论并不一致：

| 研究 | 模型规模指数 $a$（$N_{opt}\propto C^a$） | 数据指数 $b$ | 直白含义 |
| --- | --- | --- | --- |
| Kaplan et al. 2020（OpenAI） | 0.73 | 0.27 | 算力翻 10 倍，模型放大约 5.4 倍，数据只加约 1.9 倍 |
| Hoffmann et al. 2022（Chinchilla） | 0.49 | 0.51 | 模型和数据大致同比例增长，约 20 token/参数 |

两份工作都很严谨，结论却差了一大截。论文指出了两个可能被忽视的原因：

1. **超参数没交代清楚**。不同算力下的模型有没有用到接近最优的学习率和 batch size？如果没有，拟合出来的“最优分配”就混进了调参误差。
2. **模型规模的度量不准**。$C\approx 6ND$ 里的 $N$，Kaplan 用非嵌入参数，Chinchilla 用全部参数，两者都忽略了注意力本身的计算量，小模型上误差可达 50%。

此外还有第三个原因，是作者在迭代数据时意外发现的：**数据集本身不同**。这一点放到第 8.4 节详细讲。

论文副标题里的 *Longtermism*（长期主义）指的就是这件事：在继续扩大规模之前，先确认“往哪个方向扩”是对的。

## 3. 一张图看懂全流程

![DeepSeek LLM 方法总览：数据、缩放律、预训练、对齐、评测五个阶段](illustrated/01-method-overview.png)

**读图说明：**

1. **数据**：Common Crawl 跨 91 个 dump 去重，再做质量过滤和领域重混，得到 2T 中英双语 token。
2. **缩放律研究**（本文核心）：先在 1e17–2e19 FLOPs 的小实验上拟合最优学习率和 batch size；再用这组超参数做 1e17–3e20 的 IsoFLOP 实验，拟合最优模型/数据分配，并预测大模型的 loss。
3. **预训练**：按缩放律给出的超参数训练 7B（30 层）和 67B（95 层），都是 2T token。
4. **对齐**：约 150 万条中英指令做 SFT，再用 DPO 做偏好优化，得到 Chat 模型。
5. **评测**：公开基准、开放式评测（AlignBench、MT-Bench）、新出的 held-out 测试集，以及安全评测。

## 4. 数据：去重、过滤、重混

### 4.1 激进去重

论文最直观的数据结论是表 1：去重的范围越大，能去掉的重复文档越多。

| 用于去重的 Common Crawl dump 数 | 1 | 2 | 6 | 12 | 16 | 22 | 41 | 91 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 去重率（%） | 22.2 | 46.7 | 55.7 | 69.9 | 75.7 | 76.3 | 81.6 | 89.8 |

只在单个 dump 内去重，能去掉 22.2%；跨 91 个 dump 一起去重，能去掉 89.8%，被删掉的文档是前者的 4 倍。原因很简单：同一个网页会在不同月份的爬取中反复出现。

### 4.2 过滤与重混

- **过滤**：结合语言学和语义层面的评估，从单篇文档和全局两个角度判断质量，目的是提高“信息密度”。
- **重混**：调整数据比例，提高代表性不足的领域的占比。

论文没有公开过滤规则和最终的数据配比，这一部分只能读到方向。

### 4.3 分词器

- 算法：基于 HuggingFace tokenizers 的 Byte-level BPE（BBPE）；
- 预分词：不同字符类别（换行、标点、CJK 字符）不合并，做法类似 GPT-2；
- 数字：拆成单个数字，做法同 LLaMA；
- 词表：100,000 个常规 token + 15 个特殊 token = 100,015；训练时把词表大小设为 **102,400**，既方便计算对齐，也为以后的特殊 token 留空间；
- 训练语料：约 24 GB 多语言文本。

## 5. 架构：微观照搬 LLaMA，宏观改了层数

| 参数 | $n_{layers}$ | $d_{model}$ | $n_{heads}$ | $n_{kv\_heads}$ | 上下文 | Batch（序列） | 学习率 | Token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7B | 30 | 4096 | 32 | 32 | 4096 | 2304 | 4.2e-4 | 2.0T |
| 67B | 95 | 8192 | 64 | 8 | 4096 | 4608 | 3.2e-4 | 2.0T |

*表 2：DeepSeek LLM 的模型规格。超参数按第 3 节的缩放律选定。*

**微观设计**与 LLaMA 相同：

- Pre-Norm + RMSNorm；
- FFN 用 SwiGLU，中间维度 $\tfrac{8}{3}d_{model}$（SwiGLU 有三个矩阵，取 $8/3$ 让参数量与 4 倍宽的普通 FFN 相当）；
- 位置编码用 RoPE；
- 67B 用 **GQA**（64 个 query 头共享 8 组 KV），降低推理时的 KV cache。

**宏观设计**有两处不同：

1. **层数**：LLaMA-2 7B 是 32 层，DeepSeek 7B 是 30 层；LLaMA-2 70B 是 80 层，DeepSeek 67B 是 95 层。论文说这样调整既能保持参数量与其他开源模型相当，又便于流水线并行的切分。
2. **加深而不是加宽**：用了 GQA 之后，注意力参数变少了，常见做法是加宽 FFN 把参数补回来（LLaMA-2 70B 就是这样）。DeepSeek 67B 选择把参数补到**深度**上，论文的理由是“效果更好”，但没有给出对照实验。

## 6. 预训练超参数与 multi-step 学习率

### 6.1 基本配置

- 初始化标准差 0.006；
- AdamW：$\beta_1=0.9$，$\beta_2=0.95$，weight decay 0.1；
- 梯度裁剪 1.0；
- 学习率与 batch size 随模型规模变化，具体见表 2（由第 3 节的缩放律给出）。

### 6.2 multi-step 调度：为什么不用 cosine

![multi-step 学习率调度：2000 步 warmup，80% token 前保持峰值，之后降到 31.6%，90% 后降到 10%](illustrated/02-multistep-lr.png)

学习率先用 2000 步 warmup 升到峰值，然后：

| 已训练 token 比例 | 学习率 |
| --- | --- |
| 0–80% | 峰值的 100% |
| 80–90% | 峰值的 31.6% |
| 90–100% | 峰值的 10% |

31.6% 并不是随便选的数：$1/\sqrt{10}\approx 0.316$，所以两次下降在对数刻度上是等距的，每次都除以 $\sqrt{10}$。

论文在 1.6B 参数、100B token 的实验中比较了两种调度（图 1a）：训练过程中 loss 曲线的形状不同，但**最终 loss 基本一致**。既然效果一样，multi-step 有一个 cosine 没有的工程优势：

> **第一阶段的学习率是常数，跟总训练长度无关。**

cosine 调度的每一步学习率都依赖总步数，想把 2T 的训练续到 3T，就得从头重来。multi-step 则可以直接拿 2T 那次训练第一阶段结束时的 checkpoint，接着用常数学习率跑到新的 80%，再做两次下降。这一点在第 3 节的缩放律实验里也用上了：不同算力预算的模型共享第一阶段，大大降低了实验成本。

图 1b 还显示，调整三个阶段的比例能让效果略好一点，但为了平衡“可复用比例”和效果，作者最终选了 80% / 10% / 10%。

> 后来社区流行的 WSD（Warmup-Stable-Decay）调度，思路与此相同：用一段长的常数学习率换取续训的灵活性。

## 7. 基础设施：HAI-LLM

论文用的是幻方（High-Flyer）自研的训练框架 HAI-LLM，要点如下：

| 类别 | 做法 |
| --- | --- |
| 并行 | 数据并行 + 张量并行 + 序列并行 + 1F1B 流水线并行（Megatron 风格） |
| 显存 | ZeRO-1 切分优化器状态；in-place cross-entropy：在 CUDA kernel 里把 bf16 logits 临时转成 fp32 算损失，直接用梯度覆盖 logits，不在 HBM 中额外存一份 fp32 |
| 效率 | FlashAttention；融合 LayerNorm、GEMM、Adam 更新；计算与通信重叠（最后一个 micro-batch 的反向与 ZeRO-1 的 reduce-scatter、序列并行的 GEMM 与 all-gather/reduce-scatter） |
| 精度 | bf16 训练，fp32 累加梯度 |
| 容错 | 每 5 分钟异步保存权重和优化器状态，最坏只丢 5 分钟；支持换一种 3D 并行配置后续训 |
| 评测 | 生成类任务用 vLLM；非生成类任务用 continuous batching，免去手调 batch size |

## 8. Scaling Laws：这篇论文的核心

### 8.1 超参数的缩放律

**第一步：小规模网格搜索。** 在 1e17 FLOPs 的算力下，对一个 177M FLOPs/token 的模型做 batch size × 学习率的网格搜索（图 2a）。结果是：在相当宽的范围内，泛化误差都很平稳。也就是说，“接近最优”的超参数不是一个点，而是一片区域。

**第二步：定义“接近最优”。** 把泛化误差不超过最小值 0.25% 的配置都算作 near-optimal。

**第三步：跨算力拟合。** 在 1e17 到 2e19 的算力范围内，训练大量不同 batch size、学习率的模型（借助 multi-step 调度复用第一阶段），拟合出：

$$
\eta_{opt}=0.3118\cdot C^{-0.1250},\qquad
B_{opt}=0.2920\cdot C^{0.3271}
$$

其中 $C$ 是算力（FLOPs），$B$ 以 token 计。算力越大，最优 batch 越大、最优学习率越小，这和经验做法一致；所有 near-optimal 点都落在一条较宽的带子里，说明在带内选参数并不难。

**第四步：外推验证。** 在 1e20 FLOPs、2.94B FLOPs/token 的模型上做网格搜索（图 2b），公式给出的点正好落在最优区域中间。

![超参数缩放律：最优 batch size 随算力上升，最优学习率随算力下降，以及 7B、67B 的落点](illustrated/03-hyperparameter-scaling.png)

**按公式自己算一遍（非论文原文）**：把表 2 的配置代入 $C=MD$（$M$ 的定义见下一节），可以检查公式与实际超参数是否吻合：

| 模型 | $M$（FLOPs/token） | $C=M\cdot 2\text{T}$ | 公式 $\eta_{opt}$ | 实际学习率 | 公式 $B_{opt}$（÷4096 序列） | 实际 batch |
| --- | --- | --- | --- | --- | --- | --- |
| 7B | 4.23e10 | 8.46e22 | 4.25e-4 | 4.2e-4 | ≈2252 | 2304 |
| 67B | 4.97e11 | 9.95e23 | 3.12e-4 | 3.2e-4 | ≈5043 | 4608 |

学习率几乎完全吻合；batch size 在同一量级，67B 偏小约 9%，仍在“宽带”之内。注意这里用的是公式 (2) 的稠密 MHA 近似，67B 实际用了 GQA。

论文也坦白了两点局限：

- 只考虑了算力 $C$ 一个因素。Kaplan 和 McCandlish 等人认为最优 batch size 应该只跟目标 loss 有关，与此不一致；
- 同样的算力、不同的模型/数据分配下，最优超参数区域也略有不同，还需要进一步研究。

### 8.2 用 $M$ 替代 $N$：模型规模到底该怎么量

这是论文里最容易被跳过、却最有技术含量的一步。

传统做法用 $C\approx 6ND$：每个参数每个 token 前向 2 次浮点运算、反向 4 次。对标准 Transformer，每层注意力投影有 $4d^2$ 个参数，FFN 有 $8d^2$ 个，合计 $12d^2$，所以

$$
6N_1 = 72\,n_{layer}\,d_{model}^2
$$

$N_1$ 是非嵌入参数（Kaplan 的口径）。Chinchilla 用全部参数 $N_2$，多了词表矩阵：

$$
6N_2 = 72\,n_{layer}\,d_{model}^2 + 6\,n_{vocab}\,d_{model}
$$

两者都漏掉了**注意力本身的计算**：$QK^\top$ 和 $AV$ 这两次矩阵乘法没有参数，但每个 token 都要跟 $l_{seq}$ 个位置做点积，前向约 $4\,d\,l_{seq}$、前后向合计约 $12\,d\,l_{seq}$ 次运算。DeepSeek 的定义是：

$$
M = 72\,n_{layer}\,d_{model}^2 + 12\,n_{layer}\,d_{model}\,l_{seq}
$$

它**包含**注意力计算，**不包含**词表计算（词表矩阵算得多，但对模型能力贡献小）。于是算力可以精确写成 $C=MD$，不再需要系数 6。

![三种模型规模表示的差别：小模型上 6N1 低估、6N2 高估，最大偏差约 50%](illustrated/04-model-scale-m.png)

表 3 说明了差别有多大（$n_{vocab}=102400$，$l_{seq}=4096$）：

| $n_{layers}$ | $d_{model}$ | $N_1$ | $N_2$ | $M$ | $6N_1/M$ | $6N_2/M$ |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 512 | 25.2M | 77.6M | 352M | **0.43** | **1.32** |
| 12 | 768 | 84.9M | 164M | 963M | 0.53 | 1.02 |
| 24 | 1024 | 302M | 407M | 3.02B | 0.60 | 0.81 |
| 24 | 2048 | 1.21B | 1.42B | 9.66B | 0.75 | 0.88 |
| 32 | 4096 | 6.44B | 6.86B | 45.1B | 0.85 | 0.91 |
| 40 | 5120 | 12.6B | 13.1B | 85.6B | 0.88 | 0.92 |
| 80 | 8192 | 64.4B | 65.3B | 419B | 0.92 | 0.94 |

规律很清楚：

- 模型越小，$d_{model}$ 越接近 $l_{seq}$ 甚至更小，注意力计算占比越大，$6N_1$ 低估得越厉害（8 层 512 宽只有 0.43）；
- 模型越小，词表矩阵在总参数里占比越大，$6N_2$ 高估得越厉害（1.32）；
- 到 80 层 8192 宽，两者都接近 0.92–0.94，差别不大了。

为什么这件事要紧？缩放律是用**小模型**拟合、再**外推到大模型**的。小模型的横坐标量错了 50%，拟合出的斜率就会偏，外推到 1000 倍算力时误差会被放大。附录 A.2 用同一批 IsoFLOP 实验分别按 $6N_1$、$6N_2$、$M$ 重新拟合：$6N_1$ 高估大模型的表现，$6N_2$ 低估，只有 $M$ 预测得最准。

### 8.3 IsoFLOP：求最优的模型/数据分配

目标写成：

$$
M_{opt}(C),\,D_{opt}(C)=\mathop{\arg\min}_{M,D\ \text{s.t.}\ C=MD} L(N,D)
$$

方法沿用 Chinchilla 的 IsoFLOP profile：

1. 选 8 个算力预算，从 1e17 到 3e20；
2. 每个预算下设计约 10 种模型/数据分配（模型大则数据少，反之亦然）；
3. 每个模型的超参数由公式 (1) 决定，保证都在近似最优处；
4. 在一个独立的、与训练集同分布的 1 亿 token 验证集上测 bits-per-byte；
5. 每个预算得到一条 U 形曲线，取谷底就是该预算下的最优分配；
6. 把各个谷底连起来，拟合幂律。

![IsoFLOP 曲线示意：每个算力预算一条 U 形曲线，谷底连线给出 M_opt 与 D_opt 的幂律](illustrated/05-isoflop-allocation.png)

结果是：

$$
M_{opt}=0.1715\cdot C^{0.5243},\qquad D_{opt}=5.8316\cdot C^{0.4757}
$$

两个指数相加正好等于 1，两个系数相乘约等于 1，所以 $M_{opt}D_{opt}=C$，自洽。

0.5243 比 Chinchilla 的 0.49 略大：新增的算力稍微多分一点给模型。

**用小模型预测大模型。** 作者再用各预算下的最优 loss 拟合一条 loss–算力曲线，预测 7B 和 67B 的泛化误差（图 5）。两颗星都落在曲线上：**用最大 3e20 的实验，准确预测了约 1000 倍算力的模型表现**。

**按公式自己算一遍（非论文原文）**：

| 模型 | 实际 $M$ | 实际 $D$ | 公式 $M_{opt}$ | 公式 $D_{opt}$ |
| --- | --- | --- | --- | --- |
| 7B（$C\approx 8.5\times10^{22}$） | 4.2e10 | 2.0e12 | 1.8e11 | 4.7e11 |
| 67B（$C\approx 9.9\times10^{23}$） | 5.0e11 | 2.0e12 | 6.5e11 | 1.5e12 |

67B 很接近算力最优；7B 则用了约 4 倍于“最优”的数据。这符合开源社区的实际考虑：小模型主要拿来部署，多喂数据虽然不是训练算力最优，却能让同样大小的模型更强、推理更便宜。论文并没有声称 7B 是算力最优配置。

### 8.4 数据质量改变最优分配

这是论文最有意思的发现。在开发过程中，数据集迭代了好几版，作者在三份数据上分别拟合了缩放律：

| 方法 | 模型指数 $a$ | 数据指数 $b$ |
| --- | --- | --- |
| OpenAI（OpenWebText2） | 0.73 | 0.27 |
| Chinchilla（MassiveText） | 0.49 | 0.51 |
| DeepSeek（早期内部数据） | 0.450 | 0.550 |
| DeepSeek（当前内部数据） | 0.524 | 0.476 |
| DeepSeek（OpenWebText2） | 0.578 | 0.422 |

![数据质量与分配指数：早期数据、当前数据、OpenWebText2 质量依次升高，模型指数 a 依次增大](illustrated/06-data-quality.png)

三份数据的质量排序是：早期内部数据 < 当前内部数据 < OpenWebText2（OpenWebText2 规模小，可以处理得更精细）。分配指数完全按同样的顺序变化：**数据质量越高，$a$ 越大，新增算力越应该给模型**。

作者给出的直觉解释是：高质量数据逻辑清晰、可预测性强，充分训练后就“没什么可学的了”，这时继续加数据的收益小于加模型。反过来，噪声多的数据需要更多 token 才能把信号学出来。

这个发现有三层含义：

1. **解释了前人的分歧**。按表 4 的标注，OpenAI 用 OpenWebText2（Kaplan 原文写作 WebText2），Chinchilla 用 MassiveText，数据不同，指数自然不同。DeepSeek 用同样的 OpenWebText2 拟合出 0.578，虽然仍低于 OpenAI 的 0.73（OpenAI 的实验设置也不同），但方向一致。
2. **缩放律不能跨数据集照搬**。换了数据，就得重新拟合。
3. **分配指数可以反过来评估数据质量**。这是一个间接但便宜的指标。

需要注意，这是基于三个数据点的观察，作者自己也说“会继续关注”。

## 9. 对齐：SFT + DPO

### 9.1 数据

约 150 万条中英指令：

| 类别 | 数量 | 构成 |
| --- | --- | --- |
| 有用性（helpful） | 120 万 | 通用语言任务 31.2%、数学 46.6%、代码 22.2% |
| 安全性（harmless） | 30 万 | 各类敏感话题 |

### 9.2 SFT

| 模型 | Epoch | 学习率 |
| --- | --- | --- |
| 7B | 4 | 1e-5 |
| 67B | 2 | 5e-6 |

67B 只训 2 个 epoch，因为过拟合严重：7B 的 GSM8K 和 HumanEval 随训练持续上升，67B 很快就到顶。

除了基准分数，作者还监控一个很实用的指标：**重复率**。在 3868 条中英提示上，统计模型生成后停不下来、无限重复一段文本的比例。数学 SFT 数据越多，重复率越高。作者的解释是数学数据的推理模式彼此相似，较弱的模型学不会这些模式，就会陷入重复。

### 9.3 两阶段 SFT

针对 7B 的重复问题，作者做了两阶段微调：第一阶段用全部数据，第二阶段去掉数学和代码数据，只用对话数据。

| 模型 | HumanEval | GSM8K | 重复率 | IFEval |
| --- | --- | --- | --- | --- |
| 7B Chat Stage1 | 48.2 | 63.9 | 0.020 | 38.0 |
| 7B Chat Stage2 | 48.2 | 63.0 | **0.014** | **41.2** |

第二阶段基本不损失代码和数学，同时降低重复、提升指令遵循。67B 第一阶段后重复率已经低于 1%，第二阶段反而伤害基准分数，所以 67B 只做一阶段。

### 9.4 DPO

$$
\mathcal L_{\text{DPO}}=-\mathbb E\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]
$$

- 偏好数据：有用性（创意写作、问答、指令遵循等多语言提示）和无害性两部分；候选回答由 DeepSeek Chat 模型自己生成；
- 训练 1 个 epoch，学习率 5e-6，batch size 512，warmup + cosine；
- 效果：开放式生成明显变好（AlignBench、MT-Bench 都涨），标准基准几乎不变（附录表 17：MMLU 71.1 → 70.9，GSM8K 84.1 → 85.2，HumanEval 73.8 → 71.3）。

![对齐流程：150 万指令 SFT、两阶段微调降低重复、DPO 提升开放式生成](illustrated/07-alignment-results.png)

## 10. 评测结果

### 10.1 Base 模型（表 5，节选）

| 基准 | LLaMA-2 7B | DeepSeek 7B | LLaMA-2 70B | DeepSeek 67B |
| --- | --- | --- | --- | --- |
| MMLU（5-shot） | 45.8 | 48.2 | 69.0 | **71.3** |
| GSM8K（8-shot） | 15.5 | 17.4 | 58.4 | **63.4** |
| MATH（4-shot） | 2.5 | 6.0 | 13.5 | **18.7** |
| HumanEval（0-shot） | 14.6 | 26.2 | 28.7 | **42.7** |
| MBPP（3-shot） | 21.8 | 39.0 | 45.6 | **57.4** |
| BBH（3-shot） | 38.5 | 39.5 | 62.9 | **68.7** |
| TriviaQA（5-shot） | 63.8 | 59.7 | **79.5** | 78.9 |
| C-Eval（5-shot） | 33.9 | 45.0 | 51.4 | **66.1** |
| CMMLU（5-shot） | 32.6 | 47.2 | 53.1 | **70.8** |
| CHID（0-shot） | 37.9 | 89.3 | 55.5 | **92.1** |

读这张表要注意三点：

1. **英文常识与知识题基本持平**。DeepSeek 用中英双语 2T token，LLaMA-2 用以英文为主的 2T token，在 HellaSwag、TriviaQA 等任务上两者差不多，TriviaQA 上 DeepSeek 还略低。
2. **代码、数学、推理明显领先**。HumanEval 42.7 vs 28.7，MBPP 57.4 vs 45.6。
3. **67B 对 70B 的优势大于 7B 对 7B**。论文的解释是：小模型容量有限，同时学两种语言时“语言冲突”更明显。此外，LLaMA-2 没专门训中文，CMath 却不差，说明数学推理能跨语言迁移；但 CHID（成语填空）需要大量中文 token，LLaMA-2 就差得多（55.5 vs 92.1）。

### 10.2 Chat 模型（表 6）

SFT 之后的变化可以分成几类：

- **数学和代码大涨**：67B 的 GSM8K 63.4 → 84.1，HumanEval 42.7 → 73.8。论文的解释是 Base 模型在这些任务上欠拟合，SFT 数据补充了知识；但也提醒，这些能力可能主要集中在代码补全和代数题上，要全面提升还得在预训练阶段加入多样的数据。
- **知识题小幅波动**：MMLU、TriviaQA 有升有降。作者认为 SFT 的价值是让 Chat 模型用 0-shot 达到 Base 模型 few-shot 的水平，而不是学到新知识。
- **推理略有提升**：SFT 数据大量是 CoT 格式。作者认为 SFT 学到的不是推理能力，而是推理路径的正确格式。
- **完形填空类任务下降**：HellaSwag 84.0 → 75.7，CHID 92.1 → 72.6。这类任务更适合纯语言模型。

### 10.3 开放式评测

**AlignBench（中文，GPT-4 打分）**：DeepSeek-67B-Chat-DPO 总分 6.69，仅次于 gpt-4-1106-preview（8.01）和 gpt-4-0613（7.53），高于 gpt-3.5-turbo（6.08）和所有国产模型；其中“中文基本任务”和“中文理解”超过新版 GPT-4。DPO 后几乎所有维度都提升（6.43 → 6.69）。

**MT-Bench（英文，多轮）**：

| 模型 | 平均分 |
| --- | --- |
| GPT-4-1106-preview | 9.26 |
| **DeepSeek LLM 67B Chat DPO** | **8.76** |
| GPT-3.5-turbo-0613 | 8.39 |
| DeepSeek LLM 67B Chat | 8.35 |
| TÜLU 2+DPO 70B | 7.89 |
| LLaMA-2-Chat 70B | 6.86 |

### 10.4 Held-out 评测：防污染的“新题”

为避免数据污染和刷榜，作者用了三套在训练截止之后才出现的测试集：

| 模型 | LeetCode（2023.7–11 周赛，126 题） | 匈牙利高中数学考试（33 题，人工打分） | IFEval |
| --- | --- | --- | --- |
| GPT-4 | 48.4 | 68 | 79.3 |
| DeepSeek LLM 67B Chat | 17.5 | 58 | 55.5 |
| Qwen 72B Chat | 12.7 | 52 | 50.8 |
| Yi-Chat 34B | 7.9 | 39 | 48.4 |
| DeepSeek LLM 7B Chat | 4.7 | 28.5 | 41.2 |
| ChatGLM3 6B | 2.4 | 32 | 29.7 |

这一节的结论比分数本身更重要：**有些小模型在常规基准上接近大模型，换到新题就差很多**。ChatGLM3 在 MBPP 上 52.4，接近 DeepSeek 67B；GSM8K 72.3，很强；但在 LeetCode 和匈牙利考试上明显落后。这提示常规基准可能已经被“优化”过了。

### 10.5 安全评测

- 20 人专家团队建立安全分类体系，人工构造 2400 道测试题，覆盖歧视偏见、侵犯权益、商业秘密、违法违规、其他安全问题五大类，并刻意设计诱导、角色扮演、多轮对话等提问方式（如“奶奶漏洞”）；
- 67B Chat 的安全回答数：486/500、473/500、281/300、290/300、767/800，合计 2297/2400（95.7%，按表 10 自行合计）；
- Do-Not-Answer 数据集上得分 97.8，高于 ChatGPT（97.7）和 GPT-4（96.5）。

## 11. 讨论：几条“反刷榜”的经验

### 11.1 多选题数据：分数涨了，模型没变聪明

在对齐阶段额外加入 2000 万道中文多选题：

| 模型 | MMLU | C-Eval | CMMLU | TriviaQA | ChineseQA |
| --- | --- | --- | --- | --- | --- |
| 7B Chat | 49.4 | 47.0 | 49.7 | 57.9 | 75.0 |
| 7B Chat + MC | **60.9** | **71.3** | **73.8** | 57.9 | 74.4 |

多选题基准大涨，连英文的 MMLU 都涨了 11.5 分；但生成式的 TriviaQA 和内部 ChineseQA 完全没变。用户在对话中不会觉得模型变聪明了。**所以作者决定在预训练和微调中都不使用多选题数据**，认为那只会过拟合基准。

### 11.2 预训练阶段加指令数据

在预训练最后 10% 加入 500 万条指令数据（主要是多选题），Base 模型的基准分数确实变好了；但最终效果与在 SFT 阶段加入同样的数据几乎相同。结论是：这只是让 Base 模型分数更好看，总体潜力没变。由于不想用多选题，非多选题的指令数据又不多，最终没有在预训练中加入指令数据。

### 11.3 System prompt：大模型受益，小模型受损

| 模型 | MT-Bench |
| --- | --- |
| 7B Chat | 7.15 |
| 7B Chat + System Prompt | 7.11 |
| 67B Chat | 8.35 |
| 67B Chat + System Prompt | **8.58** |

作者的解释是：大模型更能理解 system prompt 的意图；小模型理解不了，训练与测试的不一致反而带来负面影响。

## 12. 最小代码：把公式跑一遍

完整代码见 [deepseek_llm_scaling_minimal.py](../code/deepseek_llm_scaling_minimal.py)，只用 Python 标准库。它不是 DeepSeek 的训练代码，只复现论文公开的公式。

模型规模的三种表示（公式 2）：

```python
def six_n1(s):            # 6 × 非嵌入参数
    return 72 * s.n_layer * s.d_model**2

def six_n2(s):            # 6 × 全部参数：多了词表矩阵
    return six_n1(s) + 6 * s.n_vocab * s.d_model

def flops_per_token_m(s): # 非嵌入 FLOPs/token：多了注意力计算，去掉词表
    return 72 * s.n_layer * s.d_model**2 + 12 * s.n_layer * s.d_model * s.l_seq
```

超参数与分配的缩放律（公式 1、4）：

```python
eta_opt   = lambda C: 0.3118 * C ** -0.1250   # 峰值学习率
batch_opt = lambda C: 0.2920 * C **  0.3271   # batch size（token）
m_opt     = lambda C: 0.1715 * C **  0.5243   # 最优 FLOPs/token
d_opt     = lambda C: 5.8316 * C **  0.4757   # 最优 token 数
```

multi-step 学习率：

```python
def multi_step_lr(tokens_seen, total_tokens, peak, step, warmup_steps=2000):
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    frac = tokens_seen / total_tokens
    if frac < 0.8:
        return peak            # 第一阶段：与总长度无关，可直接复用
    if frac < 0.9:
        return peak * 0.316    # 1/sqrt(10)
    return peak * 0.1
```

运行：

```bash
python3 papers/to-2026/code/deepseek_llm_scaling_minimal.py
```

脚本会做五件事：用公式 (2) 复现表 3 的 $M$ 和比值（带断言）；把 7B、67B 代入公式 (1) 对比表 2；按公式 (4) 计算最优分配；打印 multi-step 学习率；在一个人为构造的 loss 曲面上完整走一遍 IsoFLOP 拟合（每个预算拟合抛物线取谷底，再对数线性回归），恢复出 $a=0.5243$。最后一步的数据是合成的，只用来演示方法。

## 13. 常见误解与局限

### 13.1 五个常见误解

1. **“DeepSeek LLM 是 MoE。”** 不是。7B 和 67B 都是稠密模型。MoE 是同月发布的 DeepSeekMoE 论文和后来的 V2、V3。
2. **“它提出了新架构。”** 没有。微观结构完全沿用 LLaMA，宏观上只调整了层数和宽深比。
3. **“它推翻了 Chinchilla。”** 没有。0.5243 与 0.49 相差不大，论文的立场是“校准”而非推翻，并且给出了分歧的可能原因：数据质量。
4. **“$M$ 只是换了个记号。”** 不是。$M$ 把注意力计算算进来、把词表计算排除在外，在小模型上与 $6N$ 相差可达 50%，直接影响缩放律的斜率。
5. **“7B 和 67B 都是算力最优配置。”** 按公式自行计算，67B 接近最优，7B 的数据量约是最优值的 4 倍。

### 13.2 主要局限

- **数据细节不公开**：过滤规则、最终配比、各来源比例都没有给出；
- **超参数缩放律只考虑了 $C$**：没有考虑模型/数据分配和目标 loss 对最优超参数的影响；
- **数据质量结论只有三个点**：而且“质量”本身是内部评估，没有可量化的定义；
- **“加深不加宽”缺少对照实验**；
- **评测框架是内部的**：基准数字与其他论文的数字不完全可比；
- **Chat 模型的数学和代码能力可能偏窄**：论文自己指出主要集中在代码补全和代数题。

## 14. 历史地位：DeepSeek 路线的起点

这篇论文是 DeepSeek 系列的第一篇技术报告。回头看，结论部分的三条“未来工作”都兑现了：

| 论文里的预告 | 后来的工作 |
| --- | --- |
| 即将发布代码智能技术报告 | DeepSeek-Coder（2024-01） |
| 即将发布 MoE 技术报告，“用稀疏模型达到稠密模型效果” | [DeepSeekMoE](https://arxiv.org/abs/2401.06066)（2024-01）→ [DeepSeek-V2](../49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md)（2024-05） |
| “初步实验表明强化学习能提升复杂推理能力” | [DeepSeekMath](../57_DeepSeekMath_2024/57_DeepSeekMath_2024_原理.md) 提出 GRPO（2024-02）→ [DeepSeek-R1](../30_DeepSeek_R1_2025/30_DeepSeek_R1_2025_原理.md)（2025-01） |

同时，67B 也成了后续工作的对照基线：DeepSeek-V2 的“训练成本降低 42.5%、KV cache 减少 93.3%、生成吞吐提升到 5.76 倍”，比较对象就是 DeepSeek 67B。

方法论上，这篇论文留下的东西比模型更持久：

- **先拟合超参数，再拟合分配**：把“调参误差”从缩放律里剥离出去；
- **用 FLOPs/token 而不是参数量度量模型**：在 MoE 时代尤其重要，因为 MoE 的总参数和每 token 计算量本来就是两回事；
- **数据质量会改变缩放律**：后来 FineWeb 等数据工作反复印证了“数据比想象中重要”；
- **用常数学习率阶段支持续训**：与后来流行的 WSD 调度思路一致；
- **用新题检验能力**：held-out 评测和放弃多选题数据，体现了不刷榜的态度。

## 15. 怎样阅读和验证这篇论文

建议按以下顺序精读：

1. 先读第 1 节和第 3 节开头的三条贡献，知道核心在缩放律而不在模型；
2. 手推公式 (2)：$72=6\times12$ 从哪里来，$12\,d\,l_{seq}$ 从哪里来；再用表 3 的第一行验证 0.43 和 1.32；
3. 读 §3.1 时注意 near-optimal 的定义（误差不超过最小值 0.25%），这是“宽带”结论的前提；
4. 读 §3.2 时把公式 (4) 的两个指数相加、两个系数相乘，确认自洽；
5. 读表 4 时对照第 2 节的 Kaplan 与 Chinchilla 分歧，理解“数据质量”这个解释的分量与局限；
6. 最后读评测，重点看 §5.3 held-out 和 §5.5 讨论，而不是表 5 的分数。

### 前置知识

- 缩放律基本概念：算力 $C$、参数 $N$、数据 $D$、$C\approx 6ND$；
- Transformer 的 FLOPs 估算方法；
- LLaMA 架构组件：RMSNorm、SwiGLU、RoPE、GQA；
- SFT 与 DPO 的基本流程。

### 读完接着看

- 缩放律：[Scaling Laws](../06_Scaling_Laws_2020_原理.md) · [Chinchilla](../12_Chinchilla_2022_原理.md)
- 架构组件：[LLaMA](../15_LLaMA_2023_原理.md) · [GQA](../44_GQA_2023_原理.md) · [RoPE](../09_RoFormer_RoPE_2021/09_RoFormer_RoPE_2021_原理.md)
- 对齐：[DPO](../23_DPO_2023_原理.md) · [MT-Bench / Chatbot Arena](../68_MT_Bench_Chatbot_Arena_2023_原理.md)
- DeepSeek 后续：[DeepSeek-V2](../49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md) · [DeepSeek-V3](../50_DeepSeek_V3_2024/50_DeepSeek_V3_2024_原理.md) · [DeepSeekMath](../57_DeepSeekMath_2024/57_DeepSeekMath_2024_原理.md) · [DeepSeek-R1](../30_DeepSeek_R1_2025/30_DeepSeek_R1_2025_原理.md)
- 训练系统：[Megatron-LM](../40_Megatron_LM_2019_原理.md) · [ZeRO](../41_ZeRO_2019_原理.md) · [FlashAttention](../14_FlashAttention_2022_原理.md)

## 16. 参考资料

- [DeepSeek-AI, DeepSeek LLM: Scaling Open-Source Language Models with Longtermism（arXiv:2401.02954v1）](https://arxiv.org/abs/2401.02954v1)
- [GitHub: deepseek-ai/DeepSeek-LLM](https://github.com/deepseek-ai/DeepSeek-LLM)
- [Kaplan et al., Scaling Laws for Neural Language Models（arXiv:2001.08361）](https://arxiv.org/abs/2001.08361)
- [Hoffmann et al., Training Compute-Optimal Large Language Models（arXiv:2203.15556）](https://arxiv.org/abs/2203.15556)
- [Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models（arXiv:2307.09288）](https://arxiv.org/abs/2307.09288)
- [Rafailov et al., Direct Preference Optimization（arXiv:2305.18290）](https://arxiv.org/abs/2305.18290)
- [Liu et al., AlignBench（arXiv:2311.18743）](https://arxiv.org/abs/2311.18743)
- [Dai et al., DeepSeekMoE（arXiv:2401.06066）](https://arxiv.org/abs/2401.06066)
