# GLU Variants 详解：给 FFN 加一道门，SwiGLU 从这里来

![GLU Variants 图解封面：标准 FFN 与门控 FFN 的结构对比，以及表 1 的困惑度排序](illustrated/00-cover.png)

> **论文**：*GLU Variants Improve Transformer*<br>
> **作者**：Noam Shazeer（Google）<br>
> **首次公开**：2020-02-12（arXiv v1，唯一版本）；未在会议发表<br>
> **本文依据**：[arXiv:2002.05202v1](https://arxiv.org/abs/2002.05202v1) · 本地 PDF：[GLU_Variants_Improve_Transformer_arXiv_v1.pdf](GLU_Variants_Improve_Transformer_arXiv_v1.pdf)<br>
> **关键词**：FFN、Gated Linear Unit、Bilinear、ReGLU、GEGLU、SwiGLU、等参数对比、T5<br>
> **配套**：[故事版](GLU_Variants_2020_storytelling.html) · [方法图解（8 张）](illustrated/glu-variants-illustrated.md) · [零依赖代码：八种 FFN、等参数换算与门控玩具实验](../code/glu_variants_minimal.py)<br>
> **前置阅读**：[Transformer](../00_Transformer_2017/00_Transformer_2017_原理.md) · [T5](../04_T5_2020/04_T5_2020_原理.md) · [Pre-LN 分析](../98_Pre_LN_2020/98_Pre_LN_2020_原理.md)

> [!IMPORTANT]
> 这篇论文**没有发明 GLU**，也没有发明 Swish 或 GELU。GLU 来自 Dauphin et al.（2016）的门控卷积语言模型，Swish 来自 Ramachandran et al.（2017）的激活函数搜索。这篇论文做的事情很具体：**把 GLU 及其变体放进 Transformer 的 FFN，在参数量和计算量严格相等的条件下，和 ReLU / GELU / Swish 比一次**。论文只有 4 页正文，实验只在 T5-base 一个规模上做，作者明确说不解释为什么有效。

Transformer 每一层有两个子层：注意力和 FFN。注意力负责 token 之间交流信息，FFN 负责每个位置自己“想一想”。2017 年以来，大家花了大量精力改注意力，FFN 却几乎没人动：两个矩阵，中间一个 ReLU，最多换成 GELU。

这篇论文只改了 FFN 的一个地方：

> **把“线性变换 + 激活函数”换成两路线性变换的逐元素乘积，其中一路先过激活函数当作“门”。为了不多花参数，把隐藏层宽度缩到原来的 2/3。这样改完，预训练困惑度稳定下降，下游任务多数变好。**

今天的 LLaMA、Mistral、Qwen、DeepSeek 等模型的 FFN 都是 SwiGLU，Gemma 用 GeGLU。追根溯源，都是这篇 4 页的论文。

## 1. 先看结论：五个要点

| 要点 | 内容 | 论文位置 |
| --- | --- | --- |
| 门控 FFN 的形式 | $\mathrm{FFN}_{\mathrm{GLU}}(x)=(\sigma(xW)\otimes xV)W_2$，把 $\sigma$ 换成其他函数得到 Bilinear、ReGLU、GEGLU、SwiGLU | §2，式 4–6 |
| 公平对比的做法 | 门控 FFN 有 3 个矩阵，于是 $d_{ff}$ 从 3072 缩到 2048，参数和计算量与基线相同 | §2、§3.1 |
| 预训练困惑度 | 524K 步时 GEGLU 1.633、SwiGLU 1.636，基线 ReLU 1.677；五种门控变体全部优于三种单矩阵 FFN | 表 1 |
| 只换激活没用 | GELU 1.679、Swish 1.683，和 ReLU 1.677 基本持平甚至略差；门控才是关键 | 表 1 |
| 下游任务 | GLUE、SuperGLUE、SQuAD 上门控变体多数领先，但单次微调、结果有噪声 | 表 2–4 |

## 2. 背景：Transformer 的 FFN 长什么样

### 2.1 原始 FFN

原始 Transformer 的 FFN 对每个位置独立计算：

$$
\mathrm{FFN}(x,W_1,W_2,b_1,b_2)=\max(0,\,xW_1+b_1)\,W_2+b_2
$$

$x$ 是 $d_{model}$ 维的隐状态，先升到 $d_{ff}$ 维（通常是 $4d_{model}$），过 ReLU，再降回来。论文沿用 T5 代码库的写法，去掉了偏置：

$$
\mathrm{FFN}_{\mathrm{ReLU}}(x,W_1,W_2)=\max(xW_1,0)\,W_2
$$

FFN 的参数量很大。以 T5-base 为例，$d_{model}=768$、$d_{ff}=3072$，一层 FFN 有 $2\times768\times3072\approx4.7\mathrm{M}$ 参数，是注意力子层（$4\times768^2\approx2.4\mathrm{M}$）的两倍。

### 2.2 换激活函数的尝试

在这篇论文之前，对 FFN 的改动主要是换激活函数：

- **GELU**：$\mathrm{GELU}(x)=x\Phi(x)$，$\Phi$ 是标准正态分布函数。BERT、GPT-2 都用它。
- **Swish**：$\mathrm{Swish}_\beta(x)=x\,\sigma(\beta x)$，来自 Google 的激活函数自动搜索。$\beta=1$ 时也叫 SiLU。

$$
\mathrm{FFN}_{\mathrm{GELU}}=\mathrm{GELU}(xW_1)W_2,\qquad
\mathrm{FFN}_{\mathrm{Swish}}=\mathrm{Swish}_1(xW_1)W_2
$$

这两个函数和 ReLU 的区别在 0 附近：ReLU 在 0 处折断，负半轴全是 0；GELU 和 Swish 是平滑的，负半轴有一点负值。配套代码第 1 节打印了它们的取值。

### 2.3 GLU 的来历

Dauphin et al.（2016）在用卷积网络做语言模型时提出了门控线性单元（GLU）：

$$
\mathrm{GLU}(x,W,V,b,c)=\sigma(xW+b)\otimes(xV+c)
$$

两路线性变换，一路过 sigmoid 变成 0 到 1 之间的“门”，再和另一路逐元素相乘。门决定另一路的信息放行多少。他们还提到，不加 sigmoid 直接相乘也可以，称为 **Bilinear** 层（归功于 Mnih & Hinton 2007）。

这个思路和 LSTM 的门很像，只是没有时间上的递归。

## 3. 方法：五种门控 FFN

### 3.1 GLU 的变体

把 sigmoid 换成别的函数，就得到一族变体（式 5）：

$$
\begin{aligned}
\mathrm{ReGLU}(x)&=\max(0,\,xW)\otimes xV\\
\mathrm{GEGLU}(x)&=\mathrm{GELU}(xW)\otimes xV\\
\mathrm{SwiGLU}(x)&=\mathrm{Swish}_\beta(xW)\otimes xV
\end{aligned}
$$

名字的规律：激活函数名 + GLU。ReGLU 用 ReLU，GEGLU 用 GELU，SwiGLU 用 Swish。

### 3.2 放进 FFN

论文用这些门控单元替换 FFN 的“第一个线性变换 + 激活函数”，第二个线性变换 $W_2$ 保留，同样去掉偏置（式 6）：

$$
\begin{aligned}
\mathrm{FFN}_{\mathrm{GLU}}&=(\sigma(xW)\otimes xV)\,W_2\\
\mathrm{FFN}_{\mathrm{Bilinear}}&=(xW\otimes xV)\,W_2\\
\mathrm{FFN}_{\mathrm{ReGLU}}&=(\max(0,xW)\otimes xV)\,W_2\\
\mathrm{FFN}_{\mathrm{GEGLU}}&=(\mathrm{GELU}(xW)\otimes xV)\,W_2\\
\mathrm{FFN}_{\mathrm{SwiGLU}}&=(\mathrm{Swish}_1(xW)\otimes xV)\,W_2
\end{aligned}
$$

结构上，原来是 $x\to W_1\to$ 激活 $\to W_2$ 一条路；现在是 $x$ 同时进入 $W$（门路）和 $V$（值路），门路过激活，两路逐元素相乘，再进 $W_2$。

![标准 FFN 与门控 FFN 的结构对比](illustrated/01-method-overview.png)

### 3.3 等参数：$d_{ff}$ 乘 2/3

门控 FFN 有 $W$、$V$、$W_2$ 三个矩阵，原 FFN 只有两个。如果 $d_{ff}$ 不变，参数量会多 50%，比较就不公平了。论文的处理是把 $d_{ff}$ 缩到原来的 2/3：

| FFN | 矩阵数 | $d_{ff}$ | 每层参数 |
|---|---:|---:|---:|
| ReLU / GELU / Swish | 2 | 3072 | $2\times768\times3072=4{,}718{,}592$ |
| GLU 及四种变体 | 3 | 2048 | $3\times768\times2048=4{,}718{,}592$ |

两者完全相等。每个 token 的乘加次数等于矩阵参数数，所以计算量也相等。门控多出的逐元素乘法和激活只是 $O(d_{ff})$，相对 $O(d_{model}\cdot d_{ff})$ 的矩阵乘可以忽略。

这个 2/3 后来成了惯例。LLaMA 的 FFN 宽度写作 $\frac{2}{3}\cdot4d$，再向上取整到 256 的倍数：

| 模型 | $d$ | $\frac23\cdot4d$ | 取整后 | 公开配置 |
|---|---:|---:|---:|---:|
| LLaMA-7B | 4096 | 10922.7 | 11008 | 11008 |
| LLaMA-13B | 5120 | 13653.3 | 13824 | 13824 |
| LLaMA-65B | 8192 | 21845.3 | 22016 | 22016 |

![等参数换算：三个矩阵、d_ff 乘 2/3](illustrated/03-param-matching.png)

### 3.4 门控在做什么

论文不解释为什么门控有效。从公式可以看出一个直观的差别：

- ReLU FFN 的每个隐单元是 $\max(0,\,x\cdot w_j)$，对 $x$ 是分段线性的；
- Bilinear 的每个隐单元是 $(x\cdot w_j)(x\cdot v_j)$，是 $x$ 的**二次型**；
- SwiGLU / GEGLU 的每个隐单元是“平滑激活 × 线性”，同样包含乘法交互。

换句话说，门控让 FFN 可以直接表示特征之间的乘法关系，而 ReLU FFN 只能用很多折线去近似。配套代码第 3 节做了一个玩具实验：拟合 $y=x_0x_1$，参数都是 30 个，Bilinear 和 SwiGLU 的测试误差接近 0，ReLU 约 0.07。

这只是一个示意。真实语言模型里门控起作用的机制，论文没有讨论，后来的研究也没有定论。

![门控的作用：乘法交互与选择性放行](illustrated/02-gating-mechanism.png)

## 4. 实验设置

### 4.1 模型

完全沿用 T5-base 的代码、架构和训练任务：

| 项目 | 设置 |
|---|---|
| 结构 | encoder-decoder，各 12 层 |
| $d_{model}$ | 768 |
| 注意力 | 12 头，$d_k=d_v=64$ |
| $d_{ff}$ | 两矩阵 FFN 3072；门控 FFN 2048 |
| 偏置 | 全部去掉 |

### 4.2 预训练

| 项目 | 设置 |
|---|---|
| 数据与目标 | C4 上的 span 填空（span corruption） |
| 步数 | 524,288 步；另训 4 个 65,536 步的短模型测方差 |
| batch | 128 条，输入 512 token，输出 114 token |
| 优化器 | Adafactor，逆平方根学习率，最后 10% 线性衰减 |
| dropout | **预训练不用 dropout**（与 T5 原文不同，作者发现效果更好） |
| 硬件 | 32 核 TPUv2，每步约 0.15 秒 |
| 指标 | C4 留出集上的 log-perplexity |

### 4.3 微调

在 SQuAD、GLUE、SuperGLUE 的混合数据上**只微调一次**（T5 原文是每个任务分别微调），131,072 步，学习率 1e-3，dropout 0.1，嵌入矩阵冻结。每个任务报告所有 checkpoint 中最好的开发集分数。

## 5. 结果

### 5.1 预训练困惑度（表 1）

| FFN | 65,536 步（4 次均值，括号为标准差） | 524,288 步 |
|---|---:|---:|
| ReLU（基线） | 1.997 (0.005) | 1.677 |
| GELU | 1.983 (0.005) | 1.679 |
| Swish | 1.994 (0.003) | 1.683 |
| GLU | 1.982 (0.006) | 1.663 |
| Bilinear | 1.960 (0.005) | 1.648 |
| **GEGLU** | **1.942** (0.004) | **1.633** |
| **SwiGLU** | 1.944 (0.010) | 1.636 |
| ReGLU | 1.953 (0.003) | 1.645 |

几点读法：

1. **门控是关键，激活函数是次要的。** 只换激活（GELU、Swish）几乎没有改善，524K 步时甚至略差于 ReLU；而五种门控变体全部优于三种单矩阵 FFN。
2. **连不加激活的 Bilinear 都赢了。** Bilinear 的门路没有任何非线性，困惑度 1.648，仍比 ReLU 低 0.029。这说明收益主要来自“两路相乘”这个结构。
3. **门路用平滑激活最好。** GEGLU、SwiGLU 最好，ReGLU 次之，原始的 sigmoid GLU 最弱。sigmoid 把门压在 0 到 1 之间，可能限制了表达。
4. **差距远大于噪声。** 65K 步时 GEGLU 比 ReLU 低 0.055，是标准差的十倍左右。换算成困惑度，GEGLU / SwiGLU 约为 ReLU 的 96%。

![表 1：预训练困惑度](illustrated/05-perplexity-results.png)

### 5.2 下游任务（表 2–4）

| FFN | GLUE 平均 | SuperGLUE 平均 | SQuAD EM / F1 |
|---|---:|---:|---:|
| ReLU | 83.80 | 72.76 | 83.18 / 90.87 |
| GELU | 83.86 | 72.98 | 83.09 / 90.79 |
| Swish | 83.60 | 72.40 | 83.25 / 90.76 |
| GLU | 84.20 | 73.95 | 82.88 / 90.69 |
| GEGLU | 84.12 | 73.96 | 83.55 / 91.12 |
| Bilinear | 83.79 | 73.81 | **83.82** / 91.06 |
| SwiGLU | 84.36 | **74.56** | 83.42 / 91.03 |
| ReGLU | **84.67** | 73.66 | 83.53 / **91.18** |
| T5 原文（Raffel et al.） | 83.28 | 71.36 | 80.88 / 88.81 |
| T5 原文的标准差 | 0.235 | 0.416 | 0.343 / 0.226 |

门控变体在多数任务上领先，但没有一个变体在所有任务上都最好。SuperGLUE 平均分上 SwiGLU 比 ReLU 高 1.8，是 T5 原文标准差的 4 倍多；GLUE 和 SQuAD 上的差距则只有一到两个标准差。论文自己也说“结果有噪声”。

表中 T5 原文的数字明显更差，作者认为是因为 T5 原文在预训练时用了 dropout。这一行和本文的 ReLU 是同一个模型，只是训练配方不同。

![下游任务结果](illustrated/06-downstream-results.png)

### 5.3 结论原文

论文结尾的一句话很出名：

> “We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence.”
>
> 我们无法解释这些结构为什么有效；和其他一切一样，我们把它们的成功归功于神的眷顾。

## 6. 最小代码

[glu_variants_minimal.py](../code/glu_variants_minimal.py) 只用 Python 标准库，运行不到 1 秒：

```bash
python3 papers/to-2026/code/glu_variants_minimal.py
```

核心实现就两个函数：

```python
def ffn_two(x, W1, W2, act):
    """式 2–3：act(x W1) W2"""
    h = [act(v) for v in matvec(x, W1)]
    return matvec(h, W2)

def ffn_glu(x, W, V, W2, act):
    """式 6：(act(x W) ⊗ x V) W2；act 取 sigmoid / 恒等 / ReLU / GELU / Swish"""
    a = matvec(x, W)
    b = matvec(x, V)
    h = [act(ai) * bi for ai, bi in zip(a, b)]
    return matvec(h, W2)
```

输出分四节：

1. 八种 FFN 在玩具尺寸上的前向计算，以及 ReLU / GELU / Swish / sigmoid 的取值表；
2. 等参数换算：T5-base 两种 FFN 都是 4,718,592 参数；LLaMA 三个尺寸的 $d_{ff}$ 都能由 $\frac23\cdot4d$ 取整复现；
3. 门控玩具实验：拟合 $y=x_0x_1$，ReLU 测试 MSE 约 0.073，Bilinear 约 0，SwiGLU 约 0.0002（参数都是 30 个）；
4. 重读表 1：每个变体相对 ReLU 的改善量、相对标准差的倍数和困惑度比值。

第 3 节是示意，不是论文实验，只用来说明门控能表示乘法交互。

## 7. 常见误解与局限

### 7.1 五个常见误解

**误解 1：“这篇论文发明了 GLU / Swish。”** 都不是。GLU 来自 Dauphin et al.（2016），Swish 来自 Ramachandran et al.（2017）。这篇论文的贡献是把 GLU 族放进 Transformer FFN，并做了等参数对比。

**误解 2：“SwiGLU 比 ReLU 多 50% 参数，所以更强是理所当然的。”** 不对。论文把 $d_{ff}$ 缩到 2/3，参数和计算量严格相等。LLaMA 的 $\frac23\cdot4d$ 也是为了保持这个等量关系。

**误解 3：“SwiGLU 的优势来自 Swish 激活。”** 表 1 说明只换成 Swish 反而略差于 ReLU；不加任何激活的 Bilinear 也明显优于 ReLU。收益主要来自门控（两路相乘）这个结构。

**误解 4：“SwiGLU 是表现最好的变体。”** 在本文的困惑度上 GEGLU（1.633）略好于 SwiGLU（1.636），差距在噪声范围内。后来 SwiGLU 更流行，更多是因为 PaLM、LLaMA 的选择带来的惯性，而不是本文证明了它最好。

**误解 5：“门控 FFN 没有额外开销。”** 参数和 FLOPs 相同，但多了一次逐元素乘法和一个中间激活张量，训练时激活显存略多；矩阵从两个变成三个，kernel 融合方式也不同。论文说“没有明显的计算缺点”，指的是 FLOPs。

### 7.2 主要局限

- **只有一个规模。** 所有实验都在 T5-base（约 2.2 亿参数）上，没有验证更大的模型。后来 PaLM、LLaMA 在百亿、千亿规模上采用 SwiGLU，算是间接验证。
- **下游只微调一次。** 表 2–4 是单次微调的结果，没有报告本文自己的方差，只借用了 T5 原文的标准差。
- **没有解释。** 作者明说不解释为什么有效。
- **只比了 FFN。** 门控和其他改动（如归一化位置、注意力变体）的交互没有讨论。
- **只看质量，不看速度。** 没有报告实际训练和推理的墙钟时间。

## 8. 历史地位与后续演化

| 时间 | 工作 | 与本文的关系 |
|---|---|---|
| 2016 | Dauphin et al. 门控卷积语言模型 | 提出 GLU 和 Bilinear |
| 2017 | Ramachandran et al. Swish | 提出 Swish 激活 |
| 2019 | T5 | 本文的实验平台 |
| 2020-02 | **本文** | GLU 族进入 Transformer FFN，等参数对比 |
| 2020 | T5.1.1 | FFN 改用 GEGLU |
| 2021 | Narang et al.《Do Transformer Modifications Transfer…》 | 在大规模复现中，GLU 族是少数稳定有效的改动之一 |
| 2022 | PaLM | 采用 SwiGLU，并指出它在大规模下明显提升质量 |
| 2023 | LLaMA | SwiGLU + $\frac23\cdot4d$，此后成为开源模型的默认配置 |
| 2023– | Mistral、Qwen、DeepSeek 等 | 沿用 SwiGLU；MoE 模型的每个专家也是 SwiGLU |
| 2024 | Gemma | 采用 GeGLU |

一个有意思的对照：同一个月（2020 年 2 月），[Pre-LN 分析](../98_Pre_LN_2020/98_Pre_LN_2020_原理.md) 解释了归一化该放在哪里；这篇论文改了 FFN 的形状。今天的 LLaMA 式块结构 = Pre-Norm（RMSNorm）+ RoPE + SwiGLU，其中两个零件都出自这个月。

## 9. 怎样阅读和验证这篇论文

1. 读 §2 的式 4–6，看清楚“门路”和“值路”，以及为什么是三个矩阵。
2. 读 §3.1 最后一句：$d_{ff}$ 从 3072 改成 2048，自己算一遍参数是否相等。
3. 读表 1，先比 ReLU / GELU / Swish 三行，再比五种门控，区分“换激活”和“加门控”两种改动。
4. 看表 2–4 时对照最后一行的标准差，判断哪些差距是真的。
5. 运行配套代码，复现参数换算和表 1 的相对改善。

### 前置知识

- [Transformer](../00_Transformer_2017/00_Transformer_2017_原理.md)：FFN 子层的原始定义。
- [T5](../04_T5_2020/04_T5_2020_原理.md)：实验平台、span corruption 目标、C4 数据。

### 读完接着看

- [Pre-LN 分析](../98_Pre_LN_2020/98_Pre_LN_2020_原理.md)：同月发表的另一个 Transformer 零件改动。
- [PaLM](../13_PaLM_2022_原理.md)：大规模采用 SwiGLU。
- [LLaMA](../15_LLaMA_2023_原理.md)：SwiGLU + $\frac23\cdot4d$ 成为开源默认配置。
- [DeepSeek-V2](../49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md)：MoE 里每个细粒度专家都是一个小 SwiGLU。

## 10. 参考资料

- Shazeer, N. (2020). *GLU Variants Improve Transformer*. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. (2016). *Language Modeling with Gated Convolutional Networks*. [arXiv:1612.08083](https://arxiv.org/abs/1612.08083)
- Ramachandran, P., Zoph, B., & Le, Q. V. (2017). *Searching for Activation Functions*. [arXiv:1710.05941](https://arxiv.org/abs/1710.05941)
- Hendrycks, D., & Gimpel, K. (2016). *Gaussian Error Linear Units (GELUs)*. [arXiv:1606.08415](https://arxiv.org/abs/1606.08415)
- Raffel, C. et al. (2019). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*. [arXiv:1910.10683](https://arxiv.org/abs/1910.10683)
- Narang, S. et al. (2021). *Do Transformer Modifications Transfer Across Implementations and Applications?* [arXiv:2102.11972](https://arxiv.org/abs/2102.11972)
- Chowdhery, A. et al. (2022). *PaLM: Scaling Language Modeling with Pathways*. [arXiv:2204.02311](https://arxiv.org/abs/2204.02311)
- Touvron, H. et al. (2023). *LLaMA: Open and Efficient Foundation Language Models*. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
