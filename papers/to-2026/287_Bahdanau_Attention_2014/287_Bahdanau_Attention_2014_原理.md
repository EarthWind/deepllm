# Bahdanau Attention 原理与实现：翻译每个词之前，先回头在原句里软搜索一遍

![Bahdanau Attention 封面：RNNsearch、BiRNN annotation、加性对齐与软对齐](../images/bahdanau-attention-hero.png)

> **论文**：Neural Machine Translation by Jointly Learning to Align and Translate<br>
> **作者**：Dzmitry Bahdanau（Jacobs University Bremen）、KyungHyun Cho、Yoshua Bengio（Université de Montréal）<br>
> **时间**：首次公开 2014-09-01（arXiv v1）/ ICLR 2015 会议论文；本文依据 arXiv v7（2016-05-19，[本地 PDF](./Neural_Machine_Translation_by_Jointly_Learning_to_Align_and_Translate_arXiv_v7.pdf)）<br>
> **关键词**：神经机器翻译、编码器–解码器、定长向量瓶颈、双向 RNN、annotation、对齐模型、软对齐、加性注意力、RNNsearch<br>
> **原文**：[arXiv abs](https://arxiv.org/abs/1409.0473) · [PDF](https://arxiv.org/pdf/1409.0473v7)<br>
> **官方实现**：[GroundHog](https://github.com/lisa-groundhog/GroundHog)（论文脚注 4，基于 Theano）<br>
> **本文代码**：[零依赖 RNNsearch 核心机制最小实现](../code/bahdanau_attention_minimal.py)<br>
> **配套**：[方法图解](./illustrated/bahdanau-attention-illustrated.md) · [故事版](./Bahdanau_Attention_2014_storytelling.html)

2014 年的神经机器翻译（NMT）有一个共同的骨架：编码器 RNN 把整句源语言读完，压成一个定长向量 $c$；解码器 RNN 再从 $c$ 出发，一个词一个词地生成译文。这篇论文的判断是：

> **把整句话压进一个定长向量，是这类模型在长句上变差的主要原因。与其让编码器什么都记住，不如让解码器每生成一个词，都回到源句里自己找。**

具体做法只有两处改动：

1. 编码器换成双向 RNN，每个源词位置留下一个 **annotation** $h_j$，整句得到一串向量而不是一个；
2. 解码器每一步用当前状态 $s_{i-1}$ 给所有 $h_j$ 打分，softmax 成权重 $\alpha_{ij}$，加权求和得到**这一步专用**的上下文向量 $c_i$。

打分网络（论文叫 **alignment model**，对齐模型）和翻译模型一起用反向传播训练，不需要任何对齐标注。论文在 §3.1 把这件事描述为“在解码器里实现了一种注意力机制”。今天说的 **Bahdanau attention / 加性注意力**，指的就是这套打分方式。

在 WMT'14 英→法上，用不超过 50 词的句子训练的 RNNsearch-50 在全部测试句上得到 26.75 BLEU，同设置的 RNNencdec-50 只有 17.82；训练更久的 RNNsearch-50* 在不含未登录词的句子上得到 36.15，略高于短语系统 Moses 的 35.63。

---

## 1. 先看结论：五个关键部件

![RNNsearch 方法总览](../images/bahdanau-attention-overview.svg)

| 部件 | 出处 | 解决的问题 | 关键表达 |
|---|---|---|---|
| 每步一个上下文向量 | §3.1 式 (4)(5) | 定长 $c$ 装不下长句 | $c_i=\sum_{j=1}^{T_x}\alpha_{ij}h_j$ |
| 对齐模型（加性打分） | §3.1 式 (6)，附录 A.1.2 | 决定这一步该看源句哪里 | $e_{ij}=v_a^\top\tanh(W_a s_{i-1}+U_a h_j)$ |
| 软对齐 | §3.1 | 对齐不当隐变量，梯度可以直接传过去 | $\alpha_{ij}=\operatorname{softmax}_j(e_{ij})$ |
| 双向 RNN annotation | §3.2，式 (7) | 让 $h_j$ 同时概括左右两边 | $h_j=[\overrightarrow{h}_j;\overleftarrow{h}_j]$ |
| 门控单元 + maxout 深输出 | 附录 A | 训练稳定、输出层更强 | $s_i=(1-z_i)\circ s_{i-1}+z_i\circ\tilde s_i$ |

有三点容易被忽略：

- **打分用的是 $s_{i-1}$，不是 $s_i$。** 原文：“The score is based on the RNN hidden state $s_{i-1}$ (just before emitting $y_i$)”。先决定看哪里，再更新状态、生成词。
- **注意力看的是 annotation，不是词向量。** $h_j$ 是双向 RNN 在位置 $j$ 的状态，已经带着上下文；论文说它“以第 $j$ 个词附近为重点”，但不只包含第 $j$ 个词。
- **RNNencdec 是它的特例。** 附录 A.2.2 原话：把 $c_i$ 固定为 $\overrightarrow{h}_{T_x}$，模型就变回 RNN Encoder–Decoder。两者的差别只在 $c$ 是一个还是每步一个。

---

## 2. 论文要解决什么问题

### 2.1 2014 年的 NMT：两个 RNN，中间一个向量

论文 §1 列出了当时刚出现的几篇 NMT 工作：Kalchbrenner & Blunsom（2013）、Sutskever 等（2014，即 [Seq2Seq](../288_Seq2Seq_2014/288_Seq2Seq_2014_原理.md)）和 Cho 等（2014b）。它们大多属于**编码器–解码器**家族：编码器把源句读成一个定长向量，解码器从这个向量生成译文，两部分一起训练，目标是最大化正确译文的条件概率。

和传统短语翻译系统相比，这条路线的吸引力在于“一个网络端到端训练”。短语系统（如 Moses）由很多单独调好的子模块拼成。

当时的成绩：Sutskever 等用 LSTM 的 NMT 在英→法上已经接近短语系统；把神经网络当作现有系统的一个部件（给短语表打分、给候选译文重排序）则已经超过了此前最好的结果（§2）。

### 2.2 瓶颈：定长向量

§1 的核心论证只有一段：

> 编码器–解码器要求神经网络把源句所有必要的信息压缩进一个定长向量。这可能让网络难以处理长句，尤其是比训练语料里的句子还长的句子。

证据来自同组的 Cho 等（2014b，[On the Properties of Neural Machine Translation](https://arxiv.org/abs/1409.1259)）：基本编码器–解码器的性能**随输入句子变长而迅速下降**。结论部分还提到了 Pouget-Abadie 等（2014）的工作，他们试图用自动切分句子来绕开这个问题。

![定长向量瓶颈](../images/bahdanau-attention-bottleneck.svg)

### 2.3 本文的思路

本文没有去造一个更大的定长向量，而是把“定长”这个前提去掉了：

- 编码器输出**一串**向量，长度随句子变化（脚注 2：变长表示“不仅不是问题，还可能有好处”）；
- 解码器每生成一个词，都在这串向量上做一次**软搜索**（(soft-)search），找出与当前目标词最相关的位置。

§1 的说法是：模型每生成一个词，就在源句里“(soft-)searches for a set of positions where the most relevant information is concentrated”，再根据这些位置对应的上下文向量和已生成的词预测下一个词。

---

## 3. 背景：RNN Encoder–Decoder（式 1–3）

§2.1 先写出基线。编码器读入 $\mathbf{x}=(x_1,\dots,x_{T_x})$：

$$
h_t=f(x_t,h_{t-1}),\qquad c=q(\{h_1,\dots,h_{T_x}\}) \tag{1}
$$

$f$、$q$ 是非线性函数。Sutskever 等用 LSTM 作 $f$，并取 $q(\{h_1,\dots,h_T\})=h_T$，也就是**最后一个隐状态**就是整句的表示。

解码器把译文的联合概率分解成按顺序的条件概率：

$$
p(\mathbf{y})=\prod_{t=1}^{T_y}p(y_t\mid\{y_1,\dots,y_{t-1}\},c) \tag{2}
$$

每个条件概率由 RNN 建模：

$$
p(y_t\mid\{y_1,\dots,y_{t-1}\},c)=g(y_{t-1},s_t,c) \tag{3}
$$

$s_t$ 是解码器隐状态，$g$ 是可能多层的非线性函数。注意式 (2)(3) 里的 $c$ **没有下标**：每一步都是同一个向量。

---

## 4. 新解码器：每个目标词一个上下文向量（式 4–6）

### 4.1 式 (4)：条件里换成 $c_i$

$$
p(y_i\mid y_1,\dots,y_{i-1},\mathbf{x})=g(y_{i-1},s_i,c_i) \tag{4}
$$

$$
s_i=f(s_{i-1},y_{i-1},c_i)
$$

和式 (3) 相比，唯一的形式变化是 $c\to c_i$。原文特意指出：“unlike the existing encoder–decoder approach, here the probability is conditioned on a distinct context vector $c_i$ for each target word $y_i$.”

### 4.2 式 (5)：$c_i$ 是 annotation 的加权和

$$
c_i=\sum_{j=1}^{T_x}\alpha_{ij}h_j \tag{5}
$$

$(h_1,\dots,h_{T_x})$ 是编码器给源句每个位置留下的 annotation（见 §5）。

### 4.3 式 (6)：权重来自对齐模型

$$
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k=1}^{T_x}\exp(e_{ik})},\qquad e_{ij}=a(s_{i-1},h_j) \tag{6}
$$

$a$ 就是**对齐模型**：给“输入位置 $j$ 附近”和“输出位置 $i$”的匹配程度打分。它是一个前馈网络，和系统其余部分**联合训练**。

### 4.4 软对齐：对齐不再是隐变量

传统统计机器翻译把词对齐当作**隐变量**，要用 EM 之类的方法单独估计。本文的对齐模型直接算出一个**软对齐**，于是翻译损失的梯度可以直接传回对齐模型，对齐和翻译一起学。标题里的 “Jointly Learning to Align and Translate” 指的就是这件事。

### 4.5 $c_i$ 是“期望 annotation”

§3.1 给了一个概率解释：把 $\alpha_{ij}$ 看成“目标词 $y_i$ 与源词 $x_j$ 对齐（或由它翻译而来）”的概率，那么

$$
c_i=\mathbb{E}_{j\sim\alpha_{i\cdot}}[h_j],
$$

即在所有可能对齐上的**期望 annotation**。两个极端情况（代码第 1 节验证了这两点）：

- $\alpha_{i\cdot}$ 是 one-hot：$c_i=h_j$，退化成硬对齐；
- 所有 $e_{ij}$ 相等：$c_i$ 是所有 annotation 的平均。

### 4.6 “attention”这个词出现在哪里

§3.1 紧接着写道：

> Intuitively, this implements a mechanism of attention in the decoder. The decoder decides parts of the source sentence to pay attention to.

并说明这样做的好处：编码器**不再需要把所有信息塞进一个定长向量**，信息可以分散在整串 annotation 里，由解码器按需取回。

---

## 5. 编码器：双向 RNN 生成 annotation（§3.2）

普通 RNN 按 $x_1\to x_{T_x}$ 的顺序读，位置 $j$ 的状态只概括了**前面**的词。作者希望每个词的 annotation 同时概括前后文，所以用了**双向 RNN**（BiRNN，Schuster & Paliwal 1997；论文提到它此前已在语音识别里用得很成功，如 Graves 等 2013）：

- 前向 RNN $\overrightarrow{f}$ 从 $x_1$ 读到 $x_{T_x}$，得到 $(\overrightarrow{h}_1,\dots,\overrightarrow{h}_{T_x})$；
- 后向 RNN $\overleftarrow{f}$ 从 $x_{T_x}$ 读到 $x_1$，得到 $(\overleftarrow{h}_1,\dots,\overleftarrow{h}_{T_x})$；
- 拼接得到 annotation：

$$
h_j=\left[\overrightarrow{h}_j^\top;\overleftarrow{h}_j^\top\right]^\top \tag{7}
$$

论文的解释是：RNN 倾向于更好地表示**最近**的输入，所以 $h_j$ 会以 $x_j$ 附近的词为重点。这句话很重要：注意力取的是“$x_j$ 及其上下文的摘要”，而不是孤立的 $x_j$。

细节（附录 A.2.1）：

- 前向、后向 RNN **共享**词向量矩阵 $E$，但其余权重矩阵各自独立；
- 每个方向 1000 个隐藏单元，所以 annotation 是 2000 维（自己算：$2n=2000$）。

---

## 6. 对齐模型的具体形式（附录 A.1.2）

![加性对齐模型](../images/bahdanau-attention-additive.svg)

### 6.1 一个单隐层 MLP

论文在附录 A.1.2 明确说了选择这个形式的理由：对齐模型对每个长度为 $T_x$、$T_y$ 的句对要算 $T_x\times T_y$ 次，**为了减少计算**，用一个单层多层感知机：

$$
a(s_{i-1},h_j)=v_a^\top\tanh(W_a s_{i-1}+U_a h_j)
$$

其中 $W_a\in\mathbb{R}^{n\times n}$、$U_a\in\mathbb{R}^{n\times 2n}$、$v_a\in\mathbb{R}^{n}$。附录 A.2.2 把隐层维度写成 $n'$：$W_a\in\mathbb{R}^{n'\times n}$、$U_a\in\mathbb{R}^{n'\times 2n}$、$v_a\in\mathbb{R}^{n'}$；实验里 $n'=1000$（附录 A.2.3）。

“加性”这个叫法来自括号里那个 **加号**：查询侧 $W_a s_{i-1}$ 和键侧 $U_a h_j$ 先各自投影，再相加过 tanh。

### 6.2 $U_a h_j$ 可以预计算

原文：“Since $U_a h_j$ does not depend on $i$, we can pre-compute it in advance to minimize the computational cost.” 于是一句话的计算拆成三部分：

| 项 | 次数 | 每次乘加 |
|---|---|---|
| $U_a h_j$ | 每个源词 1 次，共 $T_x$ 次 | $n'\times 2n$ |
| $W_a s_{i-1}$ | 每个目标位置 1 次，共 $T_y$ 次 | $n'\times n$ |
| $v_a^\top\tanh(\cdot)$ | 每个 $(i,j)$ 1 次，共 $T_x T_y$ 次 | 约 $n'$ |

代码第 5 节按 $n=n'=1000$ 算了一下（自己算）：

| 句长 | 打分次数 $T_xT_y$ | 预计算后乘加 | 不预计算 |
|---|---|---|---|
| 30 × 30 | 900 | 约 0.09 G | 约 2.7 G |
| 50 × 50 | 2,500 | 约 0.15 G | 约 7.5 G |

预计算之后，二次项只剩每对 $(i,j)$ 的 $n'$ 维 tanh 和点积。

### 6.3 初始化带来的一个推论

附录 B.1：$W_a$、$U_a$ 的元素从均值 0、方差 $0.001^2$ 的高斯分布采样，**$v_a$ 全部初始化为 0**（偏置也为 0）。所以训练刚开始时 $e_{ij}\equiv 0$，$\alpha$ 是均匀分布，$c_i$ 就是所有 annotation 的平均（自己推的）。模型从“平均看整句”出发，慢慢学会聚焦。

参数量（自己算）：$W_a$ 1000×1000 + $U_a$ 1000×2000 + $v_a$ 1000，约 300 万。

---

## 7. 附录 A 的完整模型

### 7.1 门控隐藏单元（附录 A.1.1）

本文所有 RNN 都用 Cho 等（2014a，[RNN Encoder–Decoder](https://arxiv.org/abs/1406.1078)）提出的**门控隐藏单元**，就是后来通称的 GRU。脚注 7 说明：文中说的“hidden unit”一律指这种门控单元。

解码器版本：

$$
s_i=(1-z_i)\circ s_{i-1}+z_i\circ\tilde s_i
$$

$$
\tilde s_i=\tanh\big(W e(y_{i-1})+U[r_i\circ s_{i-1}]+Cc_i\big)
$$

$$
z_i=\sigma\big(W_z e(y_{i-1})+U_z s_{i-1}+C_z c_i\big),\qquad
r_i=\sigma\big(W_r e(y_{i-1})+U_r s_{i-1}+C_r c_i\big)
$$

- $z_i$ 是**更新门**：让单元保留之前的激活；
- $r_i$ 是**重置门**：控制前一状态里有多少、哪些信息要被重置；
- $e(y_{i-1})\in\mathbb{R}^m$ 是上一个目标词的词向量。

论文说它和 LSTM 一样能更好地学长程依赖，原因是展开后的网络里存在“导数连乘接近 1”的路径，梯度不容易消失；也可以直接换成 LSTM。编码器用同一套公式，只是去掉 $c_i$ 相关项（脚注 8）。

### 7.2 解码器初始状态

$$
s_0=\tanh\left(W_s\overleftarrow{h}_1\right),\qquad W_s\in\mathbb{R}^{n\times n}
$$

用的是**后向** RNN 在第一个位置的状态。它从句尾读到句首，所以 $\overleftarrow{h}_1$ 已经读过整句。

### 7.3 退化成 RNNencdec

附录 A.2.2 原话：“Note that the model becomes RNN Encoder–Decoder (Cho et al., 2014a), if we fix $c_i$ to $\overrightarrow{h}_{T_x}$.” 代码第 4 节验证了这一点：一个只有一个 annotation（就是 $\overrightarrow{h}_{T_x}$）的 RNNsearch，softmax 只有一项，权重恒为 1，逐步输出和“固定 $c=\overrightarrow{h}_{T_x}$ 的解码器”完全一样。

### 7.4 深输出 + maxout

输出概率：

$$
p(y_i\mid s_i,y_{i-1},c_i)\propto\exp\left(y_i^\top W_o t_i\right)
$$

$$
\tilde t_i=U_o s_{i-1}+V_o E y_{i-1}+C_o c_i,\qquad
t_i=\left[\max\{\tilde t_{i,2j-1},\tilde t_{i,2j}\}\right]_{j=1,\dots,l}^\top
$$

$W_o\in\mathbb{R}^{K_y\times l}$、$U_o\in\mathbb{R}^{2l\times n}$、$V_o\in\mathbb{R}^{2l\times m}$、$C_o\in\mathbb{R}^{2l\times 2n}$。这是 Pascanu 等（2014）的 **deep output**，加一个 Goodfellow 等（2013）的 **maxout** 隐层：$2l$ 维的 $\tilde t_i$ 两两取最大，压成 $l$ 维。

一个原文里的小出入：式 (4) 写的是 $g(y_{i-1},s_i,c_i)$，附录这里的条件也写 $s_i$，但 $\tilde t_i$ 的公式里用的是 $s_{i-1}$，附录这一段开头也说“With the decoder state $s_{i-1}$…”。论文没有说明以哪个为准。本文代码第 3 节的 `decoder_step` 照附录公式写（用 $s_{i-1}$），第 6 节的玩具模型照式 (4) 写（用 $s_i$）。

### 7.5 模型尺寸（附录 A.2.3）

| 符号 | 含义 | 值 |
|---|---|---|
| $n$ | 隐藏层大小（编码器每个方向、解码器） | 1000 |
| $m$ | 词向量维度 | 620 |
| $l$ | maxout 层大小 | 500 |
| $n'$ | 对齐模型隐层大小 | 1000 |

RNNencdec 的编码器、解码器各 1000 个隐藏单元（§4.2）。两种模型都用单个 maxout 隐层的多层网络计算输出概率。

---

## 8. 训练

### 8.1 数据（§4.1）

WMT'14 英–法平行语料：Europarl 6100 万词、news commentary 550 万、UN 4.21 亿，两个爬取语料分别 9000 万和 2.725 亿，共 **8.5 亿词**。按 Cho 等（2014a）的流程，用 Axelrod 等（2011）的数据选择方法缩减到 **3.48 亿词**。

- **不用任何单语数据**（论文说可以用大规模单语语料预训练编码器，但没有做）；
- 开发集：news-test-2012 与 news-test-2013 拼接；
- 测试集：news-test-2014，**3003 句**，不在训练数据里；
- 用 Moses 的分词脚本分词，两种语言各取最常见的 **30,000** 词作 shortlist，其余映射为 `[UNK]`；不做小写化、词干化等预处理。

### 8.2 模型（§4.2）

每种模型训两次：只用长度不超过 30 词的句子（RNNencdec-30、RNNsearch-30），以及不超过 50 词的句子（RNNencdec-50、RNNsearch-50）。另有一个训练更久的 RNNsearch-50*，一直训到开发集性能不再提升。

### 8.3 优化（§4.2、附录 B）

- 小批量 SGD + **Adadelta**（Zeiler 2012），$\epsilon=10^{-6}$、$\rho=0.95$；
- 每次更新用 **80 句**；
- 梯度 L2 范数超过 **1** 时缩放到 1（Pascanu 等 2013b）；
- 初始化：所有循环权重矩阵（$U,U_z,U_r$ 及编码器两个方向的对应矩阵）为**随机正交矩阵**；$W_a$、$U_a$ ~ $\mathcal{N}(0,0.001^2)$；$v_a$ 和所有偏置为 0；其余权重 ~ $\mathcal{N}(0,0.01^2)$；
- 每个模型大约训练 **5 天**；
- 解码用**束搜索**（beam search）近似求最大条件概率的译文。

### 8.4 按长度分桶

附录 B.2：每次更新的耗时与 minibatch 里最长的句子成正比。为了少浪费计算，**每 20 次更新之前**，取出 1600 个句对，按长度排序，切成 20 个 minibatch。训练数据只在开始前打乱一次，之后按顺序遍历。

### 8.5 训练统计（表 2）

| 模型 | 更新次数（×10⁵） | 轮数 | 小时 | GPU | 训练 NLL | 开发 NLL |
|---|---|---|---|---|---|---|
| RNNenc-30 | 8.46 | 6.4 | 109 | TITAN BLACK | 28.1 | 53.0 |
| RNNenc-50 | 6.00 | 4.5 | 108 | Quadro K-6000 | 44.0 | 43.6 |
| RNNsearch-30 | 4.71 | 3.6 | 113 | TITAN BLACK | 26.7 | 47.2 |
| RNNsearch-50 | 2.88 | 2.2 | 111 | Quadro K-6000 | 40.7 | 38.1 |
| RNNsearch-50* | 6.67 | 5.0 | 252 | Quadro K-6000 | 36.7 | 35.2 |

读表时注意两点：

- 训练时间大致相同（108–113 小时）时，RNNsearch 的更新次数更少：同样 111 小时左右，RNNsearch-50 做了 2.88×10⁵ 次更新，RNNenc-50 做了 6.00×10⁵ 次。注意力每步要多算 $T_x$ 个分数，每次更新更贵。
- 表注说明 NLL 是句子级的平均对数概率，而 -30 和 -50 的句子长度不同，所以不同长度设置之间的 NLL 不能直接比。

RNNsearch-50* 用了 252 小时，约 10.5 天（自己算），更新次数是 RNNsearch-50 的约 2.3 倍（自己算：6.67 / 2.88）。

---

## 9. 结果

![实验结果](../images/bahdanau-attention-results.svg)

### 9.1 表 1：BLEU

| 模型 | All | No UNK |
|---|---|---|
| RNNencdec-30 | 13.93 | 24.19 |
| RNNsearch-30 | 21.50 | 31.44 |
| RNNencdec-50 | 17.82 | 26.71 |
| RNNsearch-50 | 26.75 | 34.16 |
| RNNsearch-50* | 28.45 | 36.15 |
| Moses | 33.30 | 35.63 |

两列的含义：

- **All**：全部 3003 个测试句；
- **No UNK**：只看源句**和**参考译文里都不含未登录词的句子；评这一列时**不允许模型生成 `[UNK]`**（表注 ◦）。

可以读出的结论：

1. **每个设置下 RNNsearch 都比 RNNencdec 好**：-30 高 7.57，-50 高 8.93（All 列，自己算）。
2. **RNNsearch-30 好过 RNNencdec-50**（21.50 对 17.82）：只用 30 词以内的句子训练的注意力模型，胜过用 50 词以内句子训练的定长向量模型。论文用这一点进一步说明注意力的作用。
3. **和 Moses 比**：在 All 列上，最好的 RNNsearch-50* 仍比 Moses 低 4.85 BLEU（自己算）；只有在 No UNK 列上，RNNsearch-50* 的 36.15 才略高于 Moses 的 35.63。论文 §5.1 的原话是 RNNsearch “as high as that of the conventional phrase-based translation system (Moses), when only the sentences consisting of known words are considered”。
4. **公平性**：Moses 另外用了一个 **4.18 亿词**的单语语料，RNNsearch 和 RNNencdec 只用了平行语料。论文认为在这个前提下“相当”是一个重要结果。

### 9.2 图 2：BLEU 随句长变化

图 2 画了四个模型在测试集上 BLEU 随句子长度的变化（全测试集，含未登录词的句子）。以下数值是**图中读数**，只是近似：

| 模型 | 峰值附近 | 60 词附近 |
|---|---|---|
| RNNsearch-50 | 约 26–27，20 词以后基本持平 | 约 26–27 |
| RNNsearch-30 | 约 26–27（20–25 词） | 约 8 |
| RNNencdec-50 | 约 22（15–20 词） | 约 7 |
| RNNencdec-30 | 约 21–22（约 15 词） | 约 2 |

论文的文字结论：RNNencdec 的性能随句长增加**急剧下降**；RNNsearch-30、RNNsearch-50 对句长更稳健，**RNNsearch-50 在 50 词及以上也没有性能下降**。

还有一个值得注意的现象：RNNsearch-30 在 30 词以后也明显下滑。它的训练句子不超过 30 词，超出训练长度后同样会变差，只是比 RNNencdec 晚、比 RNNencdec 轻。注意力缓解了定长向量的问题，但没有解决“没见过这么长的句子”的问题。另外在 10 词以内的短句上，四条曲线相差不大（图中读数）；论文 §1 说提升在长句上更明显，但在各种长度上都能观察到。

---

## 10. 定性分析

![软对齐示意](../images/bahdanau-attention-alignment.svg)

### 10.1 可视化对齐（图 3）

图 3 画了 RNNsearch-50 的四个对齐矩阵：横轴是英文源句，纵轴是生成的法文译文，每个像素是 $\alpha_{ij}$，灰度 0 黑 1 白。(a) 是一个任意挑的句子，(b)–(d) 是从测试集里不含未登录词、长度 10–20 词的句子中随机抽的三个。

观察：

- 英法之间的对齐**大体是单调的**，对角线上权重很强；
- 也有**非平凡、非单调**的对齐。法语形容词通常放在名词后面。图 3(a) 里，模型把 [European Economic Area] 正确译成 [zone économique européenne]：先把 [zone] 对到 [Area]，跳过 [European] 和 [Economic]，再一次往回看一个词，补完整个短语。上面的示意图里黄框就是这个反对角块。

### 10.2 软对齐比硬对齐好在哪里（图 3(d)）

源短语 [the man] 被译成 [l' homme]。硬对齐只能把 [the] 对到 [l']、[man] 对到 [homme]。但翻译 [the] 时，要看后面的词才能决定用 [le]、[la]、[les] 还是 [l']。软对齐让模型同时看 [the] 和 [man]，所以能把 [the] 正确译成 [l']。

软对齐的另一个好处：源短语和目标短语长度不同时，不需要用“把某些词对齐到空（[NULL]）”这种别扭的办法（论文引 Koehn 2010 第 4、5 章）。

### 10.3 长句例子（§5.2.2、附录 C）

论文用测试集里的两个长句做了对比。

第一句：“An admitting privilege is the right of a doctor to admit a patient to a hospital or a medical centre to carry out a diagnosis or a procedure, based on his status as a health care worker at a hospital.”

- RNNencdec-50 译到 [a medical center] 之前都正确，之后偏离原意，比如把 [based on his status as a health care worker at a hospital] 译成 [en fonction de son état de santé]（“根据他的健康状况”）；
- RNNsearch-50 的译文保留了全部意思，没有遗漏细节。

第二句（Disney 那句）：RNNencdec-50 在生成大约 30 个词之后开始偏离原意，之后质量下降，还出现了**漏掉后引号**这样的基础错误；RNNsearch-50 译对了。

附录 C 的表 3 给了三个 30 词以上的长句，同时列出参考译文、RNNenc-50、RNNsearch-50 和 Google Translate 的结果；Google Translate 的译文是 2014 年 8 月 27 日生成的。

论文对长句优势的解释（§5.2.2）：RNNsearch 不需要把长句完美地编码进一个定长向量，只需要把**某个词周围的部分**编码准确。

---

## 11. 与 Graves（2013）的区别

论文 §6.1 主动提到了最相近的工作：Graves（2013，[Generating Sequences With Recurrent Neural Networks](https://arxiv.org/abs/1308.0850)）的**手写合成**。任务是给定一串字符，生成对应的手写笔迹，同样需要把输出与输入对齐。

| | Graves 2013 | 本文 |
|---|---|---|
| 权重怎么算 | 高斯核混合；对齐模型预测每个核的位置、宽度和混合系数 | 对每个源位置单独打分，再 softmax |
| 移动方向 | 位置被限制为**单调递增**，权重的峰只能往一个方向走 | 任意位置都可以，能往回看、能跳 |
| 代价 | 只看窗口附近 | 每个目标词都要给**所有**源词算权重 |

论文的评价：对机器翻译来说，单调是严重的限制，因为常常需要（长距离的）语序调整，英→德就是例子。反过来，本文的方法要为每个目标词算所有源词的权重。这在翻译里问题不大，因为大部分句子只有 15–40 个词，但可能限制它在其他任务上的应用。

本文代码第 6 节的玩具任务是“把输入排序”：第 $i$ 个输出该看的源位置完全由内容决定，跟位置顺序无关。这种对齐是单调窗口做不到的。

---

## 12. 从加性注意力到点积注意力

### 12.1 换成 Q/K/V 的说法

把本文的公式换成今天的术语：

| 本文 | 今天的叫法 |
|---|---|
| 解码器状态 $s_{i-1}$ | query |
| annotation $h_j$（参与打分） | key |
| annotation $h_j$（参与加权求和） | value |
| 对齐模型 $a(\cdot,\cdot)$ | 打分函数（compatibility function） |
| $\alpha_{ij}$ | 注意力权重 |
| $c_i$ | 注意力输出 |

在本文里 key 和 value 是同一个向量 $h_j$，只是 key 要先过 $U_a$ 投影。打分是**加性**的：

$$
\text{score}(q,k)=v_a^\top\tanh(W_a q+U_a k).
$$

这是一种**交叉注意力**（解码器看编码器），不是自注意力。

### 12.2 Luong 等（2015）：三种打分函数

Luong、Pham、Manning（2015，[Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025)）系统比较了几种打分函数：

$$
\text{score}(h_t,\bar h_s)=
\begin{cases}
h_t^\top\bar h_s & \text{dot}\\
h_t^\top W_a\bar h_s & \text{general}\\
v_a^\top\tanh(W_a[h_t;\bar h_s]) & \text{concat}
\end{cases}
$$

concat 就是本文的加性形式（$W_a[h_t;\bar h_s]$ 拆开就是两个矩阵分别乘再相加）。Luong 论文还指出了两点区别：

- **计算路径**：Bahdanau 等从上一步状态出发，$h_{t-1}\to a_t\to c_t\to h_t$，之后再经过 deep output 和 maxout；Luong 用当前状态，$h_t\to a_t\to c_t\to\tilde h_t$，路径更简单；
- **打分函数**：Bahdanau 等只试了 concat 一种；Luong 等的实验里，他们自己实现的 concat 效果不好，dot 在全局注意力上表现好，general 在局部注意力上更好。

### 12.3 Transformer：缩放点积

[Transformer](../00_Transformer_2017/00_Transformer_2017_原理.md)（Vaswani 等 2017）§3.2.1 直接拿本文做对照（参考文献 [2] 就是本文）：

- 最常用的两种注意力函数是**加性注意力**和**点积（乘性）注意力**；加性注意力用一个单隐层前馈网络计算兼容度；
- 两者理论复杂度相近，但点积注意力在实践中**快得多、省内存**，因为可以用高度优化的矩阵乘法实现；
- $d_k$ 小时两者表现相近；$d_k$ 大时，**不缩放**的点积不如加性注意力（这一点 Transformer 引的是 Britz 等 2017 的实验）。作者猜测是点积数值变大，把 softmax 推到梯度极小的区域，所以除以 $\sqrt{d_k}$。

所以从本文到 Transformer，变化的主要是打分函数和“谁当 query”：

| | Bahdanau 2014 | Luong 2015 | Transformer 2017 |
|---|---|---|---|
| 打分 | $v^\top\tanh(Wq+Uk)$ | dot / general / concat | $q^\top k/\sqrt{d_k}$ |
| query | $s_{i-1}$（上一步） | $h_t$（当前步） | 每个位置的线性投影 |
| key / value | 同一个 annotation | 同一个源状态 | 分别线性投影 |
| 主干 | 双向 GRU + GRU | 多层 LSTM | 只有注意力和 FFN |
| 位置 | 交叉注意力 | 交叉注意力 | 自注意力 + 交叉注意力，多头 |

---

## 13. 代码：把关键公式变成可运行检查

### 13.1 零依赖最小实现

```bash
python3 papers/to-2026/code/bahdanau_attention_minimal.py
```

纯 Python 标准库，本机约 8 秒跑完。脚本分 6 节：

| 节 | 内容 | 代码位置 |
|---|---|---|
| 1 | 加性打分、softmax、$c_i$；预计算 $U_a h_j$ 前后结果逐位相同；one-hot / 均匀两个极端 | `additive_score` 第 81 行，`attention_naive` 第 86 行，`attention_precomputed` 第 95 行，检查在第 413 行起 |
| 2 | 附录 A.1.1 的门控单元；BiRNN 拼接 annotation | `GatedUnit` 第 109 行，`birnn_annotations` 第 147 行，检查在第 442 行起 |
| 3 | 附录 A.2.2 的一步解码：$s_0=\tanh(W_s\overleftarrow{h}_1)$、门控更新、deep output + maxout | `maxout` 第 158 行，`decoder_step` 第 163 行，检查在第 467 行起 |
| 4 | 把 $c_i$ 固定成 $\overrightarrow{h}_{T_x}$ 就退化成 RNNencdec | 第 490 行起 |
| 5 | $T_x\times T_y$ 打分次数和乘加数 | 第 514 行起 |
| 6 | 可训练的小 RNNsearch 对比定长向量的 RNNencdec | `n_attend` 第 261 行，`forward` 第 313 行，`train` 第 373 行，检查在第 527 行起 |

第 6 节的设定：

- 任务：输入 2–6 个互不相同的 token（词表 12 个），输出把它们**排好序**；
- 两个模型的编码器、解码器、输出层完全相同，唯一区别是 $c_i$ 来自注意力还是固定为 $\overrightarrow{h}_{T_x}$（零填充到 $2n$ 维）；
- 手写反向传播（第 200–295 行的几个带反向函数的算子），先和有限差分对一遍梯度，再用 Adam 各训练 5000 句，梯度 L2 范数裁剪到 1（与附录 B.2 一样）；
- 评测用 teacher forcing 的逐词准确率，另外统计 $\arg\max_j\alpha_{ij}$ 是否落在正确的源词上。

输出的最后一段：

```text
6. Toy task: sort the input tokens (train len 2-6, test up to 9)
----------------------------------------------------------------
  gradient check (9 weights incl. W_a, U_a, v_a): max |analytic - numeric| = 6.6e-11
  trained RNNsearch in 4.4s and RNNencdec in 3.5s (5000 sentences each, Adam, gradient norm clipped to 1)
  length | RNNencdec acc | RNNsearch acc | argmax_j alpha_ij on the right source word | chance
       3 |          0.79 |          0.98 |                                      0.93 | 0.33
       6 |          0.69 |          0.98 |                                      0.79 | 0.17
       9 |          0.60 |          0.80 |                                      0.53 | 0.11  <- longer than any training sentence
  ...
  reordering the columns by value turns the permutation into a diagonal:
         0  4  5  6  8  9
     0  %
     4     -  =
     5     .  +  .
     6           +  :  .
     8              =  -
     9           .  =  =

Total time 8.0s
全部自检通过 (all self-checks passed).
```

这张小表和论文的趋势一致：

- 定长向量版本从长度 3 到 6 已经掉了 10 个点，注意力版本几乎不变；
- 到训练中没见过的长度 9，两者都下降，但注意力版本仍然高出 20 个点（对应 §9.2 里 RNNsearch-30 过了 30 词也会下滑）；
- 没有任何对齐监督，$\arg\max_j\alpha_{ij}$ 落在正确源词上的比例远高于随机（0.79 对 0.17）。按数值重排列之后，注意力矩阵变成对角线。权重并不总是集中在一个位置上，常常分给相邻的两个词。原因与论文 §3.2 说的一样：annotation 本来就带着邻居的信息。

自检覆盖的不变量：$\sum_j\alpha_{ij}=1$ 且 $\alpha_{ij}>0$；softmax 对平移不变；预计算 $U_a h_j$ 不改变任何结果；更新门 $z\to 0$ 时状态原样保留；改动最后一个源词不影响 $\overrightarrow{h}_1$ 但会改变 $\overleftarrow{h}_1$；maxout 把 $2l$ 维压成 $l$ 维；$\alpha$ 随 $s_{i-1}$ 变化；退化情形与 RNNencdec 逐步一致；手写梯度与数值梯度一致；排序任务上的三条断言。

简化之处（为了在几秒内训完）：可训练模型用 tanh RNN 代替门控单元，输出层用线性层代替 maxout；门控单元和 maxout 在第 2、3 节单独检查。选“排序”而不是“反转”作玩具任务，是因为反转要求两个 RNN 都学会数数，纯 Python 几秒钟训不出来；排序的对齐由内容决定，更能体现“软搜索”。

### 13.2 一个 PyTorch 版本的加性注意力

下面是常见的写法，供对照（没有在本仓库运行）：

```python
import torch
from torch import nn


class AdditiveAttention(nn.Module):
    """e_ij = v_a^T tanh(W_a s_{i-1} + U_a h_j)"""

    def __init__(self, dec_dim: int, ann_dim: int, attn_dim: int):
        super().__init__()
        self.W_a = nn.Linear(dec_dim, attn_dim, bias=False)
        self.U_a = nn.Linear(ann_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)
        nn.init.zeros_(self.v_a.weight)          # 附录 B.1：v_a 初始化为 0

    def precompute(self, H):                     # H: (B, T_x, 2n)，每句只算一次
        return self.U_a(H)                       # (B, T_x, n')

    def forward(self, s_prev, keys, H, mask=None):   # s_prev: (B, n)
        e = self.v_a(torch.tanh(self.W_a(s_prev).unsqueeze(1) + keys)).squeeze(-1)  # (B, T_x)
        if mask is not None:                     # 批内句长不同，padding 位置不能分到权重
            e = e.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(e, dim=-1)
        c = torch.bmm(alpha.unsqueeze(1), H).squeeze(1)  # (B, 2n)
        return c, alpha
```

论文没有讨论 padding mask，但用 minibatch 训练时必须有：否则 softmax 会把权重分给填充位置。

---

## 14. 常见误解

### 14.1 “这篇论文第一次提出了 attention”

需要谨慎。论文自己在 §6.1 就说 Graves（2013）的手写合成里已经有“把输出符号和输入符号对齐”的类似方法，区别在于那里的对齐只能单调移动。更稳妥的说法是：这篇论文提出了用一个可学习的打分网络对**整个源序列**做软加权、与翻译联合训练的做法，在神经机器翻译里用它解决了定长向量的瓶颈，并在 §3.1 把它称为解码器里的“注意力机制”。

关于名字：Andrej Karpathy 在 2024 年 12 月公开了他和 Bahdanau 的邮件（经本人同意）。Bahdanau 在邮件里说，他当时把架构叫做 RNNSearch，后来看这个名字并不好；更好的名字 attention 是 Bengio 在最后几轮修改中加到结论部分的（[Karpathy 的帖子](https://x.com/karpathy/status/1864023344435380613)，[Thread Reader 存档](https://threadreaderapp.com/thread/1864023344435380613.html)）。论文正文和表格里一直用的模型名也确实是 RNNsearch。在本文依据的 v7 里，attention 一词出现在 §3.1，结论部分反而没有这个词；早期版本的措辞我们没有逐版核对。

### 14.2 “打分用的是当前状态 $s_i$”

不是。$e_{ij}=a(s_{i-1},h_j)$，用的是生成 $y_i$ **之前**的状态。$s_i$ 要用 $c_i$ 才能算出来，所以只能先用 $s_{i-1}$ 决定看哪里。改用 $h_t$（当前状态）的是 Luong 等（2015）。

### 14.3 “双向 RNN 是本文发明的”

不是。论文明确引用 Schuster & Paliwal（1997），并提到它在语音识别里的成功应用。本文的贡献是用 BiRNN 状态作为可被注意力检索的 annotation。

### 14.4 “门控单元 / GRU 是本文提出的”

不是。附录 A.1.1 说门控隐藏单元是 Cho 等（2014a）提出的，还说可以换成 LSTM。

### 14.5 “RNNsearch 超过了 Moses”

只在一个条件下成立。All 列：RNNsearch-50* 28.45，Moses 33.30，差 4.85。No UNK 列：36.15 对 35.63，RNNsearch-50* 略高。而且 Moses 多用了 4.18 亿词单语语料，No UNK 子集上还禁止模型输出 `[UNK]`。论文自己的措辞是“comparable”（相当）。

### 14.6 “No UNK 是把 [UNK] 从输出里删掉再评分”

不是。No UNK 是测试集的一个**子集**：源句和参考译文里都没有 shortlist 外的词。评这一列时，模型被禁止生成 `[UNK]`。

### 14.7 “RNNsearch-50* 是更大的模型”

不是。模型一样，只是训练更久：一直训到开发集不再提升（表 1 注），表 2 里是 252 小时、6.67×10⁵ 次更新、5.0 轮。

### 14.8 “注意力让计算更便宜”

相反。RNNencdec 每步只用一个 $c$；RNNsearch 每生成一个词都要给全部源词打分，一句话 $T_x\times T_y$ 次。论文 §6.1 承认这是缺点。表 2 里，训练时间相近时 RNNsearch 的更新次数更少，也说明每次更新更贵。

### 14.9 “注意力看的是源词的词向量”

看的是 annotation $h_j$，也就是 BiRNN 在位置 $j$ 的状态，带着左右上下文。所以 $\alpha_{ij}$ 大，表示“以 $x_j$ 为中心的那段信息”对当前词重要，不等于“$y_i$ 就是 $x_j$ 的翻译”。

### 14.10 “注意力权重就是词对齐”

论文在图 3 上观察到对齐“与直觉吻合”，但它只是可视化了四个例子，没有拿人工标注的对齐做定量评测。软对齐本来就允许一个目标词同时看多个源词（如 the man → l'）。把 $\alpha$ 当成解释或硬对齐使用时要小心。

### 14.11 “RNNsearch 去掉了编码器的负担，所以编码器不重要了”

编码器还是一个双向门控 RNN，参数和 RNNencdec 的编码器同一量级。变化在于编码器不必把**一切**压进最后一个状态，信息可以“分散在整串 annotation 里”（§3.1）。

### 14.12 “本文用的是 LSTM”

本文用的是门控隐藏单元（GRU 式），不是 LSTM。用 LSTM 的是 Sutskever 等（2014）。

### 14.13 “加性注意力已经过时，比点积差”

Transformer 论文说两者在 $d_k$ 小时表现相近；$d_k$ 大时，不缩放的点积反而不如加性注意力。点积胜在实现快、省内存，所以加了 $1/\sqrt{d_k}$ 缩放后成了默认选择。

### 14.14 “这是自注意力”

不是。本文是解码器看编码器的**交叉注意力**。序列内部的信息传递仍然靠 RNN 的循环完成。

### 14.15 “图 2 说明 RNNsearch 不怕任何长度”

只有 RNNsearch-50 在 50 词以上没有下降。RNNsearch-30 过了训练长度（30 词）后也明显下滑（图中读数：60 词附近约 8）。

---

## 15. 局限

### 15.1 未登录词

词表各 30,000，其余都是 `[UNK]`。All 和 No UNK 两列的差距（RNNsearch-50* 是 28.45 对 36.15）主要就来自这里。论文结论把“更好地处理未知词和罕见词”列为留给未来的挑战。

### 15.2 $T_x\times T_y$ 的计算量

每个目标词都要扫一遍所有源词。翻译里的句子大多只有 15–40 词，问题不大，但论文自己说这可能限制方法在其他任务上的应用。

### 15.3 仍是串行的 RNN

编码器、解码器都是 RNN，时间步之间必须串行计算。注意力只是解码器每一步多做的一次检索，没有改变 RNN 的串行性。这也是后来 Transformer 想解决的问题之一。

### 15.4 只在一个语言对上实验

只做了英→法，只有一个测试集，没有 ensemble，也没有和 Sutskever 等（2014）的 LSTM 系统在同样设置下比较。英→德那样需要长距离调序的语言对只是在讨论 Graves 2013 时提到，没有实验。

### 15.5 训练成本

一个模型 5 天左右，RNNsearch-50* 用了 252 小时。相对于后来的大模型很小，但作为 2014 年单卡上的实验已经不便宜。

### 15.6 对齐只看了几个例子

图 3 只给了四个句子，没有对齐质量的定量指标。

---

## 16. 历史位置

### 16.1 前后脉络

```text
NPLM（Bengio 2003）─────────── 神经网络建模条件概率
        │
        ▼
RNN Encoder–Decoder（Cho 2014a）· Seq2Seq（Sutskever 2014）
        │   一个定长向量 c 连接编码器和解码器
        ▼
RNNsearch（本文，2014-09）──── BiRNN annotation + 加性对齐，每步一个 c_i
        │
        ├──► Luong 等（2015）：dot / general / concat，全局与局部注意力
        │
        ▼
Transformer（2017）─────────── 缩放点积、多头，自注意力取代循环
```

### 16.2 后来的认可

2025 年 4 月，ICLR 公布 ICLR 2015 论文的时间检验奖（Test of Time Award）：获奖论文是 Adam（Kingma & Ba），**本文获亚军（runner-up）**。ICLR 的评语是：“Introducing a form of attention, this paper fundamentally changed how sequence-to-sequence models process information.”（[ICLR 博客](https://blog.iclr.cc/2025/04/14/announcing-the-test-of-time-award-winners-from-iclr-2015/)）

### 16.3 在今天的模型里

今天大模型里的每一层注意力，仍然是本文 §3.1 那三步：**打分 → softmax 归一化 → 对 value 加权求和**。变化在于打分换成了缩放点积，query/key/value 各有投影，序列自己对自己做注意力，并且多头并行。“解码器每一步按需检索编码器的信息”这一思路，在编码器–解码器结构的交叉注意力里原样保留了下来。

---

## 17. 怎样阅读这篇论文

1. **先读 §1 和 §3.1**（约 2 页）：问题是什么，式 (4)–(6) 改了什么。图 1 是全文唯一的结构图。
2. **再读附录 A.1.2 和 A.2.2**：对齐模型的具体形式、预计算 $U_a h_j$、$s_0$ 的初始化、退化成 RNNencdec 的那一句。
3. **然后看表 1 和图 2**：分清 All / No UNK、-30 / -50 / -50*。
4. **最后看图 3 和 §5.2**：European Economic Area 和 the man 两个例子。
5. **想动手**：跑 `code/bahdanau_attention_minimal.py`，把第 6 节的 `max_len` 改大或改小，看两种模型的差距怎么变。

### 前置知识

- RNN、BPTT、softmax、交叉熵；
- 编码器–解码器（Seq2Seq）的基本结构；
- 机器翻译里“词对齐”和 BLEU 的概念。

### 读完接着看

- [Transformer](../00_Transformer_2017/00_Transformer_2017_原理.md)：把加性注意力换成缩放点积，并用自注意力取代循环；
- Luong 等（2015）：[Effective Approaches to Attention-based NMT](https://arxiv.org/abs/1508.04025)；
- [word2vec](../286_Word2Vec_2013/286_Word2Vec_2013_原理.md)：同一时期的另一条线，学的是本文 $E$ 那张词向量表。

---

## 18. 面试 / 自测

1. **定长向量瓶颈指什么？论文用什么证据支持？**
   编码器必须把整句压进一个定长 $c$，长句信息装不下。证据：Cho 等（2014b）发现性能随句长迅速下降；本文图 2 中 RNNencdec 随句长急剧下降。
2. **写出 $e_{ij}$、$\alpha_{ij}$、$c_i$ 的公式。** $e_{ij}=v_a^\top\tanh(W_a s_{i-1}+U_a h_j)$，$\alpha_{ij}=\exp(e_{ij})/\sum_k\exp(e_{ik})$，$c_i=\sum_j\alpha_{ij}h_j$。
3. **为什么打分用 $s_{i-1}$ 而不是 $s_i$？** $s_i=f(s_{i-1},y_{i-1},c_i)$ 依赖 $c_i$，而 $c_i$ 依赖打分，只能用之前的状态。
4. **$U_a h_j$ 为什么可以预计算？省了多少？** 它与 $i$ 无关，每句只需 $T_x$ 次；否则要 $T_xT_y$ 次 $n'\times 2n$ 的矩阵乘。按 $n=n'=1000$，30×30 词从约 2.7 G 乘加降到约 0.09 G（自己算）。
5. **annotation 是多少维？为什么用双向 RNN？** $2n=2000$。让 $h_j$ 同时概括前文和后文，且由于 RNN 偏重近处输入，$h_j$ 以 $x_j$ 附近为重点。
6. **$s_0$ 怎么初始化？为什么用 $\overleftarrow{h}_1$？** $s_0=\tanh(W_s\overleftarrow{h}_1)$；后向 RNN 在位置 1 已经读完整句。
7. **怎样把 RNNsearch 退化成 RNNencdec？** 把每步的 $c_i$ 固定为 $\overrightarrow{h}_{T_x}$（附录 A.2.2）。
8. **“软对齐”相比硬对齐有什么好处？举论文里的例子。** 可微分，能与翻译联合训练；一个目标词能同时看多个源词，如 the man → l' homme 中译 [the] 要看 [man]；源、目标短语长度不同时不需要 [NULL]。
9. **为什么说 $c_i$ 是期望 annotation？** 把 $\alpha_{ij}$ 看成 $y_i$ 与 $x_j$ 对齐的概率，$c_i=\sum_j\alpha_{ij}h_j$ 就是对齐分布下 $h_j$ 的期望。
10. **表 1 的 All 和 No UNK 有什么区别？RNNsearch 是否超过了 Moses？** No UNK 只看源句和参考都无未登录词的句子，且禁止生成 `[UNK]`。All 列上 28.45 < 33.30；No UNK 列上 36.15 > 35.63，并且 Moses 多用了 4.18 亿词单语语料。
11. **RNNsearch-30 和 RNNencdec-50 谁好？说明了什么？** RNNsearch-30 好（21.50 对 17.82）：用更短句子训练的注意力模型胜过用更长句子训练的定长向量模型。
12. **与 Graves（2013）的对齐有什么不同？** Graves 用高斯核混合，位置单调递增；本文对每个源位置打分，可以任意跳转和回看，代价是每个目标词都要看全部源词。
13. **加性注意力和缩放点积注意力有什么区别？Transformer 为什么选后者？** 前者用单隐层 MLP 打分，后者用 $q^\top k/\sqrt{d_k}$；复杂度相近，点积能用矩阵乘实现，更快更省内存；缩放是为了在 $d_k$ 大时不让 softmax 饱和。
14. **Luong 注意力和 Bahdanau 注意力的计算路径有什么不同？** Bahdanau：$h_{t-1}\to a_t\to c_t\to h_t$；Luong：$h_t\to a_t\to c_t\to\tilde h_t$。
15. **附录 B.1 里 $v_a$ 初始化为 0，训练刚开始注意力是什么样？** 所有 $e_{ij}=0$，$\alpha$ 均匀，$c_i$ 是 annotation 的平均。
16. **论文怎样减少不同长度句子造成的计算浪费？** 每 20 次更新前取 1600 个句对，按长度排序，切成 20 个 minibatch。
17. **这篇论文留下的主要问题是什么？** 未登录词（30,000 词 shortlist）、$T_x\times T_y$ 计算、RNN 串行、只在英→法上验证。

---

## 19. 参考资料

1. Bahdanau, D., Cho, K., Bengio, Y. *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR, 2015. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bougares, F., Schwenk, H., Bengio, Y. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP, 2014（Cho 2014a）. [arXiv:1406.1078](https://arxiv.org/abs/1406.1078)
3. Cho, K., van Merriënboer, B., Bahdanau, D., Bengio, Y. *On the Properties of Neural Machine Translation: Encoder–Decoder Approaches.* SSST-8, 2014（Cho 2014b）. [arXiv:1409.1259](https://arxiv.org/abs/1409.1259)
4. Sutskever, I., Vinyals, O., Le, Q. *Sequence to Sequence Learning with Neural Networks.* NIPS, 2014. [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)
5. Graves, A. *Generating Sequences With Recurrent Neural Networks.* 2013. [arXiv:1308.0850](https://arxiv.org/abs/1308.0850)
6. Schuster, M., Paliwal, K. K. *Bidirectional Recurrent Neural Networks.* IEEE Transactions on Signal Processing, 1997.
7. Goodfellow, I. 等. *Maxout Networks.* ICML, 2013.
8. Pascanu, R., Gulcehre, C., Cho, K., Bengio, Y. *How to Construct Deep Recurrent Neural Networks.* ICLR, 2014.
9. Zeiler, M. D. *ADADELTA: An Adaptive Learning Rate Method.* 2012. [arXiv:1212.5701](https://arxiv.org/abs/1212.5701)
10. Luong, M.-T., Pham, H., Manning, C. D. *Effective Approaches to Attention-based Neural Machine Translation.* EMNLP, 2015. [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)
11. Vaswani, A. 等. *Attention Is All You Need.* NIPS, 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
12. ICLR Blog. *Announcing the Test of Time Award Winners from ICLR 2015.* 2025-04-14. [blog.iclr.cc](https://blog.iclr.cc/2025/04/14/announcing-the-test-of-time-award-winners-from-iclr-2015/)
13. Karpathy, A. 公开的与 Bahdanau 的邮件往来（2024-12-03）. [x.com](https://x.com/karpathy/status/1864023344435380613) · [Thread Reader](https://threadreaderapp.com/thread/1864023344435380613.html)
14. 官方实现 GroundHog：[github.com/lisa-groundhog/GroundHog](https://github.com/lisa-groundhog/GroundHog)
