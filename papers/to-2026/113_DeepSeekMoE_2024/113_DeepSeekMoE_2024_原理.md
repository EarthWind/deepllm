# DeepSeekMoE 原理与实现：把专家切细，再留几个常开的

![DeepSeekMoE 封面：DeepSeekMoE 16B 的一层，2 个共享专家常开，64 个路由专家里选 6 个](../images/deepseekmoe-hero.png)

> **论文**：DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models<br>
> **作者**：Damai Dai、Chengqi Deng、Chenggang Zhao、R.X. Xu、Huazuo Gao、Deli Chen、Jiashi Li、Wangding Zeng、Xingkai Yu、Y. Wu、Zhenda Xie、Y.K. Li、Panpan Huang、Fuli Luo、Chong Ruan、Zhifang Sui、Wenfeng Liang（DeepSeek-AI；北京大学、清华大学、南京大学）<br>
> **时间**：首次公开 2024-01-11（arXiv v1，也是目前唯一版本，[本地 PDF](./DeepSeekMoE_Towards_Ultimate_Expert_Specialization_arXiv_v1.pdf)）<br>
> **关键词**：混合专家（MoE）、专家专精、细粒度专家切分、共享专家隔离、top-K 路由、负载均衡损失、稀疏激活<br>
> **原文**：[arXiv abs](https://arxiv.org/abs/2401.06066) · [PDF](https://arxiv.org/pdf/2401.06066v1)<br>
> **官方实现**：[deepseek-ai/DeepSeek-MoE](https://github.com/deepseek-ai/DeepSeek-MoE)（推理代码）；权重 [deepseek-moe-16b-base](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base) / chat<br>
> **本文代码**：[零依赖 DeepSeekMoE 机制最小实现](../code/deepseekmoe_minimal.py)<br>
> **配套**：[方法图解](./illustrated/deepseekmoe-illustrated.md) · [故事版](./DeepSeekMoE_2024_storytelling.html)

MoE（Mixture-of-Experts，混合专家）的卖点是“参数多、计算少”：把 Transformer 里的 FFN 换成一组专家 FFN，每个 token 只送进其中几个。GShard 让每个 token 选 2 个专家，Switch Transformer 只选 1 个。总参数可以涨到几十倍，每个 token 的计算量却只多一两个 FFN。

这篇论文的出发点是：在 8 或 16 个专家里选 1–2 个，专家太少、太大，每个专家被迫装下五花八门的知识（**知识混杂**）；不同专家又都要学一些人人用得到的公共知识（**知识冗余**）。两件事都妨碍“专家专精”，也就是每个专家只学一块不重叠的、集中的知识。

论文的回答是两条不加参数、不加计算的改法：

> **把每个专家沿 FFN 的中间维切成 $m$ 份，激活数也乘 $m$（细粒度专家切分）；再拿出 $K_s$ 个专家常开，不经路由，专门装公共知识（共享专家隔离）。**

在 2B 规模，这样的 DeepSeekMoE 和专家参数、计算都多 50% 的 GShard×1.5 打平，离 16 倍 FFN 的稠密模型只差 0.002 的 loss。放大到 16B（2.8B 激活），它用约 40% 的计算追平了同样数据训练的 DeepSeek 7B 稠密模型。之后的 DeepSeek-V2、V3、V4 都把这套结构当成默认 FFN。

---

## 1. 先看结论：五个关键点

![DeepSeekMoE 方法总览](../images/deepseekmoe-overview.svg)

| 关键点 | 出处 | 解决的问题 | 关键表达 |
|---|---|---|---|
| 细粒度专家切分 | §3.1，式 6–8 | 专家少而大，知识混杂 | 专家宽度 $\times\frac1m$，总数 $mN$，激活 $mK$ |
| 共享专家隔离 | §3.2，式 9–11 | 每个专家都要重复学公共知识 | $K_s$ 个专家常开，路由只选 $mK-K_s$ 个 |
| 专家级均衡损失 | §3.3，式 12–14 | 路由坍缩：总选那几个专家 | $\alpha_1\sum_i f_iP_i$，$\alpha_1$ 取小 |
| 设备级均衡损失 | §3.3，式 15–17 | 专家分在多卡上时算力不均 | $\alpha_2\sum_d f'_dP'_d$，$\alpha_2$ 取大 |
| 放大验证 | §4–7 | 结构好处能否随规模保留 | 2B → 16B（2T token）→ 145B（初步） |

有三点容易被忽略：

- **两条策略都不改变总专家参数和激活参数。** 图 2 的 (a)(b)(c) 三种结构，总专家参数都是 $N$ 个标准 FFN，激活都是 $K$ 个标准 FFN。比较时变的只是知识怎么分。
- **共享专家不是新发明。** 论文明说原型来自 DeepSpeed-MoE（Rajbhandari 等，2022）的 Residual-MoE；区别在于那边出于工程考虑，这里从“专家专精”的算法角度提出。
- **“上界”是有前提的。** 论文把 Dense×16（16 个 FFN 全部常开）当作同样总参数下 MoE 的上界。这是“容量”意义上的上界，而且只在 2B、100B token 的规模上验证过。

---

## 2. 论文要解决什么问题

### 2.1 MoE 的承诺与代价

大模型的经验是：数据够多时，参数和计算越多，模型越强。但稠密模型每多一个参数，每个 token 就多一份计算。MoE 把“参数量”和“每 token 计算量”拆开：

- **参数**：$N$ 个专家 FFN 全部存着；
- **计算**：每个 token 只经过被路由选中的 $K$ 个。

Shazeer 等（2017）把稀疏门控 MoE 用到 LSTM 语言模型上。GShard（2020）把它放进 Transformer，top-2 路由；Switch Transformer（2021）简化成 top-1。到 2023 年，这些都是“专家 = 一个完整 FFN、专家数 8–64、选 1–2 个”的格局（Mixtral 8×7B 也是 8 选 2）。

### 2.2 两个毛病：混杂与冗余

论文 §1 把问题归成两条：

1. **知识混杂（knowledge hybridity）**：专家只有 8 或 16 个时，分到某个专家的 token 覆盖的知识类型会很杂。这个专家要把差别很大的知识塞进同一组参数，它们又很难同时被用上。
2. **知识冗余（knowledge redundancy）**：被分到不同专家的 token 可能都需要一些公共知识（比如语法、常见搭配）。结果多个专家各自学了一份，参数被浪费。

两者合起来，论文称之为妨碍了“专家专精（expert specialization）”，使现有 MoE 达不到其理论上界。

### 2.3 前人的其他方向

| 方向 | 代表 | 做法 |
|---|---|---|
| 可学习 top-K 路由 | GShard、Switch Transformer | 门控网络打分，选最高的 1–2 个 |
| 固定路由 | Hash Layer、StableMoE | 用哈希或冻结的路由，换稳定性 |
| 专家选 token | Expert Choice（Zhou 等，2022） | 每个专家挑固定数量的 token |
| 训练稳定性 | ST-MoE | router z-loss 等 |
| 共享 + 路由 | DeepSpeed-MoE 的 Residual-MoE | 一个固定 MLP 加一个路由专家 |

DeepSeekMoE 的定位：不改路由算法本身（仍是 softmax + top-K），改的是**专家的粒度和角色**。

---

## 3. 预备：Transformer 里的 MoE 层（§2）

一个标准 Transformer 块（省略层归一化）：

$$
\mathbf u^l_{1:T}=\mathrm{SelfAtt}(\mathbf h^{l-1}_{1:T})+\mathbf h^{l-1}_{1:T},\qquad
\mathbf h^l_t=\mathrm{FFN}(\mathbf u^l_t)+\mathbf u^l_t \tag{1–2}
$$

把 FFN 换成 MoE 层（式 3–5）：

$$
\mathbf h^l_t=\sum_{i=1}^{N} g_{i,t}\,\mathrm{FFN}_i(\mathbf u^l_t)+\mathbf u^l_t,\qquad
g_{i,t}=\begin{cases}s_{i,t}, & s_{i,t}\in\mathrm{Topk}(\{s_{j,t}\},K)\\0,&\text{otherwise}\end{cases},\qquad
s_{i,t}=\mathrm{Softmax}_i\!\left({\mathbf u^l_t}^{\!\top}\mathbf e^l_i\right)
$$

- $\mathbf e^l_i$ 是第 $l$ 层第 $i$ 个专家的“质心”，$s_{i,t}$ 是 token 与专家的亲和度；
- $g_{i,t}$ 只有 $K$ 个非零，所以每个 token 只算 $K$ 个专家；
- 注意 softmax 是在**全部** $N$ 个专家上做的，选出 top-K 后**不再归一化**。公开的 DeepSeekMoE 16B `config.json` 里 `norm_topk_prob` 正是 `false`。

---

## 4. 细粒度专家切分（§3.1）

![图 2 重画：同样的参数，三种切法](../images/deepseekmoe-architecture.svg)

### 4.1 做法

在图 2(a) 的基础上，把每个专家 FFN 的中间隐藏维缩小到 $\frac1m$，于是一个专家变成 $m$ 个小专家；为保持计算量，激活数也乘 $m$（图 2(b)）：

$$
\mathbf h^l_t=\sum_{i=1}^{mN} g_{i,t}\,\mathrm{FFN}_i(\mathbf u^l_t)+\mathbf u^l_t,\qquad
g_{i,t}=s_{i,t}\ \text{若}\ s_{i,t}\in\mathrm{Topk}(\{s_{j,t}\mid 1\le j\le mN\},\,mK) \tag{6–8}
$$

总专家参数仍是 $N$ 个标准 FFN，非零门控从 $K$ 个变成 $mK$ 个。

### 4.2 为什么说这只是“换个记账方式”

FFN 的激活函数是逐个隐藏单元作用的。以 SwiGLU 为例：

$$
\mathrm{FFN}(\mathbf u)=W_2\big(\mathrm{SiLU}(W_1\mathbf u)\odot W_3\mathbf u\big)
=\sum_{j=1}^{m}W_2^{(j)}\big(\mathrm{SiLU}(W_1^{(j)}\mathbf u)\odot W_3^{(j)}\mathbf u\big)
$$

把 $W_1,W_3$ 的行、$W_2$ 的列按隐藏维分成 $m$ 段，大 FFN 的输出**恰好等于** $m$ 个小 FFN 的输出之和（脚本第 2 节，误差 $10^{-16}$）。这有两层含义：

- **粗路由是细路由的特例**：选中一个粗专家，等于选中它的全部 $m$ 个切片、并给它们相同的门控值；
- **细路由多出的自由**：可以只取一个粗专家的几片，再和别的专家的几片拼在一起。

所以细粒度切分不改变模型“能表示什么”的上限，它改变的是路由能挑出的组合，以及训练时知识怎样被分到参数上。

### 4.3 组合数

论文给的例子：$N=16$，top-2 有 $\binom{16}{2}=120$ 种组合；每个专家切成 4 份后，64 选 8 有 $\binom{64}{8}=4{,}426{,}165{,}368$ 种。同样的计算量，组合多了约 $3.7\times10^7$ 倍。

![细粒度切分：参数一个不多，组合多出七个数量级](../images/deepseekmoe-combinatorics.svg)

| 配置 | 组合数 |
|---|---:|
| 16 选 2（论文例） | 120 |
| 64 选 8（每个切 4 份） | 4,426,165,368 |
| 63 选 7（2B 模型，扣掉 1 个共享） | 553,270,671 |
| 64 选 6（16B 模型） | 74,974,368 |
| 128 选 12（145B 模型） | 约 $2.4\times10^{16}$ |
| 160 选 6（DeepSeek-V2） | 约 $2.1\times10^{10}$ |
| 256 选 8（DeepSeek-V3） | 约 $4.1\times10^{14}$ |

组合数本身不是性能，它只说明路由能更精确地挑出“这个 token 需要的那几块知识”。论文的论证是：知识被分得更细，每个专家就更专精。

### 4.4 代价

专家越小，每个专家的矩阵越窄，GPU 上的矩阵乘越难跑满。论文在 16B 上就停在 $\frac14$，原话是更细的粒度“due to the potential reduction in computational efficiency”没有采用（§5.1.2），在 145B 上才切到 $\frac18$。另外，路由要在更多专家上做 top-K，专家并行时 token 要发往更多专家，通信也更碎。这些工程问题后来在 DeepSeek-V2/V3 里靠设备受限路由、节点受限路由和专门的 all-to-all 内核来处理。

---

## 5. 共享专家隔离（§3.2）

### 5.1 做法

在细粒度的基础上，再拿出 $K_s$ 个专家当**共享专家**：不管路由怎么打分，每个 token 都确定地经过它们。为保持计算量，路由专家的激活数减去 $K_s$（图 2(c)）：

$$
\mathbf h^l_t=\sum_{i=1}^{K_s}\mathrm{FFN}_i(\mathbf u^l_t)
+\sum_{i=K_s+1}^{mN} g_{i,t}\,\mathrm{FFN}_i(\mathbf u^l_t)+\mathbf u^l_t \tag{9}
$$

$$
g_{i,t}=s_{i,t}\ \text{若}\ s_{i,t}\in\mathrm{Topk}(\{s_{j,t}\mid K_s+1\le j\le mN\},\,mK-K_s),\qquad
s_{i,t}=\mathrm{Softmax}_i\!\left({\mathbf u^l_t}^{\!\top}\mathbf e^l_i\right) \tag{10–11}
$$

最终：共享专家 $K_s$ 个，路由专家 $mN-K_s$ 个，非零门控 $mK-K_s$ 个。共享专家的输出不乘门控值，系数是 1。

### 5.2 为什么能减少冗余

假设每个 token 都需要一块公共知识 $c$，外加一块主题知识。没有共享专家时，任何一个可能被单独选中的路由专家都得自己存一份 $c$；有了共享专家，$c$ 只存一次，路由专家只管各自的主题。脚本第 3 节用一个计数玩具说明：16 个路由专家各存一份 $c$，换成 1 共享 + 15 路由后，少存 15 份。

这只是直觉。论文的证据是实验（§4.4、§4.5）：

- 在 GShard 上隔离出 1 个共享专家，多数基准变好（图 3）；
- 训练好的 DeepSeekMoE 2B，**推理时**关掉共享专家、改开 1 个路由专家（计算量不变），Pile loss 从 1.808 升到 2.414。

第二条要读准：它没有重新训练，说明的是“这个训练好的模型高度依赖共享专家”，即共享专家装了路由专家没装的东西；它不能直接证明“不带共享专家训练出来的模型更差”。

### 5.3 共享与路由的比例

在 64 个总专家、激活数不变的条件下，隔离 1、2、4 个共享专家，Pile loss 分别是 1.808、1.806、1.811，差别不大。论文按 1.806 那一档取“共享 : 激活路由 = 1 : 3”，放大时一直沿用：

| 模型 | 共享 | 路由（激活 / 总数） | 比例 |
|---|---:|---:|---:|
| 2B | 1 | 7 / 63 | 1 : 7 |
| 16B | 2 | 6 / 64 | 1 : 3 |
| 145B | 4 | 12 / 128 | 1 : 3 |

---

## 6. 负载均衡（§3.3）

自动学出来的路由可能不均衡，有两个后果：

1. **路由坍缩**（Shazeer 等，2017）：总选那几个专家，其他专家得不到训练；
2. **算力瓶颈**：专家分在多张卡上时，热门专家所在的卡成为短板。

### 6.1 专家级均衡损失

$$
\mathcal L_{\mathrm{ExpBal}}=\alpha_1\sum_{i=1}^{N'}f_iP_i,\qquad
f_i=\frac{N'}{K'T}\sum_{t=1}^{T}\mathbb 1(\text{token }t\text{ 选中专家 }i),\qquad
P_i=\frac1T\sum_{t=1}^{T}s_{i,t} \tag{12–14}
$$

其中 $N'=mN-K_s$，$K'=mK-K_s$。$f_i$ 是归一化后的被选频率（均匀时为 1），$P_i$ 是平均亲和度。$f_i$ 不可导，梯度只经 $P_i$ 回传：被选得多的专家，其亲和度被往下压。路由完全均匀时 $\sum f_iP_i\approx1$；坍缩到 $K'$ 个专家时趋近 $N'/K'$（脚本第 4 节：8 选 2，均匀 1.000，坍缩 3.78）。

### 6.2 设备级均衡损失

把路由专家分成 $D$ 组 $\{\mathcal E_1,\dots,\mathcal E_D\}$，每组放一台设备：

$$
\mathcal L_{\mathrm{DevBal}}=\alpha_2\sum_{d=1}^{D}f'_dP'_d,\qquad
f'_d=\frac{1}{|\mathcal E_d|}\sum_{j\in\mathcal E_d}f_j,\qquad
P'_d=\sum_{j\in\mathcal E_d}P_j \tag{15–17}
$$

论文的观点：要缓解算力瓶颈，不必在专家级强求均衡，过强的约束会损害性能；**设备之间**均衡就够了。所以实践中 $\alpha_1$ 取小（只防坍缩），$\alpha_2$ 取大。脚本第 4 节构造了一个例子：每台设备内部两个专家一冷一热，但设备之间完全均衡。此时专家级损失是 1.90，设备级损失仍是最小值 1.00。

### 6.3 三个规模的实际取值

| 模型 | 部署方式 | $\alpha_1$ | $\alpha_2$ | 丢 token |
|---|---|---:|---:|---|
| 2B | 全部参数在一张卡上 | 0.01 | 不用 | 不丢 |
| 16B | 流水线并行，每层专家全在一台设备上 | 0.001 | 不用 | 不丢 |
| 145B | 每层路由专家均匀分到 4 台设备（专家并行） | 0.003 | 0.05 | — |

16B 的 $\alpha_1$ 很小，论文的解释是：在它的并行方式下，更大的 $\alpha_1$ 提高不了计算效率，只会损害性能。

---

## 7. 验证实验：2B 规模（§4）

### 7.1 设置

- **数据**：DeepSeek-AI 自建的多语言语料（以中英文为主，含网页、数学、代码、出版物等），取 100B token；BPE 词表 8K。
- **框架**：HAI-LLM，张量并行、ZeRO 数据并行、PipeDream 流水线、专家并行；门控和多专家线性层融合用 CUDA / Triton 写了内核。A100 和 H800 集群。
- **模型**：9 层，隐藏维 1280，10 个头 × 128 维，初始化标准差 0.006。所有 FFN 都换成 MoE；总专家参数 = 16 个标准 FFN，激活专家参数 = 2 个标准 FFN。总参数约 2B，激活约 0.3B。
- **训练**：AdamW（$\beta_1=0.9,\beta_2=0.95$，weight decay 0.1）；前 2K 步线性 warmup 到 $1.08\times10^{-3}$，在 80% 和 90% 处各乘 0.316；梯度裁剪 1.0；batch 2K 条 × 2K 长度 = 4M token，25,000 步。不用 dropout，不丢 token，$\alpha_1=0.01$。
- **评测**：Pile loss；HellaSwag、PIQA、ARC-e/c；RACE-m/h；HumanEval、MBPP；TriviaQA、NaturalQuestions。

### 7.2 表 1：同样大小的五种结构

| 指标 | Dense | Hash Layer | Switch | GShard | DeepSeekMoE |
|---|---:|---:|---:|---:|---:|
| 总参数 | 0.2B | 2.0B | 2.0B | 2.0B | 2.0B |
| 激活参数 | 0.2B | 0.2B | 0.2B | 0.3B | 0.3B |
| FLOPs / 2K token | 2.9T | 2.9T | 2.9T | 4.3T | 4.3T |
| Pile loss | 2.060 | 1.932 | 1.881 | 1.867 | **1.808** |
| HellaSwag | 38.8 | 46.2 | 49.1 | 50.5 | **54.8** |
| ARC-challenge | 26.0 | 28.2 | 30.2 | 31.6 | **34.3** |
| TriviaQA | 4.9 | 6.5 | 8.9 | 10.2 | **16.6** |
| NaturalQuestions | 1.4 | 1.4 | 2.5 | 3.2 | **5.7** |

DeepSeekMoE 有 1 个共享专家 + 63 个路由专家，每个专家是标准 FFN 的 0.25 倍，即 $m=4$、$K_s=1$、激活 1 + 7。和 GShard 相比，总参数和激活参数完全相同，差距全部来自结构。知识密集的 TriviaQA 从 10.2 到 16.6，提升最明显。

### 7.3 表 2：和更大的模型比

![验证实验：同样大小，loss 追平 1.5 倍的 GShard](../images/deepseekmoe-results.svg)

| 指标 | GShard×1.5 | Dense×16 | DeepSeekMoE |
|---|---:|---:|---:|
| 相对专家大小 | 1.5 | 1 | 0.25 |
| 专家（共享 + 路由） | 0 + 16 | 16 + 0 | 1 + 63 |
| 激活专家 | 0 + 2 | 16 + 0 | 1 + 7 |
| 总专家参数 | 2.83B | 1.89B | 1.89B |
| 激活专家参数 | 0.35B | 1.89B | 0.24B |
| FLOPs / 2K token | 5.8T | 24.6T | 4.3T |
| Pile loss | 1.808 | 1.806 | 1.808 |

- **GShard×1.5**：专家放大 1.5 倍，专家参数和专家计算都是 1.5 倍。DeepSeekMoE 与它 loss 相同，只用 74% 的 FLOPs。
- **Dense×16**：为了公平，不用常见的注意力 : FFN = 1 : 2 配比，而是配 16 个常开的共享专家，模拟 16 倍 FFN 参数的稠密模型。它是同样总参数下 MoE 在“容量”意义上的上界。DeepSeekMoE 与它只差 0.002。

附录还有两组：GShard×1.2 的 loss 为 1.824；Dense×4 的 loss 为 1.908。把总参数放大到 13.3B 时（附录表 10），DeepSeekMoE 在多数基准上明显超过 GShard×1.5（19.8B）。

### 7.4 消融（图 3）

所有对比模型的总参数和激活参数相同，成绩按每项最好结果归一化：

1. GShard（0 共享 + 16 选 2）；
2. \+ 共享专家隔离（1 共享 + 15 选 1）；
3. \+ 细粒度切分（1 共享 + 31 选 3）；
4. \+ 更细切分（1 共享 + 63 选 7）。

整体趋势是逐级变好，TriviaQA 和 NaturalQuestions 上最明显（GShard 归一化后约 0.6，最细一档为 1.0）。PIQA、ARC-challenge 上前三档差别很小，个别基准上第二档比 GShard 略低。所以“逐级变好”说的是整体趋势，不是每个基准都单调。

---

## 8. 专家专精分析（§4.5）

这一节都用表 1 的 DeepSeekMoE 2B（1 共享 + 63 选 7）。

### 8.1 路由专家之间冗余更低（图 4）

对每个 token，屏蔽路由概率最高的一部分专家，再从剩下的专家里选 top-K，看 Pile loss 升多少。对照组选 GShard×1.5，因为两者不屏蔽时 loss 相同（1.808）。

读图近似：屏蔽 1/16 时，DeepSeekMoE 升到约 7.5，GShard×1.5 约 5.6；屏蔽 4/16 时分别约 9.0 和 7.7。DeepSeekMoE 对屏蔽更敏感，论文的解读是：它的每个路由专家更不可替代；GShard×1.5 的专家之间冗余更多，被屏蔽后别的专家还能顶上。

### 8.2 共享专家不可被路由专家替代

关掉共享专家、多开一个路由专家，计算量不变，Pile loss 从 1.808 升到 2.414（见 5.2 节对这条证据的限定）。

### 8.3 更少的激活也够（图 5、图 6）

把激活的路由专家数从 3 调到 7（读图近似）：

| 激活路由专家 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|
| Pile loss | 1.956 | 1.867 | 1.831 | 1.814 | 1.808 |

只开 4 个路由专家（加 1 个共享，共 5 个 $\frac14$ FFN，激活专家参数为 GShard 的 5/8），就已追平 GShard 的 1.867。

为了更严格，论文又**从头训练**了一个 1 共享 + 63 选 3 的模型，激活专家参数只有 GShard 的一半（1 + 3 = 4 个 $\frac14$ FFN，合 1 个标准 FFN；GShard 是 2 个）。图 6 显示它在 HellaSwag、PIQA、ARC、TriviaQA、NaturalQuestions 上都超过 GShard。论文据此说 DeepSeekMoE 激活参数中“有效参数”的比例更高。

---

## 9. 放大：16B、对齐和 145B（§5–7）

![放大与之后：从 16B 到 V3 的 671B](../images/deepseekmoe-after.svg)

### 9.1 DeepSeekMoE 16B 的配置

- 28 层，隐藏维 2048，16 个头 × 128 维；初始化标准差 0.006；BPE 词表 100K（`config.json` 中为 102400）。
- **第一层保持稠密**，其余 27 层换成 MoE，原因是第一层的负载均衡收敛特别慢。
- 每个 MoE 层：2 个共享专家 + 64 个路由专家，每个专家是标准 FFN 的 0.25 倍；每个 token 经过 2 个共享 + 6 个路由。
- 总参数约 16.4B，激活约 2.8B。
- 训练：2T token；AdamW 同上；最大学习率 $4.2\times10^{-4}$；batch 4.5K 条 × 4K 长度 = 18M token，106,449 步；$\alpha_1=0.001$；不丢 token，不用设备级损失。

用公开 `config.json` 自己算一遍参数（脚本第 5 节）：专家中间维 1408（= 5632 / 4，5632 约为 $\frac83\times2048$ 向上取整），注意力 $4d^2\times28\approx0.47$B，首层稠密 FFN 中间维 10944，词嵌入和输出层不共享。合计 16.38B 总参数、2.83B 激活，和论文一致。

### 9.2 和 DeepSeek 7B 比（表 3）

两者用同一份 2T token 语料，差别只在结构：

| 指标 | DeepSeek 7B（稠密） | DeepSeekMoE 16B |
|---|---:|---:|
| 总 / 激活参数 | 6.9B / 6.9B | 16.4B / 2.8B |
| FLOPs / 4K token | 183.5T | 74.4T（40.5%） |
| Pile BPB | 0.75 | **0.74** |
| HellaSwag | 75.4 | **77.1** |
| TriviaQA | 59.7 | **64.8** |
| NaturalQuestions | 22.2 | **25.5** |
| MMLU | **48.2** | 45.0 |
| CEval | **45.0** | 40.6 |
| CMMLU | **47.2** | 42.5 |

总体打平。DeepSeekMoE 16B 在语言建模和知识密集任务上更强，论文把它归因于 MoE 的 FFN 参数多，而 FFN 被认为负责知识记忆（Dai 等，2022 的 knowledge neurons）。在 MMLU 这类多选题上更弱，论文归因于注意力参数少：DeepSeekMoE 16B 只有约 0.5B 注意力参数，DeepSeek 7B 有 2.5B；他们此前发现 DeepSeek 7B 的 MQA 版本在 MMLU 类任务上也吃亏。

部署上，16.4B 参数在 bf16 下约 30.5 GiB，**单张 40GB GPU 无需量化**即可加载；论文称经过适当的算子优化，推理速度可接近 7B 稠密模型的 2.5 倍。

### 9.3 和开源模型比（表 4、图 1）

和 LLaMA2 7B（同为 2T token）比，DeepSeekMoE 16B 的总参数是它的 245%，计算只要 39.6%。多数基准更好：HumanEval 26.8 vs 14.6，MBPP 39.2 vs 21.8，GSM8K 18.8 vs 15.5；中文基准优势很大（CHID 89.4 vs 37.9），这主要来自语料里的中文和代码、数学数据。MMLU 45.0 vs 45.8 略低。图 1 在 Open LLM Leaderboard 上把它和激活参数相近的开源模型放在一起，它明显高出一截，与激活参数约 2.5 倍的 LLaMA2 7B 相当。

### 9.4 对齐（§6）

当时有研究认为 MoE 从微调里得到的收益不大（Artetxe 等，2022；Fedus 等，2021），也有研究认为 MoE 能从指令微调中获益（Shen 等，2023）。论文用同一份 1.4M 条 SFT 数据（中英为主，覆盖数学、代码、写作、问答、推理、摘要等）微调了三个模型：batch 1024，8 个 epoch，恒定学习率 $10^{-5}$，4K 打包，不用 dropout。

结果（表 5）：DeepSeekMoE Chat 16B 用约 40% 的计算，和 LLaMA2 SFT 7B、DeepSeek Chat 7B 大体相当。代码明显更好（MBPP 46.2，对比 39.0 和 27.8）；DROP 弱很多（33.8 vs 41.7）；MMLU 仍落后 DeepSeek Chat 7B（47.2 vs 49.7），但差距比基座模型时小。

### 9.5 145B 的初步尝试（§7）

- 62 层，隐藏维 4096，32 个头；首层稠密；每层 4 个共享 + 128 个路由专家，每个是标准 FFN 的 0.125 倍，激活 4 + 12。总 144.6B，激活 22.2B。
- 只训了 245B token（13,000 步，batch 18M token）；warmup 后学习率恒定为 $3.0\times10^{-4}$。
- 每层路由专家均匀分到 4 台设备，所以开了设备级损失（$\alpha_2=0.05$），$\alpha_1=0.003$。

表 6 的主要数字：

| 指标 | DeepSeek 67B（稠密） | GShard 137B | DeepSeekMoE 145B | DeepSeekMoE 142B（半激活） |
|---|---:|---:|---:|---:|
| 总 / 激活参数 | 67.4B / 67.4B | 136.5B / 21.6B | 144.6B / 22.2B | 142.3B / 12.2B |
| FLOPs / 4K token | 2057.5T | 572.7T | 585.6T（28.5%） | 374.6T（18.2%） |
| Pile loss | 1.905 | 1.961 | **1.876** | 1.888 |
| TriviaQA | 57.2 | 52.5 | **61.1** | 59.8 |
| MMLU | **45.1** | 26.3 | 39.4 | 37.5 |

同等总参数和计算下，DeepSeekMoE 145B 明显好于 GShard 137B；整体与 DeepSeek 67B 相当，只用 28.5% 的计算；2 共享 + 128 选 6 的半激活版本只用 18.2% 的计算，也大体追平 67B。MMLU 上的差距仍然存在。注意所有模型都只训了 245B token，这是“初步”结果。

DeepSeekMoE 145B 比 GShard 137B 大约 6%，论文解释是把每个专家的中间维对齐到 64 的倍数以提高计算效率。按 $0.125\times5461\approx1365$ 向上对齐到 1408 自己算，得到 144.5B / 22.1B，与表 6 吻合（脚本第 5 节；1408 是推断，论文没有给出）。

---

## 10. 论文之后

### 10.1 DeepSeek 自己的延续

| 模型 | 时间 | MoE 配置 | 总 / 激活 | 负载均衡 |
|---|---|---|---|---|
| DeepSeekMoE 16B | 2024-01 | 2 共享 + 64 路由，选 6 | 16.4B / 2.8B | 专家级损失 |
| DeepSeek-V2 | 2024-05 | 2 共享 + 160 路由，选 6 | 236B / 21B | 专家级 + 设备级 + 通信均衡损失；设备受限路由 |
| DeepSeek-V3 | 2024-12 | 1 共享 + 256 路由，选 8 | 671B / 37B | 无辅助损失（偏置调节）+ 极小的序列级损失；节点受限路由 |
| DeepSeek-V4 系列 | 2026 | 1 共享 + 256 / 384 路由，选 6 | — | 见对应导读 |

V2 的论文直接写着“DeepSeekMoE”作为其 FFN 结构；V3 把亲和度从 softmax 换成 sigmoid，门控值只在选中的专家之间归一化，并用一个每专家偏置 $b_i$ 调节负载：$b_i$ 只参与“选谁”，不参与门控值。脚本第 7 节演示了这一点：偏置更新 300 步后，最热与最冷专家的负载从 220 / 3 变成 78 / 51，门控值始终只由原始 $s_i$ 决定。

### 10.2 业界的采纳与分歧

- **细粒度专家**几乎成了共识。Qwen1.5-MoE-A2.7B（2024-03）用 4 个共享 + 60 个路由专家；OLMoE、Qwen2/3-MoE、Kimi K2 等都用了几十到几百个小专家。Krajewski 等（2024）把“粒度”写进了 MoE 的缩放律。
- **共享专家**则没有共识。OLMoE（2024）的消融里共享专家没有带来收益；Qwen3 技术报告明确说 Qwen3-MoE“不再使用共享专家”，改用全局 batch 级的负载均衡损失。DeepSeek 系列则一直保留共享专家。
- **负载均衡**的做法一路在改：专家级 + 设备级损失（本文）→ 加通信均衡（V2）→ 无辅助损失的偏置调节（Wang 等，2024；V3）→ 全局 batch 级损失（Qwen）。

### 10.3 回头看这篇论文

它的贡献更像是“定下了一个结构模板”，而不是一个精细的理论结论。细粒度专家和共享专家都谈不上全新：前者是 FFN 切分的直接推论，后者在 DeepSpeed-MoE 里已有原型。论文把它们组合起来，在 2B 上做了干净的同参数对比，又在 16B 上开源了权重。随后 V2、V3 的成功，让这个模板成了大规模 MoE 的默认选项之一。

---

## 11. 代码：把机制变成可运行检查

### 11.1 零依赖最小实现

```bash
python3 papers/to-2026/code/deepseekmoe_minimal.py
```

纯 Python 标准库，本机不到 1 秒跑完，全部检查通过。脚本分 7 节：

| 节 | 内容 | 代码位置 |
|---|---|---|
| 1 | 图 2 的三种 MoE 层（式 3–5、6–8、9–11）；总专家参数和激活参数相同 | `Expert` 第 72 行，`MoELayer` 第 115 行，检查在第 152 行起 |
| 2 | 大 FFN = 切片之和（误差 $10^{-16}$）；组合数 120 与 4,426,165,368 | `Expert.split` 第 95 行，检查在第 180 行起 |
| 3 | 公共知识的冗余计数；1/2/4 个共享专家；1 : 3 比例 | 第 218 行起 |
| 4 | 专家级与设备级均衡损失：均匀 1.000、坍缩 3.78、设备内不均时 1.90 vs 1.00 | `expert_balance` 第 247 行，`device_balance` 第 258 行，检查在第 269 行起 |
| 5 | 参数账：2B（1.89B / 0.24B）、16B（16.38B / 2.83B，注意力 0.47B）、145B、GShard 137B；计算比例 | `count` 第 306 行，检查在第 319 行起 |
| 6 | 表 1、表 2、图 5 的数字 | 第 364 行起 |
| 7 | DeepSeek-V3 的无辅助损失均衡：偏置管选择，门控用原始亲和度 | 第 385 行起 |

脚本不训练语言模型，也不复现论文的任何实验；第 6 节只是把论文数字放在一起做一致性检查。

核心的 MoE 前向只有几行：

```python
def __call__(self, u):
    out = list(u)                                   # 残差
    for ex in self.shared:                          # 共享专家：常开，系数 1
        out = add(out, ex(u))
    for g, ex in zip(self.gates(u), self.routed):   # 路由专家：只算 top-k
        if g:
            out = add(out, scale(g, ex(u)))
    return out
```

### 11.2 一个 PyTorch 版本

下面是一个便于阅读的 DeepSeekMoE 层，按 16B 的配置写（softmax 门控、top-K 后不归一化、专家级均衡损失）。逐专家循环只为清楚，不追求速度；本机没有安装 PyTorch，这段代码没有在本机运行。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class DeepSeekMoE(nn.Module):
    """d=2048, n_shared=2, n_routed=64, top_k=6, expert hidden 1408 for the 16B model."""

    def __init__(self, d, expert_hidden, n_shared, n_routed, top_k, alpha1=0.001):
        super().__init__()
        # 论文把 Ks 个共享专家写成独立的 FFN；等价地，可合成一个宽 Ks*h 的 FFN（第 4.2 节）
        self.shared = Expert(d, n_shared * expert_hidden)
        self.routed = nn.ModuleList(Expert(d, expert_hidden) for _ in range(n_routed))
        self.centroids = nn.Linear(d, n_routed, bias=False)       # e_i
        self.top_k, self.n_routed, self.alpha1 = top_k, n_routed, alpha1

    def forward(self, u):                                   # u: [T, d]
        T = u.shape[0]
        s = self.centroids(u).softmax(dim=-1)               # 式 11，在全部路由专家上
        g, idx = s.topk(self.top_k, dim=-1)                 # 式 10，不再归一化
        out = u + self.shared(u)                            # 式 9 前两项
        for e in range(self.n_routed):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if rows.numel():
                out = out.index_add(0, rows, g[rows, slot, None] * self.routed[e](u[rows]))
        # 式 12–14：专家级均衡损失
        counts = torch.zeros(self.n_routed, device=u.device).scatter_add_(
            0, idx.flatten(), torch.ones(idx.numel(), device=u.device))
        f = counts * self.n_routed / (self.top_k * T)
        P = s.mean(dim=0)
        aux = self.alpha1 * (f.detach() * P).sum()
        return out, aux
```

把 `n_shared` 设为 0、`expert_hidden` 设为标准 FFN 宽度、`top_k=2`，就退回 GShard 式的 MoE 层。

---

## 12. 常见误解

### 12.1 “细粒度切分增加了参数或计算”

没有。专家宽度乘 $\frac1m$，个数和激活数都乘 $m$，总专家参数和激活专家参数都不变（图 2 的说明、脚本第 1 节）。实际的额外开销在路由（更多专家上的 top-K）、通信和小矩阵的硬件效率上。

### 12.2 “共享专家就是在 MoE 旁边加一个稠密 FFN，多花了计算”

共享专家的计算是从路由专家的配额里扣出来的：路由激活数从 $mK$ 减到 $mK-K_s$，总激活量不变。

### 12.3 “共享专家已被证明是必需的”

论文的直接证据是：GShard 加 1 个共享专家在多数基准上更好（图 3）；训练好的模型去掉共享专家后 loss 大涨（不重新训练）。后来的 OLMoE 消融没看到共享专家的收益，Qwen3-MoE 也去掉了共享专家。它是一个有效的设计选项，不是定论。

### 12.4 “DeepSeekMoE 16B 全面超过 7B 稠密模型”

是“总体相当”。语言建模和知识类任务更好，MMLU、CEval、CMMLU 等多选题明显更差，论文自己把原因归到注意力参数太少。

### 12.5 “MoE 的激活参数少，所以显存也少”

16B 模型推理时 16.4B 参数都要放进显存（bf16 约 30.5 GiB），只是每个 token 只用到 2.8B。省的是计算，不是存储。论文强调“单卡 40GB 可部署”，正是因为总参数不大。

### 12.6 “门控值在选中的专家之间归一化”

DeepSeekMoE（和 V2）是在全部路由专家上做 softmax，选 top-K 后不再归一化，选中专家的门控值之和小于 1。归一化是 V3 改用 sigmoid 之后的做法。

### 12.7 “2B 的结果说明 DeepSeekMoE 达到了 MoE 的理论上界”

论文的说法是“至少在约 2B 参数、100B token 的规模上”与 Dense×16 接近。到了 13.3B 的附录对比和 145B，论文只和 GShard、稠密模型比，没有再给“上界”对照。

### 12.8 “145B 的结论和 16B 一样可靠”

145B 只训了 245B token，用的是恒定学习率，论文标题就写着“Ongoing”。“28.5%（甚至 18.2%）的计算追平 67B”是初步结果。

---

## 13. 局限

### 13.1 证据大多是“同参数对比”，机理解释偏直觉

“知识混杂、知识冗余、专家专精”是论证框架，不是可直接测量的量。§4.5 的分析（屏蔽 top 专家、关掉共享专家）都是对训练好的模型做推理时扰动，说明的是“依赖程度”，而不是“专精”本身。论文没有像后来的一些工作那样，直接分析每个专家激活在哪些 token、领域上。

### 13.2 消融规模小

所有消融都在 2B、100B token 上做。共享专家数量的消融中，1、2、4 个共享专家的 loss 差在 0.005 以内，用来定“1 : 3”这个比例，证据偏弱。

### 13.3 工程代价没有量化

细粒度会降低硬件效率、增加通信，论文只在 16B 的配置说明里提了一句，没有给出吞吐数据；“推理接近 2.5 倍速度”也没有给出实验设置。

### 13.4 注意力被压缩带来的短板

16B 和 145B 都在多选题上落后同等规模的稠密模型。论文给出的解释（注意力参数少）合理，但没有做“加大注意力”的对照实验。

### 13.5 与同期模型的比较不完全对齐

和 LLaMA2 7B、Open LLM Leaderboard 上的模型比较时，训练数据不同（DeepSeek 语料有更多中文、代码和数学），优势里有一部分来自数据。论文对此有说明；只有和 DeepSeek 7B 的比较是同一份数据。

---

## 14. 历史位置

### 14.1 前后脉络

- **1991 / 1994**：Jacobs、Jordan 等提出专家混合。
- **2017**：Shazeer 等的稀疏门控 MoE，LSTM 语言模型。
- **2020–2022**：GShard（top-2）、Switch（top-1）、GLaM、ST-MoE、Expert Choice、DeepSpeed-MoE（Residual-MoE 提出共享 + 路由的雏形）。
- **2023-12 / 2024-01**：Mixtral 8×7B（8 选 2）开源；DeepSeekMoE 16B 开源。
- **2024**：DeepSeek-V2 用 DeepSeekMoE + MLA；Qwen1.5-MoE 采用细粒度 + 共享专家；无辅助损失负载均衡提出。
- **2024-12**：DeepSeek-V3，671B / 37B，1 共享 + 256 路由。
- **2025 以后**：细粒度、数百个专家的 MoE 成为开源大模型的主流结构。

### 14.2 在今天的模型里

“很多个小专家 + top-K 路由”已是大规模开源 MoE 的标准配置；共享专家在 DeepSeek 系列里一直保留，其他团队有用有不用。DeepSeekMoE 这篇论文因此常被当作“细粒度 MoE”的起点来引用。

---

## 15. 怎样阅读这篇论文

1. **先看图 2 和 §3**（约 2 页）：三个子图加式 6–11，就是全部方法。
2. **§3.3 的两个均衡损失**：自己推一下均匀路由时 $\sum f_iP_i=1$。
3. **§4.2–4.3 的表 1、表 2**：理解“同参数对比”和“上界”的设定，这是论文的主要证据。
4. **§4.4 的图 3 和 §4.5 的图 4–6**：看清哪些是重新训练的对比，哪些是推理时扰动。
5. **§5 的表 3**：注意 MMLU 的短板和论文的解释。
6. **§6、§7 可以略读**：记住 SFT 能用、145B 是初步结果即可。
7. **附录表 7**：三个规模的超参数一览，配合脚本第 5 节的参数账一起看。
8. **想动手**：跑 `code/deepseekmoe_minimal.py`；把第 4 节的偏置改一改，看专家级和设备级损失各自怎么变。

### 前置知识

- Transformer 的 FFN、SwiGLU；
- MoE 基础：门控、top-K 路由、负载均衡损失（建议先读 [Switch Transformer](../16_Switch_Transformer_2021_原理.md)）；
- 专家并行、流水线并行的基本概念。

### 读完接着看

- [Mixtral](../27_Mixtral_2024_原理.md)：同期的“8 个大专家选 2”对照；
- [DeepSeek LLM](../239_DeepSeek_LLM_2024/239_DeepSeek_LLM_2024_原理.md)：DeepSeek 7B / 67B 稠密基线；
- [DeepSeek-V2](../49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md)：DeepSeekMoE + MLA，设备受限路由和通信均衡损失；
- [DeepSeek-V3](../50_DeepSeek_V3_2024/50_DeepSeek_V3_2024_原理.md)：sigmoid 门控与无辅助损失的负载均衡；
- [DeepSeek-V4](../258_DeepSeek_V4_2026/258_DeepSeek_V4_2026_原理.md)：仍以 DeepSeekMoE 为 FFN。

---

## 16. 面试 / 自测

1. **DeepSeekMoE 的两条策略是什么？** 细粒度专家切分（专家切 $m$ 份、激活乘 $m$）；共享专家隔离（$K_s$ 个常开，路由少选 $K_s$ 个）。
2. **论文说传统 MoE 的两个问题是什么？** 知识混杂：专家少，一个专家要装多种知识；知识冗余：多个专家重复学公共知识。
3. **细粒度切分会增加参数或计算吗？** 不会；总专家参数仍是 $N$ 个 FFN，激活仍是 $K$ 个 FFN。
4. **为什么说切分是“精确”的？** FFN 激活逐隐藏单元作用，按隐藏维切开后各片输出之和等于原输出；粗路由是细路由的特例。
5. **$N=16$ 时 top-2 和切 4 份后的组合数？** 120 和 $\binom{64}{8}=4{,}426{,}165{,}368$。
6. **写出 DeepSeekMoE 层的公式。** $\mathbf h=\mathbf u+\sum_{i\le K_s}\mathrm{FFN}_i(\mathbf u)+\sum_{i>K_s}g_i\mathrm{FFN}_i(\mathbf u)$，$g_i$ 为 softmax 亲和度、只保留路由专家中 top-$(mK-K_s)$。
7. **门控值在选中专家之间归一化吗？** DeepSeekMoE 不归一化（`norm_topk_prob=false`）；V3 改用 sigmoid 后在选中专家间归一化。
8. **共享专家的思想来源？** DeepSpeed-MoE 的 Residual-MoE；论文称那边是工程视角，这里是算法视角。
9. **共享专家与激活路由专家的比例怎么定的？** 1、2、4 个共享专家的 Pile loss 为 1.808、1.806、1.811，取 1 : 3。
10. **专家级均衡损失怎么算？均匀时等于多少？** $\alpha_1\sum f_iP_i$，$f_i=\frac{N'}{K'T}\sum_t\mathbb 1$，$P_i$ 为平均亲和度；均匀时 $\sum f_iP_i\approx1$。
11. **为什么还要设备级损失？$\alpha_1$、$\alpha_2$ 怎么取？** 只需设备间均衡，过强的专家级约束伤性能；$\alpha_1$ 小、$\alpha_2$ 大（145B：0.003 和 0.05）。
12. **2B 实验里 DeepSeekMoE 和 GShard 的 Pile loss？** 1.808 vs 1.867；GShard×1.5 为 1.808，Dense×16 为 1.806。
13. **Dense×16 为什么算 MoE 的上界？** 16 个 FFN 全部常开，在同样总参数下容量最大；为公平它不用常规的注意力 : FFN 配比。
14. **关掉共享专家会怎样？这说明什么？** Pile loss 1.808 → 2.414（计算不变、不重训）；说明训练好的模型依赖共享专家，路由专家替代不了它。
15. **图 4 的实验怎么做、说明什么？** 屏蔽每个 token 路由概率最高的若干专家；DeepSeekMoE 的 loss 涨得更多，说明路由专家之间冗余更少。
16. **只激活多少个路由专家就能追平 GShard？** 4 个（加 1 个共享）。
17. **DeepSeekMoE 16B 的配置？** 28 层、d=2048；首层稠密；2 共享 + 64 路由选 6，专家为 1/4 FFN；16.4B / 2.8B；2T token。
18. **16B 的计算是 DeepSeek 7B 的多少？弱项在哪里，原因是什么？** 40.5%；MMLU 等多选题较弱，注意力参数只有约 0.5B（7B 为 2.5B）。
19. **为什么第一层不用 MoE？** 第一层的负载均衡收敛特别慢。
20. **后来的 DeepSeek-V3 改了什么？** 1 共享 + 256 路由选 8；sigmoid 亲和度；用每专家偏置做无辅助损失负载均衡，偏置只影响选择不影响门控值。

---

## 17. 参考资料

1. Dai, D., Deng, C., Zhao, C., et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* 2024. [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
2. Jacobs, R. A., Jordan, M. I., Nowlan, S. J., Hinton, G. E. *Adaptive Mixtures of Local Experts.* Neural Computation, 1991.
3. Shazeer, N., et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR, 2017. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
4. Lepikhin, D., et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding.* ICLR, 2021. [arXiv:2006.16668](https://arxiv.org/abs/2006.16668)
5. Fedus, W., Zoph, B., Shazeer, N. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR, 2022. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
6. Roller, S., et al. *Hash Layers For Large Sparse Models.* NeurIPS, 2021. [arXiv:2106.04426](https://arxiv.org/abs/2106.04426)
7. Rajbhandari, S., et al. *DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale.* ICML, 2022. [arXiv:2201.05596](https://arxiv.org/abs/2201.05596)
8. Zoph, B., et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models.* 2022. [arXiv:2202.08906](https://arxiv.org/abs/2202.08906)
9. Zhou, Y., et al. *Mixture-of-Experts with Expert Choice Routing.* NeurIPS, 2022. [arXiv:2202.09368](https://arxiv.org/abs/2202.09368)
10. Dai, D., et al. *Knowledge Neurons in Pretrained Transformers.* ACL, 2022.
11. DeepSeek-AI. *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism.* 2024. [arXiv:2401.02954](https://arxiv.org/abs/2401.02954)
12. Jiang, A. Q., et al. *Mixtral of Experts.* 2024. [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
13. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* 2024. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
14. Wang, L., et al. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* 2024. [arXiv:2408.15664](https://arxiv.org/abs/2408.15664)
15. DeepSeek-AI. *DeepSeek-V3 Technical Report.* 2024. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
16. Krajewski, J., et al. *Scaling Laws for Fine-Grained Mixture of Experts.* 2024. [arXiv:2402.07871](https://arxiv.org/abs/2402.07871)
17. Muennighoff, N., et al. *OLMoE: Open Mixture-of-Experts Language Models.* 2024. [arXiv:2409.02060](https://arxiv.org/abs/2409.02060)
18. Qwen Team. *Qwen3 Technical Report.* 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
