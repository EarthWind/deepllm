# DeepSeek-V4 原理与实现：CSA + HCA 混合注意力如何把百万 token 上下文做便宜，mHC、Muon 与多教师 OPD 如何撑起 1.6T MoE

![DeepSeek-V4 主视觉：长序列被压缩成少量 KV 条目，再由 indexer 挑选](../images/deepseek-v4-hero.png)

> **论文**：DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence<br>
> **作者**：DeepSeek-AI<br>
> **时间**：2026 年 4 月 26 日；本文依据 arXiv v1（[本地 PDF](./DeepSeek-V4_Towards_Highly_Efficient_Million-Token_Context_Intelligence_arXiv_v1.pdf)），共 58 页，正文 44 页<br>
> **关键词**：Compressed Sparse Attention（CSA）、Heavily Compressed Attention（HCA）、Lightning Indexer、Shared-KV MQA、Attention Sink、mHC、Sinkhorn-Knopp、Muon、混合 Newton-Schulz、Hash 路由、Anticipatory Routing、SwiGLU Clamping、On-Policy Distillation、FP4 QAT<br>
> **原文**：[arXiv](https://arxiv.org/abs/2606.19348) · [HTML](https://arxiv.org/html/2606.19348) · [PDF](https://arxiv.org/pdf/2606.19348)<br>
> **官方资源**：[HF 模型集合](https://huggingface.co/collections/deepseek-ai/deepseek-v4) · [参考推理实现（V4-Pro inference）](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference) · [MegaMoE（DeepGEMM PR #304）](https://github.com/deepseek-ai/DeepGEMM/pull/304)<br>
> **本文代码**：[零依赖 CSA/HCA 压缩 + indexer 与 sink + 部分 RoPE + mHC Sinkhorn + 混合 Newton-Schulz + 1M 成本账 + 反向 KL 蒸馏](../code/deepseek_v4_minimal.py)<br>
> **配套**：[方法图解](./illustrated/deepseek-v4-illustrated.md) · [故事版](./DeepSeek_V4_2026_storytelling.html)

> **版本边界**：本文讨论论文中的 **DeepSeek-V4-Pro**（1.6T 总参数 / 49B 激活）与 **DeepSeek-V4-Flash**（284B / 13B），包括 Base 版和 Non-think / Think High / Think Max 三种推理模式。论文自称 **“preview version”**。V4 不是在 V3.2 上继续训练的：注意力换成 CSA + HCA，残差换成 mHC，优化器换成 Muon，两个模型从头预训练了 32T / 33T token。但它大量继承前代：DeepSeekMoE、MTP、无辅助损失负载均衡来自 V3，lightning indexer 与 top-k 选择（DSA）来自 V3.2，GRPO 来自 DeepSeekMath / R1。之后的 V4 正式版、V4.1-Flash 等后续版本的数字与改动不倒灌进本文。

V3.2 用 DSA 把 128K 的注意力“算得少”了，但每个历史 token 仍要缓存一份 KV，indexer 也仍要扫全长。上下文到 1M，这两笔账会重新成为瓶颈。V4 要回答三个问题：

- **长上下文**：1M 上下文的单 token 成本和 KV cache，能不能比 V3.2 还低？
- **规模**：总参数从 671B 涨到 1.6T，残差和优化器还稳不稳？
- **合并**：数学、代码、Agent 等各训一个专家后，怎样合进一个模型，而不是再做一次互相干扰的混合 RL？

答案分别是 **CSA + HCA 混合注意力**、**mHC + Muon（外加两个稳定技巧）** 和 **多教师 On-Policy Distillation**。暗线与 V3.2 相同：注意力省下来的算力和显存，让 1M 上下文的 RL rollout、Agent 长轨迹和测试时扩展跑得起。

---

## 0. 一分钟抓住 DeepSeek-V4

![DeepSeek-V4 方法总览](../images/deepseek-v4-overview.svg)

先记住 20 个结论：

1. **两个模型，都支持 1M 上下文。** V4-Pro 1.6T / 49B 激活、61 层、$d=7168$；V4-Flash 284B / 13B 激活、43 层、$d=4096$。
2. **都是从头预训练。** Flash 32T token，Pro 33T token；序列长度 4K → 16K → 64K → 1M。
3. **两种注意力层交替。** CSA 每 $m=4$ 个 token 压成 1 个 KV 条目，再用 lightning indexer 选 top-k；HCA 每 $m'=128$ 个 token 压成 1 个，不选，直接稠密注意力。
4. **CSA 的压缩是重叠的。** 每个压缩条目由 $2m=8$ 个原始条目逐通道 softmax 加权得到，相邻条目共享一半来源，但长度仍只有 $1/m$。
5. **indexer 继承 V3.2。** $I_{t,s}=\sum_h w^I_{t,h}\,\mathrm{ReLU}(q^I_{t,h}\cdot K^{\text{IComp}}_s)$，64 头 × 128 维，打分对象从 token 变成压缩块；top-k 为 Pro 1024、Flash 512（V3.2 是 2048 个 token）。
6. **KV 只有一个头，同时当 key 和 value**（shared-KV MQA），每个条目 512 维。
7. **输出投影分组做。** $512\times128=65536$ 维的多头输出先分 16 组（Flash 8 组）各投到 1024 维，再投回 $d$。
8. **每层带一个 128 token 的滑窗分支**，补上因果约束下看不到的、尚未压完的当前块。
9. **四个小部件**：Q 与 KV 的逐头 RMSNorm、只在最后 64 维加 RoPE、对输出再乘位置 $-i$ 的 RoPE、可学习的 attention sink。
10. **混合精度存储与计算。** KV 的 RoPE 维 BF16、其余 FP8；indexer 的 QK 计算用 FP4。
11. **1M 上下文下，Pro 的单 token FLOPs 是 V3.2 的 27%、KV cache 是 10%；Flash 是 10% 和 7%。** 相对 BF16 GQA8（head dim 128），KV cache 约 2%。
12. **mHC 把残差流扩成 4 份，残差混合矩阵约束为双随机矩阵。** Sinkhorn-Knopp 迭代 20 次；谱范数 ≤ 1 且乘法封闭，叠多少层都不放大信号。
13. **大部分参数用 Muon**，embedding、输出头、RMSNorm、mHC 静态偏置与门控仍用 AdamW。
14. **混合 Newton-Schulz 共 10 步**：前 8 步 $(3.4445,-4.7750,2.0315)$ 快速逼近，后 2 步 $(2,-1.5,0.5)$ 把奇异值钉在 1。因为有 QK RMSNorm，不用 QK-Clip。
15. **MoE 小改**：亲和度激活 Sigmoid → Sqrt(Softplus)；去掉路由节点数限制；前 3 层 MoE 用按 token ID 的 Hash 路由。
16. **两个“有效但原理未明”的稳定技巧**：Anticipatory Routing（用 $\Delta t$ 步前的参数算路由，只在 loss spike 时开）与 SwiGLU Clamping（linear 分量 $[-10,10]$、gate 上界 10）。
17. **后训练用 OPD 取代 V3.2 的混合 RL**：领域专家各自 SFT + GRPO，再用十多个教师做多教师 On-Policy Distillation，反向 KL，按全词表 logit 计算。
18. **三种推理模式**：Non-think、Think High、Think Max；评测上下文分别为 8K、128K、384K。
19. **结果**（论文报告）：V4-Pro-Max SimpleQA-Verified 57.9、LiveCodeBench 93.5、Codeforces 3206、MRCR 1M 83.5、SWE Verified 80.6；Putnam-2025 拿到 120/120。
20. **自述差距**：知识类仍落后 Gemini-3.1-Pro，推理约落后前沿闭源 3–6 个月，Agent 与闭源有差距；架构偏复杂。

一句话概括：

> DeepSeek-V4 把 KV 在序列维上压缩（CSA 压 4 倍再稀疏选，HCA 压 128 倍直接看），用滑窗补局部、用混合精度压存储，让百万 token 上下文的推理成本降到 V3.2 的几分之一；再用 mHC 和 Muon 稳住 1.6T 规模的训练，用多教师 OPD 把各领域专家合并成一个模型。

---

## 1. 先分清家族与前后代

| 名称 | 时间 | 与本文的关系 |
|---|---|---|
| DeepSeek-V2 | 2024-05 | MLA 的出处：在维度上压缩 KV |
| DeepSeek-V3 | 2024-12 | DeepSeekMoE、无辅助损失均衡、MTP、FP8 训练框架；V4 未说明的细节都沿用 V3 |
| DeepSeek-V3.2 | 2025-12 | DSA（lightning indexer + top-k）与后训练流程的来源；本文所有效率对比的基线 |
| **DeepSeek-V4-Flash** | 2026-04 | 284B / 13B，43 层，前两层纯滑窗，之后 CSA/HCA 交替 |
| **DeepSeek-V4-Pro** | 2026-04 | 1.6T / 49B，61 层，前两层 HCA，之后 CSA/HCA 交替 |
| **V4-Pro-Max / V4-Flash-Max** | 2026-04 | 同一模型在 Think Max 模式下的结果，不是另一个模型 |

```text
DeepSeek-V3 骨架：DeepSeekMoE + MTP + FP8 基础设施
        │  ① 注意力：MLA/DSA → CSA（压 4 倍 + top-k）与 HCA（压 128 倍）交替，加滑窗、sink、QK RMSNorm、部分 RoPE
        │  ② 残差：普通残差 → mHC（4 路残差流，双随机混合矩阵）
        │  ③ 优化器：AdamW → Muon（混合 Newton-Schulz）
        │  ④ MoE 小改 + 两个训练稳定技巧
        ▼
V4-Flash-Base（32T）  V4-Pro-Base（33T），原生 1M 上下文
        │  ⑤ 专家 SFT + GRPO（三种推理强度）→ 多教师 OPD；FP4 QAT
        ▼
V4-Flash / V4-Pro（Non-think / Think High / Think Max）
```

引言的出发点：推理模型靠测试时扩展变强，但 vanilla attention 的二次复杂度让超长上下文和超长推理代价过高；复杂 Agent 工作流、跨文档分析又越来越需要超长上下文。论文还把高效长上下文视为将来探索“在线学习”等范式的必要基础。

---

## 2. 继承了什么

论文第 2 节说：V4 保留 Transformer 与 MTP，MoE 仍是 DeepSeekMoE，只做少量调整，**其他未说明的细节都沿用 V3**。两个模型的配置（§4.2.1 与公开 `config.json`）：

| 项 | V4-Flash | V4-Pro |
|---|---:|---:|
| 层数 / 隐藏维度 $d$ | 43 / 4096 | 61 / 7168 |
| 前两层 | 纯滑窗注意力 | HCA |
| CSA 压缩率 $m$ / HCA 压缩率 $m'$ | 4 / 128 | 4 / 128 |
| indexer 头数 / 维度 | 64 / 128 | 64 / 128 |
| attention top-k | 512 | 1024 |
| query 头数 $n_h$ / 头维度 $c$ | 64 / 512 | 128 / 512 |
| query 压缩维度 $d_c$ | 1024 | 1536 |
| 输出投影组数 $g$ / 中间维 $d_g$ | 8 / 1024 | 16 / 1024 |
| 滑窗 $n_{\text{win}}$ | 128 | 128 |
| MoE | 1 共享 + 256 路由，激活 6，中间维 2048 | 1 共享 + 384 路由，激活 6，中间维 3072 |
| Hash 路由 / MTP 深度 | 前 3 个 MoE 层 / 1 | 前 3 个 MoE 层 / 1 |
| mHC $n_{hc}$ / Sinkhorn 迭代 | 4 / 20 | 4 / 20 |
| 总参数 / 激活参数 | 284B / 13B | 1.6T / 49B |

按 `config.json` 的 `compress_ratios` 数（自己算）：Pro 有 30 个 CSA 层、31 个 HCA 层；Flash 有 21 个 CSA 层、20 个 HCA 层、2 个纯滑窗层。列表末尾多出的 0 属于 MTP 层。

与 V3 的其他差别：所有块都用 MoE，前几层不再是稠密 FFN（换成 Hash 路由 MoE）；词表仍是 128K，只加了几个构造上下文用的特殊 token；预训练改用 sample-level attention masking，打包在一起的不同文档互相看不见。

---

## 3. 长上下文的成本问题：V3.2 还差在哪

把 V3.2 放到 1M，有两笔账会变大：

1. **KV cache 线性增长。** DSA 只减少每步读、算的条目数，不减少缓存；每层每个 token 仍存一个 MLA latent 和一份 indexer key。
2. **indexer 仍扫全长。** 单个条目只有主注意力的约 5.9%，但要对全部 $t$ 个历史 token 打分；$t=1\text{M}$ 时它占 V3.2 注意力 FLOPs 的约 97%（自己算，见第 7 节）。

V4 的思路是在**序列维**上做文章：相邻 token 先合成一个条目。压 4 倍，KV cache 和 indexer 扫描量都降到 1/4；压 128 倍，连 top-k 都不需要了。

| 思路 | 代表 | 省什么 | 不省什么 |
|---|---|---|---|
| 压缩每个条目的维度 | MLA（V2/V3） | 每条 KV 的字节数 | 条目数、每步读取量 |
| 只挑一部分条目 | DSA（V3.2） | 主注意力计算 | KV cache；indexer 仍扫全长 |
| **序列维压缩 + 挑选** | **CSA** | 条目数 + 主注意力计算 | indexer 仍扫全部压缩块（但只有 1/4） |
| **序列维重度压缩** | **HCA** | 条目数（128 倍） | 细粒度信息，需要滑窗与 CSA 补 |

---

## 4. CSA：先压缩，再稀疏选择

![CSA 与 HCA 结构](../images/deepseek-v4-attention.svg)

### 4.1 压缩 KV 条目（式 9–12）

设 $H\in\mathbb R^{n\times d}$。CSA 先算两组 KV 条目和压缩权重（四个矩阵都是 $d\times c$，$c=512$）：

$$
C^a=HW^{aKV},\quad C^b=HW^{bKV},\qquad Z^a=HW^{aZ},\quad Z^b=HW^{bZ}
\tag{9–10}
$$

第 $i$ 个压缩条目：

$$
\big[S^a_{mi:m(i+1)-1};\ S^b_{m(i-1):mi-1}\big]
=\mathrm{Softmax}_{\text{row}}\big(\big[Z^a_{mi:m(i+1)-1}+B^a;\ Z^b_{m(i-1):mi-1}+B^b\big]\big)
\tag{11}
$$

$$
C^{\text{Comp}}_i=\sum_{j=mi}^{m(i+1)-1}S^a_j\odot C^a_j+\sum_{j=m(i-1)}^{mi-1}S^b_j\odot C^b_j
\tag{12}
$$

逐项拆开：

- **$a$ 序列管当前块，$b$ 序列管前一块**，共 $2m$ 个来源。
- **softmax 逐通道**：每个通道在 $2m$ 个元素上归一化，$\odot$ 是逐元素乘，所以每个通道都是来源的凸组合，512 个通道各自决定更看重哪个 token。
- **$B^a,B^b\in\mathbb R^{m\times c}$ 是可学习的位置偏置。**
- **首块填充**：$i=0$ 时 $Z^b$ 填 $-\infty$、$C^b$ 填 0，第 0 个条目只来自第 0 块。
- **重叠但不加长**：第 $i$ 个条目用的 $C^b$ 下标，正好与第 $i-1$ 个条目用的 $C^a$ 下标重叠；条目总数仍是 $n/m$。

论文没有解释为什么要重叠。从结构上看，块边界是人为切的，让每个条目也看到前一块（用另一套投影 $C^b$），相当于平滑了块边界；官方代码注释也只写了 “uses overlapping windows for smoother compression boundaries”。

```python
# 简化自官方 inference/model.py 的 Compressor.forward（prefill 分支）
kv, score = wkv(x), wgate(x)                 # 各 2c 维：前一半给“前一块”，后一半给“当前块”
kv = kv.unflatten(1, (-1, ratio))            # [b, n/m, m, 2c]；尾部不足 m 个的 token 先放进 state
score = score.unflatten(1, (-1, ratio)) + ape          # ape 即位置偏置 B
if overlap:                                  # ratio == 4（CSA）
    kv    = overlap_transform(kv, 0)         # 拼成 [b, n/m, 2m, c]，第 0 块的“前一块”填 0
    score = overlap_transform(score, -inf)
kv = (kv * score.softmax(dim=2)).sum(dim=2)  # 在 2m 个来源上逐通道加权
kv = rms_norm(kv); rope(kv[..., -64:], pos_of_block_start)
```

代码里还能看到论文没写的细节：压缩在 FP32 下做；压出的条目先过 RMSNorm，再在最后 64 维加 RoPE，位置取该块第一个 token；decode 时不足一块的 token 存在 `kv_state` / `score_state` 里，凑满 $m$ 个才压出一个条目——这就是第 12.4 节 state cache 要管的东西。

### 4.2 Lightning Indexer（式 13–17）

indexer 的 key 也用同样的压缩操作得到 $K^{\text{IComp}}\in\mathbb R^{(n/m)\times c^I}$，$c^I=128$。query 端低秩：

$$
c^Q_t=h_tW^{DQ},\qquad [q^I_{t,1};\dots;q^I_{t,n^I_h}]=c^Q_tW^{IUQ}
\tag{13–14}
$$

$c^Q_t$（Pro 1536 维、Flash 1024 维）**同时被主注意力的 query 复用**（式 18）。打分与选择：

$$
w^I_t=h_tW^w,\qquad
I_{t,s}=\sum_{h=1}^{n^I_h}w^I_{t,h}\cdot\mathrm{ReLU}\big(q^I_{t,h}\cdot K^{\text{IComp}}_s\big),\qquad
C^{\text{SprsComp}}_t=\{C^{\text{Comp}}_s\mid I_{t,s}\in\text{Top-k}(I_{t,:})\}
\tag{15–17}
$$

| | V3.2 DSA | V4 CSA |
|---|---|---|
| 打分对象 | 每个历史 token | 每个压缩块（4 个 token） |
| 1M 时要扫的条目 | 约 100 万 | 约 26 万（自己算） |
| top-k | 2048 个 token | Pro 1024 / Flash 512 个块 |
| indexer 精度 | FP8 | FP4（QAT 后） |

**因果约束**：论文写 query $t$ 只看 $s<\lfloor t/m\rfloor$ 的块；官方代码用 0 起始下标写成 `s < (t+1)//m`，即只有完整结束的块可见。query 自己所在、尚未压完的块看不见。

```python
# 简化自官方 inference/model.py 的 Indexer.forward
q = wq_b(qr).unflatten(-1, (64, 128))       # qr 就是主注意力的 c^Q
rope(q[..., -64:]); q = hadamard(q); fp4_quant(q)
compressor(x)                                # indexer 自带 Compressor（head_dim=128，Hadamard + FP4）
w = weights_proj(x) * (128 ** -0.5 * 64 ** -0.5)
score = (einsum("bshd,btd->bsht", q, idx_kv).relu() * w.unsqueeze(-1)).sum(dim=2)   # 式 (16)
score += where(block >= (t + 1) // ratio, -inf, 0)                                   # 只看完整前序块
topk_idxs = score.topk(min(index_topk, n_blocks))
```

### 4.3 Shared-KV MQA 与分组输出投影（式 18–19）

$$
[q_{t,1};\dots;q_{t,n_h}]=c^Q_tW^{UQ},\qquad
o_{t,i}=\mathrm{CoreAttn}\big(q_{t,i},\ C^{\text{SprsComp}}_t,\ C^{\text{SprsComp}}_t\big)
\tag{18–19}
$$

key 和 value 是**同一个**条目。这与 MLA 的 MQA 模式形状相似（一个共享条目被所有头读），但 V4 没有要吸收的 KV 上投影：每个头的输出就是条目的加权和，512 维。

于是多头输出有 $c\,n_h$ 维，Pro 为 65536。论文的**分组输出投影**：把 $n_h$ 个头分成 $g$ 组，每组 $c\,n_h/g$ 维各投到 $d_g$ 维，拼成 $g\,d_g$ 维后再投到 $d$。按 Pro（$g=16$、$d_g=1024$）自己算：$16\times4096\times1024+16384\times7168\approx185\text{M}$ 参数，是直接投影（约 470M）的 39%。官方代码对应 `wo_a`（按组 einsum）和 `wo_b`，配置名 `o_groups`、`o_lora_rank`。

---

## 5. HCA：压得更狠，但不稀疏

HCA 与 CSA 的差别有三处：压缩率 $m'=128$；**不重叠**，只有一组 $C$、$Z$ 与偏置 $B\in\mathbb R^{m'\times c}$；**不做稀疏选择**，对全部可见压缩条目稠密注意力。

$$
C=HW^{KV},\ Z=HW^{Z},\qquad
C^{\text{Comp}}_i=\sum_{j=m'i}^{m'(i+1)-1}S_j\odot C_j,\quad S=\mathrm{Softmax}_{\text{row}}(Z_{m'i:m'(i+1)-1}+B),\qquad
o_{t,i}=\mathrm{CoreAttn}(q_{t,i},C^{\text{Comp}},C^{\text{Comp}})
\tag{20–26}
$$

HCA 同样用 shared-KV MQA 和分组输出投影。1M 时一个 HCA 层只有 $2^{20}/128=8192$ 个压缩条目（自己算），稠密看一遍也不贵。官方代码里 HCA 的“选择”是按因果规则生成的固定下标（`get_compress_topk_idxs`）。

为什么两种层交替而不是全用 CSA？论文没有消融。能确定的是成本：HCA 层的 KV cache 约为 CSA 层的 1/35（自己算：CSA 每 128 个 token 有 32 个 576 字节条目加 32 个 64 字节 indexer key，HCA 只有 1 个 576 字节条目），也没有 indexer 开销。可以把 CSA 看作细粒度的远程检索，HCA 看作便宜的全局概览，滑窗负责局部。

---

## 6. 其他细节：让压缩注意力能训、能用

论文 §2.3.3 集中交代了几处“为写清楚而略去”的技巧，并提醒以开源实现为准。

**Q 与 KV 的 RMSNorm。** 核心注意力前，对每个 query 头和唯一的 KV 头做 RMSNorm，避免 logit 爆炸。因为有它，Muon 不需要 QK-Clip（第 9 节）。

**部分 RoPE 与输出上的 $-i$ 位置 RoPE。** query 和 KV 条目只在**最后 64 维**加 RoPE。由于 KV 条目同时是 value，输出 $o_{t,i}$ 的最后 64 维会带上各条目的**绝对位置**旋转。论文对每个 $o_{t,i}$ 的最后 64 维再乘位置 $-i$ 的 RoPE：

$$
R_{-i}\sum_j s_{ij}R_{p_j}v_j=\sum_j s_{ij}R_{p_j-i}v_j
$$

于是每个条目对输出的贡献只与相对距离有关；加上注意力分数本来就只依赖相对位置，整个核心注意力对位置整体平移不变。本文代码第 4 节：所有位置平移 777，带 $-i$ 旋转的输出变化 $3.3\times10^{-16}$，不带时变化 1.52。官方代码是 `apply_rotary_emb(o[..., -rd:], freqs_cis, True)`，`True` 表示反向旋转。另一个论文没提的细节：CSA/HCA 层的 RoPE 用 `compress_rope_theta=160000` 加 YaRN（原始长度 65536、因子 16），纯滑窗层用 `rope_theta=10000`、不加 YaRN。

**滑窗分支。** 严格因果让 query 看不到自己所在块的其他 token，而最近的 token 往往最相关。CSA 和 HCA 都额外取最近 $n_{\text{win}}=128$ 个 token 的**未压缩**条目，与压缩条目**拼在一起**做同一次注意力：

```python
# 简化自官方 inference/model.py 的 Attention.forward
q = rms_norm_per_head(wq_b(q_norm(wq_a(x)))); rope(q[..., -64:])
kv = kv_norm(wkv(x)); rope(kv[..., -64:]); fp8_quant(kv[..., :-64])   # RoPE 维保留 BF16
topk_idxs = get_window_topk_idxs(128, ...)                             # 最近 128 个 token
if compress_ratio:
    comp = indexer(x, qr, ...) if compress_ratio == 4 else get_compress_topk_idxs(...)
    topk_idxs = torch.cat([topk_idxs, comp], dim=-1)                   # 滑窗 + 压缩条目
o = sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)            # sink 进分母
apply_rotary_emb(o[..., -64:], freqs_cis, inverse=True)                # 输出的 -i 位置 RoPE
x = wo_b(einsum("bsgd,grd->bsgr", o.view(b, s, g, -1), wo_a).flatten(2))   # 分组输出投影
```

**Attention Sink（式 27）。** 每个头一个可学习 logit $z'_h$，$\exp(z'_h)$ 加进分母：

$$
s_{h,i,j}=\frac{\exp(z_{h,i,j})}{\sum_k\exp(z_{h,i,k})+\exp(z'_h)}
\tag{27}
$$

权重和可以小于 1 甚至接近 0（论文引用 OpenAI 2025 即 gpt-oss，与 Xiao et al. 2024）。一个头在当前位置“没什么可看”时，可以把权重泄给 sink，而不必硬塞给无关条目。代码第 3 节：sink logit 取 2.0 时 12 个条目的权重和为 0.664，取 12.0 时只剩 0.0001。

---

## 7. 效率账：为什么 1M 上下文变便宜了

![1M 上下文成本账](../images/deepseek-v4-cost.svg)

论文 §2.3.4 列了四个来源：KV 条目 RoPE 维 BF16、其余 FP8，比纯 BF16 小近一半；indexer 内的注意力用 FP4；top-k 比 V3.2 小，改善短、中长度文本的效率；最重要的是压缩与混合注意力。

| 1M 上下文，相对 V3.2 | 单 token FLOPs | KV cache |
|---|---:|---:|
| V4-Pro | 27%（图 1：3.7× lower） | 10%（图 1：9.5× smaller） |
| V4-Flash | 10%（图 1：9.8× lower） | 7%（图 1：13.7× smaller） |

FLOPs 按等效 FP8 计。路由专家参数用 FP4；论文提到 FP4×FP8 的峰值算力在现有硬件上与 FP8×FP8 相同，未来硬件理论上可再快 1/3。相对 **BF16 GQA8、head dim 128** 的常见配置，V4 在 1M 时的 KV cache 约为其 **2%**。

### 7.1 自己算一笔账

论文没给估算公式。下面按公开配置做简化估算（自己算，代码第 1 节），假设：

- V4 主条目 448 维 FP8 + 64 维 BF16 = 576 字节；CSA indexer key 128 维 FP4 = 64 字节；每个压缩层另有 128 个滑窗条目；忽略缩放因子。
- V3.2：61 层，每 token 一个 512 维 FP8 + 64 维 BF16 的 MLA 条目（640 字节）和 128 维 FP8 indexer key。
- GQA8：每层每 token $2\times8\times128\times2=4096$ 字节，层数取对应 V4 模型。
- FLOPs = $2\times$激活参数 + 注意力。V4 每个可见条目 $4n_hc$，indexer 每块 $2\times64\times128$；V3.2 主注意力每条目 $2\times128\times(576+512)$，indexer 每 token $2\times64\times128$。

| $n=2^{20}$ | KV cache | 相对 V3.2 | 相对 GQA8 | 单 token FLOPs | 相对 V3.2 |
|---|---:|---:|---:|---:|---:|
| V3.2 | 45.75 GiB | — | — | 1156.8 G | — |
| V4-Pro | 4.83 GiB | 10.6%（论文 10%） | 2.0%（论文约 2%） | 303.5 G | 26.2%（论文 27%） |
| V4-Flash | 3.37 GiB | 7.4%（论文 7%） | 2.0%（论文约 2%） | 139.8 G | 12.1%（论文 10%） |

粗估与论文大体吻合，说明主要来源确实是“条目数变少”：

- **KV cache 的大头在 CSA 层**：Pro 的 4.83 GiB 里 30 个 CSA 层约占 97%，31 个 HCA 层合计不到 0.15 GiB。
- **V3.2 在 1M 时的 FLOPs 主要被 indexer 吃掉**：每层 indexer 约 17.2 GFLOP，主注意力约 0.57 GFLOP。V4 的 indexer 只扫 1/4，HCA 层不需要 indexer。
- **Flash 的 FLOPs 估算高出约 2 个百分点**，可能来自 FP4 indexer 的计数方式或论文没写的细节，这里不猜。

另一个能对上的数：§3.5.2 说 SWA 条目“大约是压缩 KV 的 8 倍”。按 Pro 自己算，每个 token 在 61 层各有 1 个 SWA 条目，压缩条目平均只有 $30/4+31/128\approx7.74$ 个，比值约 7.9。

---

## 8. mHC：给残差连接加上流形约束

![mHC 结构与稳定性](../images/deepseek-v4-mhc.svg)

### 8.1 标准 Hyper-Connections（式 1）

HC（Zhu et al., 2025）把残差流从 $\mathbb R^d$ 扩成 $\mathbb R^{n_{hc}\times d}$，引入输入映射 $A_l\in\mathbb R^{1\times n_{hc}}$、残差变换 $B_l\in\mathbb R^{n_{hc}\times n_{hc}}$、输出映射 $C_l\in\mathbb R^{n_{hc}\times1}$：

$$
X_{l+1}=B_lX_l+C_l\,\mathcal F_l(A_lX_l)
\tag{1}
$$

层的输入 $A_lX_l$ 仍是 $d$ 维，注意力、MoE 内部不用改；残差宽度与隐藏维度解耦，额外计算很少。普通残差是 $n_{hc}=1$、$A=B=C=1$ 的特例。

问题是论文发现 **HC 叠多层时训练经常数值不稳定**。原因不难想：$X_L$ 里有一项 $B_{L-1}\cdots B_0X_0$，无约束矩阵连乘，范数会指数增长或衰减。

### 8.2 约束到双随机矩阵（式 2、6–7）

$$
B_l\in\mathcal M:=\{M\in\mathbb R^{n\times n}\mid M\mathbf 1_n=\mathbf 1_n,\ \mathbf 1_n^TM=\mathbf 1_n^T,\ M\ge0\}
\tag{2}
$$

论文给出两条理由：**谱范数 $\|B_l\|_2\le1$**，残差变换不扩张，前向、反向都更稳；**$\mathcal M$ 对乘法封闭**，叠多少层都仍是双随机矩阵。

为什么谱范数不超过 1（自己补）：每行每列非负且和为 1，所以 $\|M\|_1=\|M\|_\infty=1$，而 $\|M\|_2\le\sqrt{\|M\|_1\|M\|_\infty}=1$；又 $M\mathbf 1=\mathbf 1$，等号成立。也可以用 Birkhoff 定理：双随机矩阵是置换矩阵的凸组合。

输入、输出映射用 Sigmoid 约束为非负有界，避免信号抵消：$A_l=\sigma(\tilde A_l)$，$C_l=2\sigma(\tilde C_l)$。$C_l\in(0,2)$，输出既可缩小也可放大到普通残差的两倍。

### 8.3 动态参数化与 Sinkhorn-Knopp（式 3–5、8）

先把 $X_l$ 展平归一化：$\hat X_l=\mathrm{RMSNorm}(\mathrm{vec}(X_l))\in\mathbb R^{1\times n_{hc}d}$，再生成“动态 + 静态”的原始参数：

$$
\tilde A_l=\alpha^{\text{pre}}_l(\hat X_lW^{\text{pre}}_l)+S^{\text{pre}}_l,\quad
\tilde B_l=\alpha^{\text{res}}_l\mathrm{Mat}(\hat X_lW^{\text{res}}_l)+S^{\text{res}}_l,\quad
\tilde C_l=\alpha^{\text{post}}_l(\hat X_lW^{\text{post}}_l)^T+S^{\text{post}}_l
\tag{3–5}
$$

$S$ 是静态偏置，$\alpha$ 是初始化为小值的门控，所以初始时 mHC 近似由静态偏置决定。三个动态部分的输出维度合计 $(2+n_{hc})n_{hc}=24$，这就是 §3.3 说的“mHC 里有一个输出维度只有 24 的矩阵乘”。

$\tilde B_l$ 取指数后交替做列、行归一化：

$$
M^{(0)}=\exp(\tilde B_l),\qquad M^{(t)}=\mathcal T_r\big(\mathcal T_c(M^{(t-1)})\big),\qquad B_l=M^{(t_{\max})},\ t_{\max}=20
\tag{8}
$$

本文代码第 5 节：标准差 1 的随机 $\tilde B$ 迭代 20 次，行列和误差约 $1.6\times10^{-7}$，谱范数为 1；60 个这样的矩阵连乘仍双随机、谱范数为 1。对照组 60 个 $I+0.35\cdot$噪声的无约束矩阵连乘，谱范数到 $3\times10^4$（示意）。顺带一个观察（自己算）：随机双随机矩阵的深层乘积每个元素都趋近 $1/4$，即把 4 路残差流混成均匀平均；真实模型的 $B_l$ 由输入决定，是否会走到这一步论文没有讨论。

### 8.4 官方代码与代价

```python
# 简化自官方 inference/model.py 的 Block
def hc_pre(x, hc_fn, hc_scale, hc_base):               # x: [b, s, 4, d]
    xf = x.flatten(2).float()
    mixes = F.linear(xf, hc_fn) * rsqrt(mean(xf**2) + eps)          # 24 维动态部分
    pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, 20, eps)
    return sum(pre.unsqueeze(-1) * x, dim=2), post, comb           # A_l X_l

def hc_post(f_out, residual, post, comb):
    return post.unsqueeze(-1) * f_out.unsqueeze(-2) \
         + sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)  # C_l F + B_l X_l
# 每个 Block 两次：注意力一次、MoE 一次
```

`hc_scale` 的 3 个数对应三个 $\alpha$，`hc_base` 对应静态偏置。embedding 后把隐藏状态复制 4 份进入残差流，最后由 `hc_head` 用 sigmoid 权重合成 1 路送进输出头。

mHC 增加了激活显存和流水线通信量。论文用融合 kernel、选择性重计算、调整 DualPipe 1F1B 重叠三招，把墙钟开销控制在重叠后 1F1B 流水线阶段的 **6.7%**（§3.4.2）。

---

## 9. Muon：大部分参数换掉 AdamW

embedding、预测头、mHC 的静态偏置与门控、所有 RMSNorm 权重用 AdamW，其余用 Muon，理由是收敛更快、更稳。超参数（两个模型相同）：AdamW $\beta_1=0.9$、$\beta_2=0.95$、$\varepsilon=10^{-20}$、weight decay 0.1；Muon momentum 0.95、weight decay 0.1、更新矩阵 RMS 重标到 0.18。

**算法 1**，对每个逻辑上独立的 $W\in\mathbb R^{n\times m}$：

```text
G_t  = ∇_W L_t(W_{t-1})
M_t  = μ M_{t-1} + G_t
O'_t = HybridNewtonSchulz(μ M_t + G_t)       # Nesterov + 正交化
O_t  = O'_t · sqrt(max(n, m)) · γ            # 更新 RMS 重标到 γ
W_t  = W_{t-1} · (1 − ηλ) − η O_t
```

Newton-Schulz 把 $M=U\Sigma V^T$ 近似正交化成 $UV^T$：先 $M_0=M/\|M\|_F$，再迭代

$$
M_k=aM_{k-1}+b(M_{k-1}M_{k-1}^T)M_{k-1}+c(M_{k-1}M_{k-1}^T)^2M_{k-1}
\tag{28}
$$

对奇异值来说每步是 $f(\sigma)=a\sigma+b\sigma^3+c\sigma^5$。前 8 步 $(3.4445,-4.7750,2.0315)$ 在 0 附近斜率大，迅速放大小奇异值，但不收敛到 1，只在 1 附近来回摆；后 2 步 $(2,-1.5,0.5)$ 满足 $f(1)=1$、$f'(1)=2-4.5+2.5=0$，1 是超吸引不动点，误差每步近似平方减小。代码第 6 节（$8\times16$ 随机矩阵）：

```text
step  0: singular values in [0.1677, 0.5352]
step  8: singular values in [0.6831, 1.1341]
step 10: singular values in [1.0000, 1.0005]
10 fast steps only:  [0.6819, 1.1344] (does not settle at 1)
```

**RMS 重标**：奇异值全为 1 的 $n\times m$ 矩阵 RMS 是 $1/\sqrt{\max(n,m)}$，乘 $\sqrt{\max(n,m)}\gamma$ 后正好是 $\gamma=0.18$，于是可以复用 AdamW 的学习率（沿用 Liu et al., 2025）。

**不用 QK-Clip。** QK-Clip（论文引用为 Liu et al., 2025）是 Muon 训练中抑制注意力 logit 爆炸的技巧。V4 的 Q 与 KV 条目都做了 RMSNorm，论文明确说不采用 QK-Clip。

**与 ZeRO 的冲突**（§3.4.1）：Muon 需要完整梯度矩阵。稠密参数限制 ZeRO 规模，用背包算法把整矩阵分配到各 rank（每 rank 不超过 5 个矩阵时填充开销通常 < 10%）；MoE 参数按专家独立优化，展平后均分且不切开任何矩阵。论文还观察到 Newton-Schulz 用 BF16 矩阵乘也稳定，于是把 MoE 梯度随机舍入到 BF16 同步，通信量减半，并改用“all-to-all + 本地 FP32 求和”避免低精度累积误差。

---

## 10. MoE 的小改动

1. **亲和度激活 Sigmoid → Sqrt(Softplus)。** 官方代码 `F.softplus(scores).sqrt()`。它没有上界（大输入近似 $\sqrt x$），在 0 处为 $\sqrt{\ln2}\approx0.833$；选出的专家权重按其分数归一化再乘 `route_scale`。论文没解释为什么换。负载均衡仍是无辅助损失策略（偏置只影响选择不影响权重，偏置更新速度 0.001），加一个权重 0.0001 的轻微序列级均衡损失。
2. **去掉路由目标节点数限制。** V3 为控制跨节点通信限制了每个 token 的目标节点数；V4 去掉这条约束，靠重新设计的并行策略维持效率。
3. **前几层稠密 FFN 换成 Hash 路由 MoE**（Roller et al., 2021）：目标专家由 token ID 的预定义哈希决定。官方代码是一张 `tid2eid[vocab, 6]` 查表，用于前 3 层；同一 token ID 无论上下文都去同样的专家，专家参数照常训练。

```python
# 简化自官方 inference/model.py 的 Gate.forward
scores = F.softplus(linear(x, weight)).sqrt(); original = scores
if not hash_layer: scores = scores + bias                 # 偏置只影响 top-k 选择
indices = tid2eid[input_ids] if hash_layer else scores.topk(6)[1]
weights = original.gather(1, indices)
weights = weights / weights.sum(-1, keepdim=True) * route_scale
```

MTP 与 V3 相同，深度 1；MTP 损失权重大部分时间 0.3，学习率衰减开始后降为 0.1。

---

## 11. 训练稳定性：两个“有效但原理未明”的技巧

论文 §4.2.3 坦白训练中遇到了明显的不稳定：回滚能暂时恢复，但挡不住 loss spike 复发。经验上 spike 总与 MoE 层的离群值有关，而路由机制似乎会放大离群值。于是从两个方向入手。

**Anticipatory Routing。** 把骨干和路由的同步更新解耦：第 $t$ 步用 $\theta_t$ 算特征，用 $\theta_{t-\Delta t}$ 算路由下标。为避免加载两次参数，在第 $t-\Delta t$ 步就提前取来第 $t$ 步的数据，预先算好路由并缓存，因此得名。预计算只需一次前向，配合流水线与 EP 通信重叠，额外墙钟约 **20%**；再加上自动检测——只在出现 loss spike 时短暂回滚并开启，过一段时间切回标准训练——整体开销可以忽略，也不影响效果。

**SwiGLU Clamping。** 两个模型整个训练中，SwiGLU 的 linear 分量钳到 $[-10,10]$、gate 上界 10（引用 OpenAI 2025，即 gpt-oss）。论文说它能消除离群值、不损性能。官方代码 `Expert.forward`：`up = clamp(up, -10, 10); gate = clamp(gate, max=10)`。代码第 7 节：gate、up 取 $\pm10^4$，输出仍被限制在 $\mathrm{silu}(10)\times10\approx99.995$ 以内。

论文明确说这两个技巧的理论机制**仍是开放问题**，公开是为了让社区研究。

---

## 12. 基础设施：挑几处重点

### 12.1 细粒度 EP 与 $C/B\le6144$

一个 MoE 层可拆成 Dispatch、Linear-1、Linear-2、Combine 四段。profiling 显示单层里通信总时间少于计算，所以融合进同一流水线后瓶颈仍在计算。V4 把专家切成若干 **wave**，一个 wave 通信完就开算，稳态下“当前 wave 计算、下一 wave 传输、已完成专家回传”同时进行。图 5 按 Flash 配置给出理论加速：Comet 式重叠 1.42×，V4 方案 1.92×。实测（NVIDIA GPU 与华为昇腾 NPU）一般推理 **1.50–1.73×**，RL rollout 等延迟敏感场景最高 **1.96×**。CUDA 实现以 **MegaMoE** 名义并入 DeepGEMM 开源。

通信能完全隐藏的条件是 $C/B\le V_{\text{comp}}/V_{\text{comm}}$。对 V4-Pro 每个 token–专家对，计算是 SwiGLU 的 gate、up、down 三个投影共 $6hd$ FLOPs，通信是 FP8 dispatch $h$ 字节 + BF16 combine $2h$ 字节：

$$
\frac CB\le\frac{6hd}{3h}=2d=6144\ \text{FLOPs/Byte}
$$

$d=3072$ 是 Pro 的专家中间维（Flash 按同样算法是 4096，自己算）。即每 1 GBps 带宽可以隐藏 6.1 TFLOP/s 算力的通信。论文据此建议硬件瞄准这个平衡点而不是无条件堆带宽，另外建议留足功耗余量、提供低延迟跨 GPU 信号、用不含指数和除法的激活替代 SwiGLU。

### 12.2 Batch invariance 与确定性

目标是让预训练、后训练、推理逐位对齐。batch invariance 要求任一 token 的输出与其在 batch 中的位置无关；注意力因此不能用 split-KV，V4 用双 kernel（一个 SM 算整条序列 + 多 SM 处理最后不满的 wave，且累加顺序相同），矩阵乘换成 DeepGEMM 并在多数场景放弃 split-k。确定性方面：稀疏注意力反向不用 atomicAdd，改为每 SM 独立缓冲再确定性求和；MoE 反向预处理 token 顺序；mHC 那个输出维度 24 的小矩阵乘分开输出再确定性归约。kernel 用 TileLang 开发，Host Codegen 把每次调用的 CPU 侧开销从几十到几百微秒降到 1 微秒以内。

### 12.3 两阶段上下文并行

压缩注意力让常规 CP 遇到两个麻烦：各序列尾部不足 $m$ 的 token 被丢弃，各 rank 压缩长度不一；压缩需要的 $m$ 个连续条目可能跨 rank。V4 先让 rank $i$ 把最后 $m$ 个未压缩条目发给 rank $i+1$，后者压出固定长度 $s/m+1$ 的结果（含填充）；再 all-gather，并用融合的 select-and-pad 算子重组为总长 $\text{cp\_size}\cdot s/m$ 的序列，填充放在末尾。

### 12.4 异构 KV cache 与磁盘缓存

混合注意力违背了 PagedAttention 的假设：各层 KV 大小不同，SWA 有自己的命中与淘汰策略，压缩分支还要缓冲未凑满一块的 token。V4 的 KV cache 分两部分（图 6）：

- **State cache**：每个请求一个固定大小的块，存最近 $n_{\text{win}}$ 个 SWA 条目和 CSA/HCA 未压缩的尾部状态；论文把它看作状态空间模型的状态。
- **经典 KV cache**：每块覆盖 $\mathrm{lcm}(m,m')=128$ 个原始 token，即 32 个 CSA 条目、1 个 HCA 条目（自己算）。

**磁盘 KV cache** 用于共享前缀复用：CSA/HCA 压缩条目全部存盘，命中时读到最后一个完整压缩块，尾部重算。SWA 条目约是压缩条目的 8 倍，所以有三种策略：**Full SWA Caching**（全存，零重算，但写多读少不适合 SSD）、**Periodic Checkpointing**（每 $p$ 个 token 存一次最后 $n_{\text{win}}$ 个，$p$ 可调）、**Zero SWA Caching**（不存，借助已缓存的压缩条目重算最后 $n_{\text{win}}\cdot L$ 个 token——因为每层 SWA 条目只依赖上一层最近 $n_{\text{win}}$ 个 token）。

---

## 13. 预训练设置与 Base 结果

**数据**：在 V3 数据之上过滤批量自动生成与模板化网页；数学和代码仍是核心，mid-training 加入 agentic 数据；更大的多语言语料；特别重视科学论文、技术报告等长文档；总计超过 32T token。

| 项 | V4-Flash | V4-Pro |
|---|---|---|
| 训练 token | 32T | 33T |
| 最大 batch | 75.5M token | 94.4M token |
| 学习率 | 前 2000 步预热，2.7e-4，结尾余弦衰减到 2.7e-5 | 峰值 2.0e-4，结尾 2.0e-5 |
| 序列长度 | 4K → 16K → 64K → 1M | 同左 |
| 稀疏注意力 | 前 1T token 稠密预热；64K 时引入稀疏，先短暂预热 indexer | 稠密阶段更长，引入方式相同 |

“先稠密、再稀疏，并先单独预热 indexer”与 V3.2 的两阶段思路一致，只是放在了从头预训练的过程里。

**表 1 节选**（同一内部框架评测，差距 ≤ 0.3 视为同一水平）：

| 基准 | V3.2-Base | V4-Flash-Base | V4-Pro-Base |
|---|---:|---:|---:|
| 激活 / 总参数 | 37B / 671B | 13B / 284B | 49B / 1.6T |
| MMLU | 87.8 | 88.7 | 90.1 |
| MMLU-Pro | 65.5 | 68.3 | 73.5 |
| Simple-QA verified | 28.3 | 30.1 | 55.2 |
| FACTS Parametric | 27.1 | 33.9 | 62.6 |
| BBH | 87.6 | 86.9 | 87.5 |
| HumanEval | 62.8 | 69.5 | 76.8 |
| BigCodeBench | 63.9 | 56.8 | 59.2 |
| MATH | 60.5 | 57.4 | 64.5 |
| LongBench-V2 | 40.2 | 44.7 | 51.5 |

Flash-Base 用不到 V3.2-Base 一半的总参数、约三分之一的激活参数，在多数基准上更好，知识与长上下文尤其明显；Pro-Base 的知识类提升最大（Simple-QA verified 28.3 → 55.2）。但不是全面领先：BigCodeBench 上 V3.2-Base 最高，Flash-Base 的 MATH 低于 V3.2-Base。

---

## 14. 后训练：专家 + 多教师 OPD

![后训练流程](../images/deepseek-v4-post-training.svg)

论文说后训练“大体沿用 V3.2”，关键替换只有一处：**混合 RL 阶段整个换成 On-Policy Distillation**。

### 14.1 专家、推理强度与 GRM

每个领域（数学、代码、Agent、指令遵循等）单独训一个专家：先 SFT，再用 GRPO 做 RL，超参数与前作接近。为了得到不同推理强度，**在不同 RL 配置下训练不同专家**，每种模式用不同的长度惩罚和上下文窗口：

| 模式 | 特点 | 格式 |
|---|---|---|
| Non-think | 快、直觉式 | `</think>` 后直接给总结 |
| Think High | 有意识的逻辑分析，慢但更准 | `<think>` 思考 `</think>` 总结 |
| Think Max | 把推理推到极限 | system prompt 开头注入特殊指令 + 思考 + 总结 |

Think Max 注入的指令（表 3）要求“推理强度绝对最大、不许走捷径”，彻底分解问题、压力测试所有路径与边界情况，并写出完整思考过程。

难验证任务不再用标量奖励模型，而是准备带 rubric 的 RL 数据、用**生成式奖励模型（GRM）**评判；而且**对 GRM 本身也做 RL**——actor 本身就充当 GRM，评判与生成能力一起优化，论文称只需少量多样的人工标注。

### 14.2 工具调用、思考保留与 Quick Instruction

- **DSML 格式**（表 4）：用特殊 token `|DSML|` 加 XML 写工具调用，论文说能缓解转义失败、减少调用错误。
- **思考保留**（图 7）：V3.2 新 user 消息一到就丢弃历史思考。V4 借助 1M 上下文，**工具调用场景保留全部推理，包括跨 user 消息边界**；普通对话仍在新 user 消息到来时丢弃。用 user 消息模拟工具交互的框架（如 Terminus）仍建议用 non-think。
- **Quick Instruction**（表 5）：搜索判断、意图识别等辅助任务通常交给另一个小模型，要重新 prefill。V4 在输入后直接追加特殊 token（`<|action|>`、`<|title|>`、`<|query|>`、`<|authority|>`、`<|domain|>`、`<|extracted_url|>`/`<|read_url|>`），复用已有 KV cache，部分任务可并行，降低首 token 延迟。

### 14.3 多教师 On-Policy Distillation（式 29）

$$
\mathcal L_{\text{OPD}}(\theta)=\sum_{i=1}^Nw_i\cdot D_{\mathrm{KL}}\big(\pi_\theta\,\|\,\pi_{E_i}\big)
\tag{29}
$$

- **反向 KL**，期望在学生分布下取，训练轨迹必须**从学生采样**，这就是 on-policy。
- **$w_i$** 一般按专家的相对重要性设定；论文的说法是学生会在当前语境下有选择地向相关专家学习（数学题对齐数学专家，编程题对齐代码专家）。
- 通过 logit 层面的对齐把分开的专家权重合进一套参数，论文认为避开了权重合并与混合 RL 常见的性能下降。实际用了**十多个教师**。

**反向 KL 的 mode-seeking。** $\sum_y\pi_\theta(y)\log\frac{\pi_\theta(y)}{\pi_E(y)}$ 在 $\pi_E(y)\approx0$ 而 $\pi_\theta(y)>0$ 处惩罚极大，学生宁可集中在教师的某一个峰上。代码第 8 节：教师在 21 个 token 上双峰（峰在 6 和 14），学生只能单峰；反向 KL 最优解落在一个峰上（均值 6、标准差 1），正向 KL 最优解跨在两峰中间（均值 10、标准差 4.25）。对蒸馏来说，学生不会在两种答法之间“和稀泥”。另一个性质（自己推）：若学生分布不受限且 $\sum_iw_i=1$，式 (29) 的最优解是加权几何平均 $\pi^*\propto\prod_i\pi_{E_i}^{w_i}$，代码用梯度下降验证了这一点。

**全词表 logit。** 以往做法把全词表 KL 简化成单 token 估计，把 $\mathrm{sg}\big[\log\frac{\pi_{E_i}(y_t|x,y_{<t})}{\pi_\theta(y_t|x,y_{<t})}\big]$ 当作每 token 的优势复用 RL 框架，省资源但梯度方差大、训练不稳。V4 按全词表 logit 计算反向 KL。代码里的玩具例子：全词表 KL 是确定值 0.3926，单样本估计均值相同、方差 0.7943。工程上（§5.2.2），教师权重放在集中式存储按需加载；只缓存教师最后一层隐藏状态，训练时再过预测头重建 logits，避免物化 $|V|>100\text{k}$ 的 logits；按教师排序样本，显存里最多一个教师头；KL 用 TileLang kernel 计算。

### 14.4 FP4 QAT 与其他基础设施

**FP4 QAT**（§5.2.1）对两处做 MXFP4 量化感知训练：MoE 专家权重，以及 CSA indexer 的 QK 路径（QK 激活全程以 FP4 缓存、加载、相乘）。index score 再从 FP32 量化到 BF16，top-k 选择器加速 2×，KV 条目召回率保持 99.7%。推理与 RL rollout 直接用原生 FP4 权重。

**FP4→FP8 为什么能无损反量化。** FP32 主权重先量化成 FP4，再反量化成 FP8 参与计算。E4M3 比 E2M1 多 2 个指数位；只要一个 128×128 的 FP8 块内各 1×32 FP4 子块的缩放因子之比不超过某个阈值，细粒度缩放就能被 FP8 的指数完全吸收。论文说当前权重经验上满足，于是 QAT 能完全复用现有 FP8 训练框架，梯度直接传回 FP32 主权重（相当于 STE）。论文没给阈值；代码第 9 节枚举全部 E4M3 数推出它是 $2^{14}$（自己算：最大子块放在 $2^6$ 倍以满足 $6\times2^6\le448$，最小非零 FP4 值 0.5 乘到 $2^{-8}$ 倍时为 $2^{-9}$，正好是 E4M3 最小的次正规数）。

**可抢占 rollout**（§5.2.3）：每个请求维护逐 token 的 Write-Ahead Log，被抢占时保存 KV cache，恢复后续写；硬件故障时用 WAL 重新 prefill。论文强调**从头重新生成在数学上是错的**：短回答更容易在中断前完成，会引入偏向短序列的长度偏差。另有百万 token RL 的数据格式拆分，以及 Rust 写的 DSec 沙箱平台（单集群数十万并发沙箱，统一 Function Call、Container、microVM、fullVM 四种底座）。

---

## 15. 结果

![主要结果](../images/deepseek-v4-results.svg)

评测设置：温度 1.0；Non-think / High / Max 上下文 8K / 128K / 384K。代码 Agent 用内部框架，只给 bash 和文件编辑两个工具，最多 500 步、512K 上下文；BrowseComp 沿用 V3.2 的 discard-all。Codeforces 是内部基准：2025 年 5–11 月 14 场 Div.1 共 114 题，每题 32 个候选中随机抽 10 个按序提交，换算成期望 rating。

### 15.1 表 6 节选（其他模型分数均为论文报告）

| 基准 | Opus-4.6 Max | GPT-5.4 xHigh | Gemini-3.1-Pro High | K2.6 Thinking | GLM-5.1 Thinking | **DS-V4-Pro Max** |
|---|---:|---:|---:|---:|---:|---:|
| MMLU-Pro | 89.1 | 87.5 | 91.0 | 87.1 | 86.0 | 87.5 |
| SimpleQA-Verified | 46.2 | 45.3 | 75.6 | 36.9 | 38.1 | 57.9 |
| GPQA Diamond | 91.3 | 93.0 | 94.3 | 90.5 | 86.2 | 90.1 |
| HLE | 40.0 | 39.8 | 44.4 | 36.4 | 34.7 | 37.7 |
| LiveCodeBench | 88.8 | - | 91.7 | 89.6 | - | 93.5 |
| Codeforces（Rating） | - | 3168 | 3052 | - | - | 3206 |
| HMMT 2026 Feb | 96.2 | 97.7 | 94.7 | 92.7 | 89.4 | 95.2 |
| Apex Shortlist | 85.9 | 78.1 | 89.1 | 75.5 | 72.4 | 90.2 |
| MRCR 1M（MMR） | 92.9 | - | 76.3 | - | - | 83.5 |
| CorpusQA 1M | 71.7 | - | 53.8 | - | - | 62.0 |
| Terminal Bench 2.0 | 65.4 | 75.1 | 68.5 | 66.7 | 63.5 | 67.9 |
| SWE Verified | 80.8 | - | 80.6 | 80.2 | - | 80.6 |
| BrowseComp | 83.7 | 82.7 | 85.9 | 83.2 | 79.3 | 83.4 |
| HLE w/ tools | 53.1 | 52.0 | 51.6 | 54.0 | 50.4 | 48.2 |
| MCPAtlas Public | 73.8 | 67.2 | 69.2 | 66.6 | 71.8 | 73.6 |
| Toolathlon | 47.2 | 54.6 | 48.8 | 50.0 | 40.7 | 51.8 |

空格：K2.6、GLM-5.1 的 API 太忙没有返回；1M 任务没测 GPT-5.4，因为其 API 对大部分请求无响应。Terminal Bench 2.0 用原始数据集，在 Verified 子集上 V4-Pro 约 72.0。

- **知识**：SimpleQA-Verified 比表中最好的开源模型高约 20 个点，但明显低于 Gemini-3.1-Pro。
- **推理**：LiveCodeBench、Codeforces、Apex Shortlist 表中最高；HLE、GPQA 低于三家闭源，论文据此判断推理约落后前沿 3–6 个月。Codeforces 3206 在人类选手中排第 23。
- **长上下文**：MRCR 1M、CorpusQA 1M 都高于 Gemini-3.1-Pro，MRCR 低于 Opus-4.6。
- **Agent**：与 K2.6、GLM-5.1 相当，略低于闭源前沿；在工具种类多的 MCPAtlas、Toolathlon 上表现较好。

### 15.2 表 7 节选：模式与尺寸

| 基准 | Flash Non-Think | Flash High | Flash Max | Pro Non-Think | Pro High | Pro Max |
|---|---:|---:|---:|---:|---:|---:|
| SimpleQA-Verified | 23.1 | 28.9 | 34.1 | 45.0 | 46.2 | 57.9 |
| HLE | 8.1 | 29.4 | 34.8 | 7.7 | 34.5 | 37.7 |
| Codeforces | - | 2816 | 3052 | - | 2919 | 3206 |
| HMMT 2026 Feb | 40.8 | 91.9 | 94.8 | 31.7 | 94.0 | 95.2 |
| Apex Shortlist | 9.3 | 72.1 | 85.7 | 9.2 | 85.5 | 90.2 |
| MRCR 1M | 37.5 | 76.9 | 78.7 | 44.7 | 83.3 | 83.5 |
| Terminal Bench 2.0 | 49.1 | 56.6 | 56.9 | 59.1 | 63.3 | 67.9 |
| SWE Verified | 73.7 | 78.6 | 79.0 | 73.6 | 79.4 | 80.6 |
| BrowseComp | - | 53.5 | 73.2 | - | 80.4 | 83.4 |

知识看参数（SimpleQA 上 Flash 与 Pro 差距大），推理看思考预算（Flash-Max 的 Codeforces 3052、HMMT 94.8 已接近 Pro-Max）。Non-think 与 Think 的差距在推理上极大（Apex Shortlist 9.2 → 90.2），在 SWE Verified 上很小。Flash 在复杂 Agent 任务上明显落后 Pro，Terminal Bench 2.0 尤其明显。

### 15.3 形式化数学、MRCR 曲线与真实任务

**图 8**：Putnam-200 Pass@8（最少工具、有限采样）上 Seed-1.5-Prover 26.50、Gemini-3-Pro 26.50、Seed-2.0-Pro 35.50、**V4-Flash-Max 81.00**；Putnam-2025（形式化与非形式化混合、大量计算）上 Aristotle 100/120、Seed-1.5-Prover 110/120、Axiom 120/120、**DeepSeek-V4 120/120**。形式化评测在 Lean v4.28.0-rc1 上以 agentic 方式进行，最多 500 次工具调用，只有严格的 Comparator 验证器通过才算对。

**图 9**（MRCR 8-needle，8K–1024K）：论文说 128K 以内检索非常稳定，超过 128K 可见下降，但 1M 时仍强于其他模型。图中读数：128K 以内在 0.82–0.94 之间，256K 以后逐步下降，最低读数约 0.49（两条曲线与各数值的对应以原图为准）。这组数值比表 6/7 的 “MRCR 1M” 低不少，口径不同，论文没有说明差别，不要混用。

**真实任务**（§5.4，均为论文报告）：

| 场景 | 结果 |
|---|---|
| 中文功能写作，vs Gemini-3.1-Pro | 胜率 62.7% vs 34.1% |
| 中文创意写作，vs Gemini-3.1-Pro | 指令遵循胜率 60.0%，写作质量胜率 77.5% |
| 复杂指令 / 多轮写作，vs Claude Opus 4.5 | 45.9% vs 52.0%，Opus 4.5 占优 |
| 搜索问答，vs V3.2 | 28.1% vs 10.4%，平局 61.5% |
| 白领任务（30 个任务、13 个行业），V4-Pro-Max vs Opus-4.6-Max | 胜 53%、平 10%、负 37%，不败率 63% |
| 内部研发编码（30 个任务）通过率 | Haiku 4.5 13、Sonnet 4.5 47、**V4-Pro-Max 67**、Opus 4.5 70、Opus 4.5 Thinking 73、Opus 4.6 Thinking 80 |

内部开发者调查（N=85）中，52% 认为 V4-Pro 可作为默认主力编码模型，39% 倾向于是，不到 9% 说否；反馈的问题有低级错误、误解含糊提示、偶尔想得过多。

---

## 16. 论文自述的局限

1. **架构复杂**：为降低风险保留了许多初步验证过的组件和技巧；未来要做更系统的研究，精简到最本质的设计。
2. **稳定技巧原理不明**：Anticipatory Routing 与 SwiGLU Clamping 有效，但底层原理理解不足。
3. **能力差距**：知识落后 Gemini-3.1-Pro；推理约落后前沿闭源 3–6 个月；Agent 与闭源有差距，Flash 在复杂任务上落后 Pro。
4. **未来方向**：新维度上的稀疏性（如更稀疏的 embedding）、低延迟架构、长程多轮 Agent、多模态、更好的数据构建。

从读者角度补充：**消融很少**（交替比例、重叠压缩、$m$ 与 $m'$、top-k、sink、$-i$ RoPE 都没有单独消融，mHC 和 Muon 的收益主要引用原论文）；**preview 版**，数字以后可能变；**多数对比为自报**，部分基准是内部框架或内部数据。

---

## 17. 零依赖代码：验证 V4 的关键不变量

本文附带 [deepseek_v4_minimal.py](../code/deepseek_v4_minimal.py)，只用 Python 标准库，一秒内跑完：

```bash
python3 papers/to-2026/code/deepseek_v4_minimal.py
```

输出（节选；完整输出共 9 节，每节都有 `assert`）：

```text
1. Layer layout and 1M-context cost ledger (simplified, own estimate)
  V4-Pro   layers 61: CSA 30, HCA 31, pure SWA 0
  V4-Flash layers 43: CSA 21, HCA 20, pure SWA 2
  V3.2     KV cache @1M:  45.75 GiB, FLOPs/token:  1156.8 G
  V4-Pro   KV cache @1M:   4.83 GiB (10.6% of V3.2, paper 10%; 2.0% of BF16 GQA8, paper ~2%)
  V4-Pro   FLOPs/token:   303.5 G (26.2% of V3.2, paper 27%)
  V4-Flash KV cache @1M:   3.37 GiB ( 7.4% of V3.2, paper 7%; 2.0% of BF16 GQA8, paper ~2%)
  V4-Flash FLOPs/token:   139.8 G (12.1% of V3.2, paper 10%)
  ...
2. CSA overlapped compression (m = 4) and HCA (m' = 16 in this toy)
  n = 18 tokens -> 4 CSA entries (n // m), 2 tail tokens wait in state
  block 0: weight on previous block = 0.0 (padded with -inf)
  ...
3. Lightning indexer + top-k + sliding window + attention sink
  query t = 50: visible compressed blocks 0..11 (tokens 0..47); top-4 = [1, 2, 5, 11]
  attention mass on 8+4 entries: sink -inf 1.000, sink 2.0 0.664, sink 12.0 0.0001
4. Partial RoPE + output rotated by -i -> relative positions only
  shift all positions by 777: output change with -i rotation 3.3e-16, without 1.52
5. mHC: Sinkhorn-Knopp -> doubly stochastic residual mapping (n_hc = 4)
  product of 60 layers: |sum - 1| = 1.3e-10, spectral norm = 1.000000, min entry = 0.250
  unconstrained HC (I + 0.35*noise, illustrative): 60-layer norm = 3.12e+04
6. Muon: hybrid Newton-Schulz (8 fast steps + 2 stabilising steps)
  step 10: singular values in [1.0000, 1.0005]
...（第 7–9 节的输出在第 10、11、14 节正文中引用）

All checks passed (全部自检通过)
```

| 节 | 函数（行号） | 断言什么 |
|---|---|---|
| 1 成本账 | `V4Config`（107）、`v4_kv_bytes`（137）、`v32_kv_bytes`（156）、`v4_flops`（166）、`v32_flops`（187） | 层数统计与 config 一致；KV 相对 GQA8 约 2%；相对 V3.2 的 KV 比与论文差 ≤ 2 个百分点；SWA/压缩条目比约 8 |
| 2 压缩 | `compress_csa`（205）、`compress_hca`（237） | 条目数 $n//m$；首块“前一块”权重为 0；每通道 $a$、$b$ 权重和为 1；压缩值落在来源的最小最大值之间 |
| 3 选择与 sink | `index_scores`（255）、`visible_blocks`（260）、`attend_with_sink`（266） | top-k 只来自完整前序块；未完成块落在滑窗内；sink 让权重和 < 1 |
| 4 RoPE | `rope`（283）、`shared_kv_attention`（295） | 位置整体平移后输出不变；去掉 $-i$ 旋转则改变 |
| 5 mHC | `sinkhorn`（311）、`spectral_norm`（65） | 行列和 ≈ 1、谱范数 = 1、60 层乘积仍成立；无约束乘积范数 > 100 |
| 6 Muon | `ns_step`（338）、`hybrid_newton_schulz`（350）、`sym_eigvals`（76） | 8 步后仍偏离 1，10 步后偏离 < 0.01；更新 RMS = 0.18 |
| 7 MoE | `sqrt_softplus`（366）、`clamped_swiglu`（370） | $\sqrt{\ln 2}$；Hash 路由与上下文无关；钳位后输出有界 |
| 8 OPD | `kl`（382）、`discrete_gauss`（386） | 反向 KL 落在一个峰上、正向 KL 跨在中间；加权反向 KL 的解是几何平均 |
| 9 FP4 | `e4m3_values`（397）、`max_absorbable_scale_gap`（411） | 可吸收的缩放差为 $2^{14}$，$2^{15}$ 时不再精确 |

**它不是生产实现**：没有真实的 FP8/FP4 量化、Hadamard 旋转、YaRN、多头与分组输出投影、MoE 前向与 EP 通信、decode 阶段的增量压缩状态，也没有反向传播（除 OPD 玩具梯度）。成本账忽略了缩放因子和 kernel 效率，只是按公开配置的粗估。它验证的是公式与数据流。

---

## 18. 常见误解与纠正

### 误解 1：“V4 是在 V3.2 上继续训练的”
不是。注意力、残差、优化器都换了，两个模型从头预训练 32T / 33T token。

### 误解 2：“CSA 就是 DSA 换了个名字”
CSA = 先在序列维压缩 4 倍，再在压缩条目上做 DSA 式 top-k。indexer 打分的对象是压缩块，不是 token。

### 误解 3：“重叠压缩让序列长度变成 2/m”
每个条目来自 $2m$ 个来源，但相邻条目共享一半，条目总数仍是 $n/m$。

### 误解 4：“压缩就是把 4 个 token 平均”
是逐通道 softmax 加权，权重来自 $Z=HW^Z$ 加位置偏置；只有所有 logit 相等时才退化成平均。

### 误解 5：“HCA 也用 indexer 选 top-k”
不用。压缩 128 倍后条目很少，直接稠密注意力。

### 误解 6：“query 能看到自己所在压缩块里的 token”
看不到压缩形式的当前块；块内的局部信息靠 128 token 滑窗补。

### 误解 7：“V4 的 KV 是多头的”
只有一个 KV 头，每个条目同时当 key 和 value，所有 query 头共享同一组被选条目。

### 误解 8：“attention sink 是一个真实 token”
是每个头一个可学习标量 logit，只进 softmax 分母，不对应任何 value。

### 误解 9：“输出上的 $-i$ RoPE 是多余的”
value 也带 RoPE，不反向旋转的话输出会携带各条目的绝对位置。

### 误解 10：“KV cache 是 V3.2 的 10%，所以每层都省 10 倍”
节省很不均匀：HCA 层几乎不占缓存，CSA 层仍有 $n/4$ 个条目，是缓存的大头。

### 误解 11：“mHC 就是把残差复制 4 份”
复制只是起点。层间由输入相关的 $4\times4$ 双随机矩阵混合，层输入是 4 路的 sigmoid 加权和，输出按 $2\sigma(\cdot)$ 写回 4 路。

### 误解 12：“Muon 用在所有参数上”
embedding、预测头、RMSNorm、mHC 的静态偏置与门控仍用 AdamW。

### 误解 13：“Newton-Schulz 10 步用同一组系数”
前 8 步快速逼近但不收敛到 1；后 2 步以 1 为超吸引不动点，把奇异值钉住。

### 误解 14：“V4 用 QK-Clip 防 logit 爆炸”
没用。Q 与 KV 的 RMSNorm 已经防住，论文明确不采用 QK-Clip。

### 误解 15：“Anticipatory Routing 一直开着，训练慢 20%”
只在检测到 loss spike 时短暂开启；整体开销可以忽略。

### 误解 16：“V4 的后训练没有 RL 了”
有。每个专家都 SFT + GRPO，GRM 也在 RL 中联合优化；被 OPD 取代的只是 V3.2 那个多领域混合 RL 阶段。

### 误解 17：“OPD 就是普通知识蒸馏”
OPD 在学生自己生成的轨迹上用反向 KL 对齐多个教师，V4 还按全词表 logit 计算，而不是单 token 估计。

### 误解 18：“Think Max 是另一个模型”
同一模型的推理模式：system prompt 注入特殊指令，评测上下文 384K，训练时用更长上下文和更轻的长度惩罚。

### 误解 19：“V4 在所有对话里都保留历史思考”
只有工具调用场景跨 user 消息保留；普通对话仍在新 user 消息到来时丢弃。

### 误解 20：“FP4 反量化到 FP8 总是无损的”
只有当 FP8 块内各 FP4 子块缩放因子之比不超过阈值时才无损；论文说当前权重经验上满足。

---

## 19. 与相关论文的坐标

| 论文 | 关系 |
|---|---|
| [Transformer (2017)](../00_Transformer_2017/00_Transformer_2017_原理.md) | 稠密注意力 $O(L^2)$ 的来源 |
| [GQA / MQA](../44_GQA_2023_原理.md) | V4 用单 KV 头的 shared-KV MQA；KV cache 基线就是 BF16 GQA8 |
| [RoFormer / RoPE](../09_RoFormer_RoPE_2021/09_RoFormer_RoPE_2021_原理.md) | 部分 RoPE 与输出反向旋转都依赖 RoPE 的相对位置性质 |
| [DeepSeek-V2](../49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md) | MLA 在维度上压缩 KV；V4 改为序列维压缩，且没有 KV 上投影 |
| [DeepSeek-V3](../50_DeepSeek_V3_2024/50_DeepSeek_V3_2024_原理.md) | DeepSeekMoE、无辅助损失均衡、MTP、FP8、DualPipe |
| [DeepSeek-V3.2](../256_DeepSeek_V3_2_2025/256_DeepSeek_V3_2_2025_原理.md) | DSA、后训练流程、思考保留、discard-all；效率对比的基线 |
| [NSA (2025)](../119_NSA_2025/119_NSA_2025_原理.md) | 同团队的原生稀疏注意力，压缩、选择、滑窗三分支；CSA/HCA + 滑窗与之思路相近 |
| [DeepSeekMath](../57_DeepSeekMath_2024/57_DeepSeekMath_2024_原理.md) / [DeepSeek-R1](../30_DeepSeek_R1_2025/30_DeepSeek_R1_2025_原理.md) | GRPO 的出处 |
| Hyper-Connections（Zhu et al., 2025）/ mHC（Xie et al., 2026） | 扩宽残差流；mHC 把残差矩阵约束到 Birkhoff 多面体，V4 直接采用 |
| Muon（Jordan et al., 2024）/ Moonlight（Liu et al., 2025） | 优化器、weight decay、RMS 重标、QK-Clip；V4 改为混合 Newton-Schulz、不用 QK-Clip |
| MiniLLM（Gu et al., 2024）/ On-Policy Distillation（Lu & Thinking Machines Lab, 2025） | 反向 KL 与 on-policy 蒸馏；V4 扩展到十多个教师、全词表 logit |
| gpt-oss（OpenAI, 2025）/ StreamingLLM（Xiao et al., 2024） | attention sink 与 SwiGLU clamping 的来源 |
| Hash Layers（Roller et al., 2021） | 按 token ID 哈希路由 |

三种“压缩 KV”是正交的：**MLA** 压每个条目的维度，**CSA/HCA** 压条目的数量，**DSA** 不压缓存、只压每步读取与计算的条目数。V4 用了后两者，加上混合精度存储。

---

## 20. 面试 / 精读自测

**Q1：V4 相对 V3 改了哪三处核心架构？** CSA + HCA 混合注意力、mHC 残差、Muon 优化器；MoE 小改，MTP 不变。

**Q2：CSA 的压缩为什么叫“重叠”？** 第 $i$ 个条目用当前块的 $C^a$ 和前一块的 $C^b$，在 $2m$ 个元素上逐通道 softmax；它用的前一块正是第 $i-1$ 个条目的当前块。长度仍是 $n/m$。

**Q3：首块怎么处理“前一块”？** $Z^b$ 填 $-\infty$、$C^b$ 填 0。

**Q4：CSA 的 indexer 与 V3.2 的异同？** 形式相同（ReLU + 多头加权）；打分对象是压缩块；query 来自与主注意力共享的 $c^Q_t$；top-k 1024 / 512；FP4。

**Q5：HCA 与 CSA 的区别？** 压缩率 128 vs 4；不重叠 vs 重叠；稠密注意力 vs indexer + top-k。

**Q6：为什么需要滑窗分支？** 因果约束下 query 看不到未压完的当前块，而近处 token 最相关；128 个未压缩条目与压缩条目拼在一起做注意力。

**Q7：为什么输出要乘位置 $-i$ 的 RoPE？** KV 也当 value，输出会带绝对位置；乘 $R_{-i}$ 后变成 $\sum s_jR_{p_j-i}v_j$，只依赖相对位置。

**Q8：1M 上下文时 V4 相对 V3.2 的成本？** Pro：FLOPs 27%、KV 10%；Flash：10%、7%；相对 BF16 GQA8 的 KV 约 2%。

**Q9：mHC 为什么约束成双随机矩阵？** 谱范数 ≤ 1 不放大信号；乘法封闭，多层仍成立。Sinkhorn-Knopp 对 $\exp(\tilde B_l)$ 迭代 20 次投影；$A=\sigma(\cdot)$、$C=2\sigma(\cdot)$。

**Q10：混合 Newton-Schulz 两组系数各起什么作用？** 前 8 步把小奇异值快速拉到 1 附近；后 2 步在 1 处导数为 0，精确稳定在 1。

**Q11：Muon 更新为什么乘 $\sqrt{\max(n,m)}\gamma$？** 半正交矩阵的 RMS 是 $1/\sqrt{\max(n,m)}$，乘后为 0.18，可以复用 AdamW 超参数。

**Q12：MoE 有哪三处改动？** Sqrt(Softplus) 亲和度；去掉路由节点数限制；前 3 层 Hash 路由。

**Q13：Anticipatory Routing 怎么工作？** 用 $\theta_t$ 算特征、$\theta_{t-\Delta t}$ 算路由；提前取数据预计算；只在 loss spike 时开启，开启时额外墙钟约 20%。

**Q14：$C/B\le6144$ 怎么推？** 每个 token–专家对计算 $6hd$ FLOPs、通信 $3h$ 字节，比值 $2d$，Pro 的 $d=3072$。

**Q15：V4 后训练与 V3.2 的关键区别？为什么用全词表 logit？** 混合 RL 换成多教师 OPD（学生轨迹上对十多个专家做加权反向 KL）。单 token 估计把 $\log(\pi_E/\pi_\theta)$ 当优势，方差大、不稳；全词表更稳、更忠实。

**Q16：可抢占 rollout 为什么不能从头重新生成？** 短回答更容易在中断前完成，从头重来会偏向短序列；V4 用逐 token WAL 续写。

---

## 21. 一张表总结 V4 的几条线

| 线 | 问题 | 方法 | 证据 |
|---|---|---|---|
| 注意力 | 1M 时 KV cache 与 indexer 扫描太贵 | CSA（压 4 倍 + top-k）与 HCA（压 128 倍）交替；滑窗、sink、QK RMSNorm、部分 RoPE；BF16/FP8 存储、FP4 indexer | Pro 的 FLOPs 27%、KV 10%（相对 V3.2）；KV 约为 GQA8 的 2% |
| 残差 | HC 叠深后不稳定 | mHC：双随机残差矩阵 + sigmoid 输入输出映射 | 谱范数 ≤ 1、乘法封闭；墙钟开销 6.7% |
| 优化 | 大规模收敛与稳定 | Muon + 混合 Newton-Schulz；RMSNorm 免去 QK-Clip | 支撑 32T / 33T 预训练 |
| 稳定性 | MoE 离群值与 loss spike | Anticipatory Routing、SwiGLU Clamping | 论文报告有效且不损性能，原理待研究 |
| 后训练 | 多领域专家如何合并 | 专家 SFT + GRPO → 多教师全词表 OPD；GRM；FP4 QAT | Pro-Max 开源最强；Putnam-2025 120/120 |
| 系统 | 让上面这些跑得快 | MegaMoE、TileLang、确定性 kernel、两阶段 CP、异构与磁盘 KV cache | EP 加速 1.50–1.73×，最高 1.96× |

---

## 22. 最终总结

DeepSeek-V4 的主线是：**为了让百万 token 上下文成为常态，先在序列维上把注意力的缓存和扫描两笔账压下来**。

1. **序列维压缩 KV。** CSA 把每 4 个 token 加权压成一个条目再用 indexer 挑 top-k，HCA 把每 128 个 token 压成一个直接稠密看；两者交替，滑窗补局部，sink 允许“不看”，$-i$ 位置 RoPE 保住相对位置。1M 时 Pro 的单 token FLOPs 和 KV cache 降到 V3.2 的 27% 和 10%。
2. **规模扩到 1.6T 时用约束换稳定。** mHC 把残差混合矩阵限制成双随机矩阵；Muon 用混合 Newton-Schulz 正交化更新；RMSNorm 让 QK-Clip 不再必要；两个经验技巧压住 MoE 离群值。
3. **用蒸馏合并专家。** 各领域专家 SFT + GRPO 后，学生在自己的轨迹上对十多个教师做全词表反向 KL。

局限也写在论文里：架构偏复杂，两个稳定技巧还不知道为什么有效，知识与 Agent 仍落后闭源前沿，系统消融很少。作为一篇 preview，它最有价值的是一套可以复核的百万上下文成本账和一份开源参考实现。

---

## 23. 参考资料

- DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence.* arXiv:2606.19348, 2026.
- DeepSeek-AI. [DeepSeek-V4 模型集合](https://huggingface.co/collections/deepseek-ai/deepseek-v4)、[V4-Pro 参考推理实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference)、[DeepGEMM MegaMoE PR #304](https://github.com/deepseek-ai/DeepGEMM/pull/304).
- DeepSeek-AI. *DeepSeek-V3.2.* arXiv:2512.02556, 2025；*DeepSeek-V3 Technical Report.* arXiv:2412.19437, 2024；*DeepSeek-V2.* arXiv:2405.04434, 2024.
- Xie et al. *mHC: Manifold-Constrained Hyper-Connections.* 2026；Zhu et al. *Hyper-Connections.* 2025.
- Jordan et al. *Muon.* 2024；Liu et al. *Muon is Scalable for LLM Training.* 2025.
- Gu et al. *MiniLLM.* 2024；Lu and Thinking Machines Lab. *On-Policy Distillation.* 2025.
- OpenAI. *gpt-oss Model Card.* 2025；Xiao et al. *Efficient Streaming Language Models with Attention Sinks.* 2024.
- Roller et al. *Hash Layers For Large Sparse Models.* 2021；Yuan et al. *Native Sparse Attention.* arXiv:2502.11089, 2025.
- Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need.* 2019；Ainslie et al. *GQA.* 2023；Su et al. *RoFormer.* 2024.
- Wang et al. *TileLang.* 2026；Rouhani et al. *Microscaling Data Formats for Deep Learning.* 2023.
