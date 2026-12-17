# DeepSeek-V4.1-Flash 原理与实现：CED、CSA2 跨层复用与 FP4 KV 如何把全局 KV 压到每 token 890 字节，SWA Bounded Replay 如何让持久化缓存再省一半

![DeepSeek-V4.1-Flash 主视觉：历代 DeepSeek 模型每 token 全局 KV 字节数，与 40 层里只有 4 层存 KV 的层排布](../images/deepseek-v4-1-flash-hero.png)

> **论文**：DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression<br>
> **作者**：DeepSeek-AI<br>
> **时间**：2026 年 9 月 17 日；本文依据 arXiv v1（[本地 PDF](./DeepSeek-V4.1-Flash_Pushing_the_Limits_of_KV_Cache_Compression_arXiv_v1.pdf)），共 51 页，正文 37 页<br>
> **关键词**：Causal Encoder-Decoder（CED）、Compressed Sparse Attention 2（CSA2）、Full / Reindex / Reuse 模式、Hierarchical Sparse Indexer、FP4 Main KV Cache、SWA Bounded Replay、Single-Pass mHC、Engram、DSpark、head-wise Muon、Sinkhorn-balanced update、Reasoning Effort<br>
> **原文**：[arXiv](https://arxiv.org/abs/2609.19969) · [HTML](https://arxiv.org/html/2609.19969) · [PDF](https://arxiv.org/pdf/2609.19969)<br>
> **官方资源**：[HF 模型（MIT 许可）](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [参考推理实现 inference/](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/main/inference)<br>
> **本文代码**：[零依赖 层排布 + 890 字节账本 + FP4 格式 + CSA2 压缩器 + 分层 indexer + CED/Replay 计数 + Single-Pass mHC + Sinkhorn 平衡更新 + 推理强度惩罚](../code/deepseek_v4_1_flash_minimal.py)<br>
> **配套**：[方法图解](./illustrated/deepseek-v4-1-flash-illustrated.md) · [故事版](./DeepSeek_V4_1_Flash_2026_storytelling.html)

> **版本边界**：本文只讨论论文中的 **DeepSeek-V4.1-Flash**（552B 主干参数 + 196B Engram 参数，预填充每 token 激活 8B、解码激活 16B）及其 Base 版。V4.1-Flash 是**从头预训练**的新模型（45T token 多模态语料），不是在 V4-Flash 上继续训练；它沿用 V4 的局部注意力设计（滑窗、单 KV 头、部分 RoPE、attention sink、分组输出投影）与 DeepSeekMoE、mHC、Muon，但把全局注意力换成 CSA2，把网络切成因果编码器 + 解码器，并接入 Engram 与 DSpark。论文没有发布 V4.1-Pro，文中所有“Pro”都指上一代 DeepSeek-V4-Pro。V4 本身的机制（CSA/HCA、mHC 的双随机约束、Muon 的混合 Newton-Schulz、多教师 OPD）见 [DeepSeek-V4 原理导读](../258_DeepSeek_V4_2026/258_DeepSeek_V4_2026_原理.md)，这里只讲变化。

V4 用 CSA + HCA 把 1M 上下文的单 token FLOPs 和 KV cache 都压到了 V3.2 的几分之一。但长程 Agent 让工作负载变得越来越“输入重”：一次工具调用就是一次新的预填充，KV cache 要常驻 HBM、要落盘复用、要在机器之间搬。V4.1 的判断是：**计算已经不是唯一瓶颈，存储和搬运变成了主角**。于是这篇论文回答三个问题：

- **HBM**：每个 token 的全局 KV 还能再压多少？（答案：890 字节，约 V4-Flash 的 1/4）
- **SSD 与带宽**：持久化缓存里那一半 SWA KV 能不能不存？（答案：不存，未命中时只重放 128 个 token，约 V4-Flash 的 1/8）
- **预填充**：Agent 每次调用工具都要重新预填充，能不能少算一半层？（答案：CED，预填充只激活 8B）

暗线和 V4 一样：省下来的显存、硬盘和算力，变成更便宜的长程 Agent 与更大规模的 RL rollout。

---

## 0. 一分钟抓住 DeepSeek-V4.1-Flash

![DeepSeek-V4.1-Flash 方法总览](../images/deepseek-v4-1-flash-overview.svg)

先记住 20 个结论：

1. **一个模型，原生多模态，1M 上下文。** 552B 主干 + 196B Engram；40 层，$d=5120$；预填充每 token 激活 8B，解码激活 16B。
2. **从头预训练 45T token**，文本与多模态数据按 token 7:1；稀疏注意力**从第一步就开**（64K），没有 dense 预热；34T 时扩到 1M。
3. **CED（Causal Encoder-Decoder）**：下 20 层是因果编码器，上 20 层是解码器；解码器的全局 KV 直接从编码器最后一层的隐状态 $H_{L/2}$ 投影得到（式 1）。预填充只需跑编码器，计算量约减半。
4. **但滑窗 KV 仍逐层计算**：每层的 SWA KV 来自本层隐状态，所以解码器的 SWA 需要“重放”最后一小段 prompt。
5. **CSA2 在三条相乘的轴上压 KV**：条目大小（单头 512 维 + FP4）、序列长度（编码器 $m=2$、解码器 $m=1$）、层数（跨层共享）。
6. **CSA2 有三种静态模式**：Full（自算 main KV、indexer K 与 top-k）、Reindex（复用 KV 与 indexer K，用自己的 indexer Q 重新选 top-k）、Reuse（KV 和 top-k 都复用）。三种模式都自算 main Q 和本层 SWA KV。
7. **层排布**：编码器 2 层纯 SWA + 3 组 ×（1 Full + 5 Reuse）；解码器（1 Full + 3 Reuse）+ 4 组 ×（1 Reindex + 3 Reuse）。40 层里只有 **4 层存全局 KV、8 层跑 indexer**。
8. **V4.1 只用 CSA2，没有 HCA。** CSA2 还删掉了 V4 CSA 的 $2m$ 重叠压缩和绝对位置偏置，indexer K 改成从 main KV 投影。
9. **分层稀疏 indexer（仅解码器）**：第一个 Full 层全扫后按块（8 个位置）取最大分、保留 2,048 块 = 16,384 个候选；4 个 Reindex 层只在候选池里挑自己的 top-512。深层 indexer 的单 query 成本与上下文长度无关。它在**后训练**阶段引入，训练与推理用同样的限制。
10. **FP4 main KV**：E2M1 + 每 16 通道一个 E4M3 缩放，省掉 NVFP4 的二级全局缩放；RoPE 之后量化；SWA KV 仍是 FP8。范围 $448\times6=2688$，远大于 KV 的上界 $\sqrt{512}\approx22.6$。
11. **890 字节可以从配置精确复原（自己算）**：main KV 288 B + indexer K 68 B = 356 B；编码器 3 个 Full 层 × 356 / 2 = 534，解码器 1 个 Full 层 × 356 = 356，合计 **890**。
12. **相对历代**：V1 389,120、V3.2 48,068、V4-Flash 3,514、V4.1-Flash 890 字节/token；约为 V4-Flash 的 1/4、V1 的 1/437（图 1b）。
13. **SWA Bounded Replay**：精确重建 $L$ 层滑窗状态要重放 $L\times n_{\text{win}}$ 个 token；V4.1 只重放最后 $n_{\text{win}}=128$ 个，并把 SWA 截断在重放起点，近似重建。论文称质量损失可以忽略。
14. **于是 SWA KV 不再进持久化缓存**：改放进每台机器 10% 主存组成的分钟级内存池；全局 KV 仍在 SSD 上保留至少 72 小时。持久化缓存约为 V4-Flash 的 **1/8**（SWA 占一半 × 全局 KV 1/4）。
15. **解码 FLOPs 几乎不随长度增长**：从 4K 到 1M（256 倍），单 token 解码 FLOPs 只增加约 1/4（图 2）。
16. **Single-Pass mHC**：块的输入混合改用上一块算出的系数 $A_{l-1}$，去掉数据依赖；部署用一个 Mega-mHC kernel，激活访存从 $(4n+4)d$ 降到下界 $(2n+2)d$，减半。
17. **Engram + DSpark**：196B 条件记忆分两处放在第 1、14 层；MTP 被去掉，换成预训练后单独训练的 DSpark 投机解码（3 个块、一次出 5 个草稿位置）。
18. **优化器**：Q/K 用 head-wise Muon；Engram、embedding、预测头改用“动量 + Sinkhorn 平衡”的更新，只需一个动量缓冲；45T token 训练全程没有不稳定。
19. **后训练“没有算法创新”**：SFT → RL → OPD（40+ 教师）沿用 V4；所有收益来自自动化的数据合成与环境构建（DSec 支撑百万级并发沙箱）。新增一个推理强度标量 $b\in[1,100]$，API 档 low / high / max = 50 / 75 / 100。
20. **结果**（论文报告）：DeepSWE v1.1 74.2（Opus-5 74.0）、Terminal-Bench 2.1 90.6、Codeforces 3471（高于 V4-Pro 的 3348）；但 Terminal-Bench 4.0 31.2，远低于 Opus-5 的 51.8，论文自认在科学类 Agent 和最难任务上仍有差距。

一句话概括：

> DeepSeek-V4.1-Flash 在 V4 “滑窗做局部、压缩全局 KV 做远程”的骨架上，把全局分支在层维上也压缩：编码器 18 层只存 3 份 KV、解码器 20 层只存 1 份且直接从编码器输出投影，再用 FP4 存储，使每 token 全局 KV 只剩 890 字节；同时让 SWA 状态可以近似重放而不必落盘，持久化缓存降到 V4-Flash 的 1/8。

---

## 1. 先分清家族与前后代

| 名称 | 时间 | 与本文的关系 |
|---|---|---|
| DeepSeek-V2 / V3 | 2024 | MLA、DeepSeekMoE、无辅助损失负载均衡、FP8；V4.1 的 MoE 与负载均衡仍是这一套 |
| DeepSeek-V3.2 | 2025-12 | DSA：lightning indexer + top-k；V4.1 的 indexer 公式没变 |
| DeepSeek-V4-Flash / Pro | 2026-04 | CSA + HCA、滑窗、mHC、Muon、多教师 OPD；**本文所有对比的基线** |
| Engram（Cheng et al.） | 2026-01 | 条件记忆：按 N-gram 哈希查表，V4.1 首次接入主力模型 |
| DSpark（Cheng et al.） | 2026-07 | 半自回归草稿 + 置信度调度验证的投机解码；取代 MTP |
| **DeepSeek-V4.1-Flash** | **2026-09** | 本文：CED + CSA2 + FP4 KV + Bounded Replay；原生多模态 |

```text
DeepSeek-V4（CSA/HCA + 滑窗 + mHC + Muon + OPD）
        │  ① 全局注意力：CSA/HCA → CSA2（去重叠、去位置偏置；Full / Reindex / Reuse 跨层复用）
        │  ② 网络结构：普通堆叠 → CED（解码器全局 KV 从编码器输出投影）
        │  ③ indexer：解码器里加分层候选池（后训练引入）
        │  ④ 存储：main KV FP8/BF16 → FP4；SWA KV 不再落盘（Bounded Replay）
        │  ⑤ 扩展：Single-Pass mHC、Engram、DSpark（替换 MTP）、原生视觉编码器
        │  ⑥ 优化：head-wise Muon、Sinkhorn 平衡更新；去掉 Hash 路由（官方 config 里所有层都是标准门控）
        ▼
V4.1-Flash-Base（45T 多模态 token）
        │  ⑦ SFT → RL → 全词表 OPD（算法不变，数据与环境规模化）+ 推理强度控制
        ▼
V4.1-Flash（API：low / high / max）
```

---

## 2. 继承了什么、改了什么

配置来自论文 §4.2.1 与官方 `inference/config.json`，V4-Flash 一列取自 V4 论文：

| 项 | V4-Flash | **V4.1-Flash** |
|---|---:|---:|
| 层数 / 隐藏维度 $d$ | 43 / 4096 | **40 / 5120**（编码器 20 + 解码器 20） |
| 全局注意力 | CSA（$m=4$）与 HCA（$m'=128$）交替 | **只有 CSA2**：编码器 $m=2$，解码器 $m=1$ |
| 存全局 KV 的层 | 每个 CSA/HCA 层各存一份 | **4 层**（`kv_source_layers` = 2, 8, 14, 20） |
| 跑 indexer 的层 | 每个 CSA 层 | **8 层**（`index_source_layers` = 2, 8, 14, 20, 24, 28, 32, 36） |
| indexer 头数 / 维度 / top-k | 64 / 128 / 512 | **32** / 128 / 512 |
| query 头数 / 头维度 / query 压缩维 | 64 / 512 / 1024 | 64 / 512 / **1280** |
| 输出投影组数 / 中间维 | 8 / 1024 | 8 / 1024 |
| 滑窗 $n_{\text{win}}$ | 128 | 128 |
| main KV 存储 | 448 维 FP8 + 64 维 BF16 | **512 维 FP4**（E2M1 + 每 16 通道 E4M3） |
| MoE | 1 共享 + 256 路由，激活 6，中间维 2048；前 3 层 Hash 路由 | 1 共享 + **384** 路由，激活 6，中间维 **2304**；全部标准门控，图文**分开**的均衡偏置 |
| mHC | $n_{hc}=4$，Sinkhorn 20 次 | 同左，改为 **Single-Pass** |
| MTP / 投机解码 | MTP 深度 1 | **去掉 MTP**，换成 DSpark（3 块） |
| 额外模块 | — | **Engram** 196B（第 1、14 层）；**DeepSeek-ViT**（32 层，$d=1024$） |
| 总参数 / 激活参数 | 284B / 13B | **552B**（+196B Engram）/ **8B 预填充，16B 解码** |
| 预训练 token | 32T | **45T**（多模态） |

保留不变的局部注意力部件（官方 `Attention` 类里都还在）：单 KV 头、K 与 V 共用同一个 512 维条目（shared-KV MQA）；只在最后 64 维加 RoPE，输出再乘位置 $-i$ 的 RoPE；可学习的 attention sink；SwiGLU clamping（阈值 10）；sample-level attention masking。

---

## 3. 长程 Agent 的成本问题：V4 还差在哪

论文开篇把长上下文的成本拆成三笔：**计算**（预填充与解码）、**存储**（HBM 里的运行时 KV、SSD/主存里的持久化 KV）、**带宽**（缓存迁移与加载）。V4 的稀疏注意力已经把计算压下来了，于是另外两笔变成主角：

> “Prior advances in sparse attention have significantly reduced the computational cost of long-sequence processing, making persistent storage and data movement increasingly prominent bottlenecks.”（§1）

V4 可以看成**“以滑窗做局部处理的骨架，外加一条压缩过的全局上下文”**。滑窗 KV 的大小与序列长度无关（每层只存 128 个），序列足够长时全局 KV 占大头，它受 HBM 容量约束；为了前缀复用，一部分 KV 还要落到 SSD 或主存，那里又受容量和 I/O 约束。

V4 还剩三个缺口：

1. **每层都存一份全局 KV。** V4-Flash 的 21 个 CSA 层和 20 个 HCA 层各有自己的压缩 KV，合计 3,514 字节/token。
2. **持久化缓存里一半是 SWA KV。** 论文说 V4 部署中 SWA KV 占持久化缓存容量的近一半，而它只在一次会话的几分钟内有用。V4 技术报告提过“Zero SWA Caching”（不存，缺了就重算），但精确重算要前向 $L\times n_{\text{win}}$ 个 token，生产环境里代价太高。
3. **工具调用让预填充变频繁。** Agent 每调用一次工具，就会产生一次缓存未命中时的预填充，计算量与层数成正比。

于是论文的出发点是：

> “Conceptually, DeepSeek-V4 can be viewed as an SWA-based local-processing backbone augmented with compressed global context. This perspective motivates us to focus on simplifying the global branch while largely preserving the local attention design.”（§1）

| 瓶颈 | V4 的状态 | V4.1 的做法 |
|---|---|---|
| HBM：运行时全局 KV | 每个压缩层一份，3,514 B/token | CSA2 跨层共享 + FP4 → 890 B/token |
| SSD / 主存：持久化 KV | 全局 KV + SWA KV（约各半） | SWA KV 不再落盘，未命中时 Bounded Replay → 约 1/8 |
| 预填充计算 | 所有层都要过 prompt | CED：解码器不过 prompt（只重放 128 个 token） |
| 解码时 indexer 扫描 | 21 个 CSA 层各扫 $n/4$ | 8 个 indexer，解码器里 4 个只扫 16,384 个候选 |

---

## 4. CED：解码器的全局 KV 从编码器输出投影

![CED 与 SWA Bounded Replay](../images/deepseek-v4-1-flash-ced-replay.svg)

CED 受 YOCO（*You Only Cache Once*，Sun et al., 2024）启发：YOCO 让上半层直接共享下半层生成的 KV，预填充只需要跑下半层。CED 做了两处结构改进，让 KV 的总容量和生成 KV 的计算深度都更好。

**全局注意力**：底部 $L/2$ 层是因果编码器；上半层（解码器，$l>L/2$）的 KV **不从本层隐状态 $H_l$ 来**，而是从第 $L/2$ 层的隐状态用逐层的投影得到：

$$
C^l = H^{L/2}W^{KV}_l,\qquad Z^l = H^{L/2}W^Z_l,\qquad l>\tfrac{L}{2}.\tag{1}
$$

$C$ 是 KV 条目，$Z$ 是压缩权重（解码器 $m=1$，等于不压缩）。这样预填充只需要算前一半层，就能拿到上半层的全局 KV。

**滑窗注意力**：每一层的局部 K/V 仍来自本层隐状态 $H_l$，所以局部 KV 的“计算深度”保持完整。代价是解码器的 SWA KV 需要一次重放：精确地讲，预填充时解码器要额外处理 $n_{\text{win}}\times L/2$ 个 token。多轮对话每轮 prompt 很短时，这笔开销不能忽略。论文引用 PowerAttention（Chen et al., 2025）的观察——SWA 的有效感受野远小于理论上的 $n_{\text{win}}\times L/2$——于是只预填充 prompt 的最后 $n_{\text{win}}$ 个 token（Decoder SWA Bounded Replay，见第 9 节）。整体复杂度：

$$
O(NL)\ \longrightarrow\ O\!\left(\tfrac{NL}{2}+n_{\text{win}}\cdot\tfrac{L}{2}\right)\approx O\!\left(\tfrac{NL}{2}\right),\qquad N\gg n_{\text{win}}.
$$

代码第 6 节按 token×层计数：1M prompt 从 41.9M 降到 21.0M，比例 0.500；8K prompt 也只有 0.508。

**和 CSA2 的结合在官方代码里非常直接。** 解码器只有第 20 层是 Full 模式（`kv_source_layers` 里唯一 ≥ 20 的是 20），它从**自己的输入**压缩 KV，而第 20 层的输入恰好就是编码器最后一层的输出 $H_{L/2}$。其余 19 个解码器层全部读这一份缓存。所以式 1 里“逐层的 $W^{KV}_l$”在实际配置中只有一个：

```python
# 简化自官方 inference/model.py 的 Attention._compress_kv（约 740–764 行）
ratio = self.compress_ratio                       # 编码器 2，解码器 1
latent = None
if self.is_kv_source:                             # 只有 Full 层（2, 8, 14, 20）
    latent = self.compressor(x, start_pos)        # 第 20 层的 x 就是 H_{L/2}
    shared_attn.compress_kv = self.compress_kv_cache
idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, compress_len)  # 先给 indexer（未加 RoPE）
if latent is not None:
    apply_rotary_emb(latent[..., -self.rope_head_dim:], freqs)
    # main KV: 每 16 个一组、E4M3 缩放；indexer 用 32 个一组、E8M0 缩放
    fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
    self.compress_kv_cache[:bsz, start_pos // ratio : ...] = latent
return shared_attn.compress_kv[:bsz, :compress_len], idxs   # 非 Full 层直接读共享缓存
```

激活参数的“8B / 16B”就来自这里：预填充时 prompt token 只过编码器（加上解码器为 128 个 token 做的重放），解码时每个新 token 要走完 40 层。

---

## 5. CSA2：在“层”这一维上也压缩

![CSA2 三种模式与分层稀疏 indexer](../images/deepseek-v4-1-flash-csa2.svg)

### 5.1 三条相乘的轴

论文 §2.3 把压 KV 的方法归成三条相乘的轴：

| 轴 | 代表做法 | V4.1 的位置 |
|---|---|---|
| 条目大小 | GQA 减少 KV 头数；MLA 跨头共享一个低秩 latent | 单 KV 头、512 维、FP4 |
| 序列长度 | 每 $m$ 个 token 压成一条（V4 的 CSA、HCA） | 编码器 $m=2$，解码器 $m=1$ |
| 层数 | 一部分层复用别的层的缓存（CLA）或选择结果，或换成更省的层 | 38 个 CSA2 层只有 4 份 KV |

层维已有不少工作：IndexCache 跨层复用 top-k 索引、YOIO 全网只算一次稀疏路由、HySparse 让稀疏层复用稠密层的 KV。论文指出它们的不足：只复用索引省不了 main KV 存储；全网共享路由会伤性能；混合设计仍保留了全注意力层；而且**没有一个同时覆盖三条轴**。CSA2 把三条轴一起用上，并把“共享缓存”和“复用索引”解耦。

### 5.2 更简单的压缩器

V4 的 CSA 用 $2m$ 个原始条目、相邻条目重叠一半、再加绝对位置偏置来生成一个压缩条目。CSA2 去掉了重叠和位置偏置，变成每 $m$ 个 token 一组的逐通道 softmax 加权；$m=1$ 时连门控都没有，就是一次投影。indexer K 也不再从隐状态单独压一遍，而是从 main KV 投影出来。论文的理由只有一句：两处简化都让实现更简单、训练更快。

```python
# 简化自官方 inference/model.py 的 Compressor.forward（约 458–485 行，prefill 分支）
if ratio == 1:                                   # 解码器：不压缩，就是一次投影
    return self.norm(self.wkv(x))
kv, score = self.wkv(x), self.wgate(x)           # 编码器：每 2 个 token 一组
kv = kv.unflatten(1, (-1, ratio))
score = score.unflatten(1, (-1, ratio))
kv = (kv * score.softmax(dim=2)).sum(dim=2)      # 逐通道 softmax 加权；没有重叠，没有位置偏置
return self.norm(kv)                             # 凑不满一组的尾部 token 留在 kv_state 里等下一步
```

代码第 4 节检查：9 个 token 压成 4 条、1 个尾巴 token 等待；逐 token 解码与一次性预填充结果完全一致；每个压缩通道都落在两个来源之间。

### 5.3 三种模式（图 4）

每个 CSA2 层被**静态**指定为一种模式。三种模式都自算 main Q 和本层 SWA KV，并与选中的 main KV 一起做注意力；区别只在 main KV、indexer K 和 top-k 从哪来：

| 模式 | main KV 与 indexer K | indexer Q 与打分 | top-k | 在 V4.1 中的层 |
|---|---|---|---|---|
| **Full** | 自己算（indexer K 由 main KV 投影） | 自己算，扫全部可见位置 | 自己选 | 2, 8, 14, 20 |
| **Reindex** | 复用最近的 Full 层 | 自己算，对共享的 indexer K 重新打分 | 自己选 | 24, 28, 32, 36 |
| **Reuse** | 复用最近的 Full 层 | 不算 | 复用最近一次 Full/Reindex 的结果 | 其余 30 层 |

> “Sharing main KV and indexer K reduces cache storage, while reusing Top-K indices avoids additional indexer computation. Reindex Mode preserves cache sharing while allowing the selected entries to change across layers.”（§2.3.1）

官方代码用一个 `SharedAttentionRuntime` 在层间传递四样东西：`compress_kv`、`index_k`（来自 KV 源层）、`topk_idxs`（来自 index 源层）、`candidates`（来自候选源层）。层按顺序执行、源层总在消费者之前写，所以每样东西只需一个槽位。

代码第 1 节由 config 推出层排布并断言与论文一致：

```text
encoder  0-19 : SSF.....F.....F.....  (S = SWA only, F = Full, R = Reindex, . = Reuse)
decoder 20-39 : F...R...R...R...R...
counts: {'SWA': 2, 'Full': 4, 'Reindex': 4, 'Reuse': 30}
```

一个值得注意的设计：**编码器没有 Reindex 层**，每组 6 层共用同一次选择；解码器则每 4 层重选一次，且重选只在候选池里做。合理的推测是解码器每层都在每个解码步上跑，indexer 成本更敏感，而且它服务于生成，需要每隔几层换一批证据——论文没有给这个排布的消融。

---

## 6. 分层稀疏 indexer：深层只在候选池里找

跨层复用已经减少了 indexer 的次数，但剩下的 indexer 仍然要扫全部可见上下文，在极长上下文里依然是主要瓶颈。HISA（Xu et al., 2026）的做法是先给池化的块打分、剪枝，再做 token 级 indexing。V4.1 发现在解码器里**不需要额外状态**：浅层 indexer 的分数本身就可以限定深层的候选。

步骤（图 5）：

1. 解码器的第一个 Full 层（第 20 层）对全部可见位置打分，选出自己的 top-512。
2. 同时做块级候选选择：每 8 个位置为一块，块分 = 块内最大分；保留分数最高的 2,048 块，得到最多 **16,384 个候选位置**。
3. 之后的 Reindex 层只对候选池里的位置打分，选出**各自的** top-512；Reuse 层什么都不选。

```python
# 简化自官方 inference/model.py 的 select_candidate_blocks（约 584–611 行）与 Indexer.forward
scores = F.pad(logits, (0, -width % block_size), value=-inf)
scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)        # 块分 = 块内最大分
last = (compress_lens - 1) // block_size
scores = scores.masked_fill(arange(num_blocks) == last, inf)        # 最新的半满块强制保留
top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
keep = zeros_like(scores, dtype=bool).scatter_(-1, top.indices, top.values > -inf)
candidates = keep.repeat_interleave(block_size, dim=-1)[..., :width]

# 第二级（Reindex 层）：用自己的权重打分，但只在候选块里
index_score = index_score.masked_fill(~shared_attn.candidates, -inf)
```

代码里有一个论文没写的细节：**包含最新 token 的那个块被强制保留**。它可能还没填满，块内最大分容易被老的满块比下去，但它装的是最近的内容。

三点要分清：

- **候选池共享，最终选择不共享。** 每个 Reindex 层在同一个池里挑自己的 top-512。代码第 5 节的玩具实验里，4 个 Reindex 层的选择与 Full 层只重合 69–75%，但 84–94% 能在候选池里找到“全扫时也会选中”的条目。
- **成本**：候选池大小固定时，深层 indexer 的单 query 打分量与上下文长度无关。1M 时每个 Reindex 层从打 1,048,576 个分降到 16,384 个（64 倍）；第一个 Full 层仍然全扫。
- **训练感知**：分层候选在**后训练**中引入，训练与推理用同样的候选限制，深层 indexer 是在它推理时会遇到的搜索范围里被优化的。

把 indexer 工作量按“条目 × 头”粗算（自己算，代码第 5 节）：1M 上下文的一个解码步，V4-Flash 的 21 个 CSA 层各扫 $n/4$ 个条目、64 头，约 352M；V4.1-Flash 是编码器 3 个 Full 层扫 $n/2$、解码器 1 个 Full 层扫 $n$、4 个 Reindex 层各扫 16,384，32 头，约 86M，少约 4 倍。这只是数量级参考，没算 FP4 计算、kernel 效率和主注意力。

---

## 7. FP4 main KV cache

V4 已经用 QAT 把 indexer 的 Q/K 量化成 FP4（MXFP4，OCP 标准，为了兼容更多硬件），那是为了**加速矩阵乘**。V4.1 把 QAT 扩展到 **main KV cache**，这次的目的是**省存储**：缓存值在注意力之前先反量化，所以可以选更准的格式，而不要求硬件原生支持这种格式的矩阵乘。

格式选择：E2M1 数值 + **每 16 个通道一个 E4M3 缩放**，跟 NVFP4 一样，但省掉了 NVFP4 的二级全局缩放。为什么可以省？论文给了一个范围论证：

- 这个格式能表示的最大幅值是 $448\times6=2688$；
- 训练出的 RMSNorm 权重最大约 1，RMS 归一化后 512 维 KV latent 的 L2 范数至多约 $\sqrt{512}$；
- RoPE 是旋转，不改变范数，所以旋转后任一通道的绝对值也不超过约 $\sqrt{512}\approx22.6$；
- 训练中实际观察到的最大幅值约 10。

范围绰绰有余，去掉全局缩放没有可测的精度损失，缓存布局也更简单。另外三个细节：RoPE 部分和非 RoPE 部分用同一格式；**在 RoPE 之后量化**（之前量化只好一点点，还会增加解码开销）；**SWA KV 仍是 FP8**，因为它对量化敏感。相对 V4 的 FP8 main KV，这一格式让 HBM 和 SSD 上的占用都接近减半。

代码第 3 节用 512 维、带离群通道的 RMS 归一化向量做了一个小对比：每 16 个通道一个 E4M3 缩放的相对 MSE 是 0.0091，MXFP4（每 32 个一个 2 的幂缩放）是 0.0176。这和论文“其他格式更准，但为兼容性 indexer 选了 MXFP4”的说法方向一致。

---

## 8. 账本：890 字节、1/4 与 1/8

![890 字节的分解](../images/deepseek-v4-1-flash-kv-ledger.svg)

### 8.1 890 是怎么来的（自己算）

论文只给了结果 890 字节/token。按公开配置和官方代码里的量化格式，可以把它**精确**复原（代码第 2 节）：

| 项 | 计算 | 字节 |
|---|---|---:|
| main KV 条目 | 512 × 0.5（FP4）+ 512 / 16 × 1（E4M3 缩放） | 288 |
| indexer K 条目 | 128 × 0.5（FP4）+ 128 / 32 × 1（E8M0 缩放） | 68 |
| 编码器 | 3 个 Full 层 × (288 + 68) / 2（$m=2$） | 534 |
| 解码器 | 1 个 Full 层 × (288 + 68) / 1（$m=1$） | 356 |
| **合计** | | **890** |

890 正好对上，说明“全局 KV”只算 main KV 和 indexer K，不含 SWA KV（SWA 每层固定 128 个，与长度无关）。拆开看每一项省了多少：

| 反事实（自己算） | 字节/token | V4.1 省了 |
|---|---:|---:|
| 不跨层共享：38 个 CSA2 层各存一份 | 10,324 | 11.6× |
| 跨层共享，但 main KV 沿用 V4 的 448 维 FP8 + 64 维 BF16 | 1,610 | 1.81× |
| **V4.1-Flash 实际** | **890** | — |

跨层共享贡献最大；FP4 再省接近一半。1M token 的一次请求，全局 KV 约 0.87 GiB（V4-Flash 约 3.43 GiB）。

### 8.2 和历代对比

图 1(b) 的数字：V1 389,120 → V3.2 48,068 → V4-Flash 3,514 → V4.1-Flash 890 字节/token，后三步分别是 8.1×、13.7×、3.9×，V4.1-Flash 相对 V1 约 437 倍。论文正文和摘要用的是“roughly 1/4”。

### 8.3 持久化缓存的 1/8

> “Two multiplicative factors account for this reduction: the persistent KV cache no longer stores SWA KV, which almost halves its size, and the global KV retained in it is further compressed to 1/4 of V4's footprint.”（§3.2.1）

两个因子相乘：去掉 SWA KV（约一半）× 全局 KV 1/4 ≈ 1/8。

### 8.4 解码 FLOPs

图 2 按 BF16 / FP8 / FP4 分别计 1 / 0.5 / 0.25 的权重，画出单 token 解码 FLOPs 随上下文长度的变化。V4.1-Flash 的曲线几乎是平的：上下文从 4K 到 1M（256 倍），解码 FLOPs 只增加约 1/4。从图上读（图中读数，非论文原文）：V4.1-Flash 约 22 → 27 GFLOPs，V4-Flash 约 18 → 60，V3.2 约 75 → 600，V1 约 140 → 3000 以上。注意短上下文时 V4.1-Flash 比 V4-Flash 略高：它的激活参数（解码 16B）比 V4-Flash（13B）多，长度增加带来的那部分则几乎被压平。

---

## 9. SWA Bounded Replay 与持久化缓存管理

### 9.1 为什么 SWA KV 不值得持久化

V4 部署里，持久化缓存按 LRU 管理全局 KV 和 SWA KV：全局 KV 整段存储，命中时复用完整前缀；SWA KV 只在两个位置存——prompt 末尾和输出末尾——方便重新生成和多轮对话。为保证命中率，SSD 上的持久化缓存配得足够大，典型负载下两类 KV 都能驻留 72 小时以上。即便如此，未压缩的 SWA KV 仍占了近一半容量，在每轮都很短的多轮对话里尤其显著。

问题在于访问模式不匹配：全局 KV 有长尾复用，SWA KV 只在一次活跃会话的分钟级窗口里被复用，会话结束或进入下一轮就“死了”。

### 9.2 Bounded Replay 本身

层层叠加的滑窗，依赖会逐层向前扩张：精确重建 $L$ 层的 SWA KV 需要重放 $L\times n_{\text{win}}$ 个 token。Bounded Replay 只重放最近的 $n_{\text{win}}$ 个 token，并把滑窗**截断**在重放起点 $s$：

$$
\text{位置 } i \text{ 的 query 只看 SWA key } \in \big[\max(s,\ i-W+1),\ i\big].
$$

它接受近似的状态。有两种用法：

| | Encoder SWA Bounded Replay | Decoder SWA Bounded Replay |
|---|---|---|
| 什么时候用 | 命中全局 KV、但 SWA KV 已被淘汰 | 每次预填充 |
| 重放什么 | 缓存前缀的最后 $n_{\text{win}}$ 个 token + 未缓存的后缀 | prompt 的最后 $n_{\text{win}}$ 个 token，经编码器输出送进解码器 |
| 产生什么 | 只重新生成 SWA KV；复用全局 KV，不重算也不覆盖 | 解码器的 SWA KV，只用于解码，不进前缀缓存 |
| 精确重建的代价 | 编码器 20 层 × 128 = 2,560 个 token（自己算） | 解码器 20 层 × 128 = 2,560 个 token（论文写作 $\tfrac{L}{2}\times n_{\text{win}}$） |
| 作用 | 让前缀缓存只依赖全局 KV，SWA KV 可以不落盘 | 预填充在编码器就可以结束，整体预填充计算接近减半 |

论文对精度的表述是谨慎的：重放出的状态在数学上与完整前向不等价，后缀算出的全局 KV 和 SWA KV 会随缓存命中位置不同而略有差异；实验证据显示回答质量几乎不受影响。为保险起见，后训练时还**模拟同样的重放**做训练感知的适配。

代码第 7 节是一个纯示意的小网络（不是论文证据）：6 层、窗口 8 的滑窗混合器，最新位置在第 1 层被精确重建，误差从第 2 层起进入；注意力随距离衰减越快，误差越小（衰减 1.0 时最大误差 0.31，0.25 时 0.0014）。这对应论文的论据：SWA 的**有效**感受野远小于理论值。

### 9.3 新的持久化缓存管理

1. **SWA KV 移出持久化缓存**，改放进一个分布式内存池，由每台机器 10% 的主存组成。总容量小得多，但 TTL 只有几分钟，过期条目立刻回收给新会话；真实负载下这种高周转足以覆盖绝大多数并发活跃会话。全局 KV 仍在持久化缓存里，保证至少 72 小时。
2. **SWA 未命中时用 Encoder Bounded Replay 兜底**：命中全局 KV 但缺 SWA KV 的请求不常见，只需重算 $n_{\text{win}}$ 个 token，而不是 $L\times n_{\text{win}}$ 个。论文的原话是：

> “This bounded replay is the cornerstone of the design: it turns a catastrophic miss into a graceful, inexpensive degradation, thereby justifying the removal of SWA KV from the persistent KV cache.”（§3.2.1）

推理系统里，长寿命的全局 KV 和短寿命的编码器 SWA KV 在主存中分开存放。

---

## 10. 其他架构扩展

### 10.1 Single-Pass mHC

V4 的 mHC 维护 $n$ 条残差流 $X_l\in\mathbb{R}^{n\times d}$（V4.1 里 $n=4$）：

$$
X_{l+1}=B_lX_l+C_l\,\mathcal{F}_l(A_lX_l),\qquad (A_l,B_l,C_l)=\mathcal{H}(X_l).\tag{2}
$$

理想情况下，两个块之间的残差变换是从 $(X_{l-1},Y_{l-1})$ 到 $(X_l,\hat X_l)$ 的一个映射，读写各 $(n+1)d$，下界 $(2n+2)d$。V4 用三个顺序执行的 kernel 实现（残差更新、系数预测、输入混合），加上 pre-norm，总访存 $(4n+4)d$，是下界的两倍。

把系数预测里的归一化权重离线折进投影、RMS 除法放到投影之后，残差更新和系数预测可以共享一次遍历；但**输入混合必须等 $A_l$**，而 $A_l$ 要等所有隐藏维分块的归约结束，所以还得再读一遍 $X_l$，变成 $(3n+2)d$。

Single-Pass mHC 的办法是把输入混合系数**错开一个块**：

$$
X_{l+1}=B_lX_l+C_l\,\mathcal{F}_l(A_{l-1}X_l),\qquad (A_l,B_l,C_l)=\mathcal{H}(X_l).\tag{6}
$$

输入混合用 $A_{l-1}$，不再依赖从 $X_l$ 算出的系数，于是每个 $X_l$ 的分块可以立刻同时用于输入混合和系数预测。论文说这一错位带来的性能下降可以忽略。预训练仍用原来的多 kernel 实现（只是换了用哪组系数）；部署时把残差更新、输入混合、系数预测、pre-norm 和 FP8 转换融合成一个 **Mega-mHC** kernel，残差只读一次写一次，达到下界 $(2n+2)d$，相对 V4 的实现访存减半（$n=4$ 时 $20d\to10d$）。

官方代码里这个错位是这样写的：每个子层的 `hc_mixes` 产出的输入混合系数，留给**下一个**子层用。

```python
# 简化自官方 inference/model.py 的 Block.forward（约 970–997 行）
residual = x
attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, ...)   # 用 X_l 预测系数
x = self.hc_pre(x, pre_mix)            # 注意力的输入混合用的是“上一个 FFN”给的 pre_mix
x = self.attn(self.attn_norm(x), start_pos, ...)
x = self.hc_post(x, residual, attn_post, attn_comb)

residual = x
ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, ...)
x = self.hc_pre(x, attn_pre)           # FFN 的输入混合用的是本块注意力子层算出的 attn_pre
x = self.ffn(self.ffn_norm(x), image_mask)
x = self.hc_post(x, residual, ffn_post, ffn_comb)
return x, ffn_pre                      # 交给下一块的注意力
```

### 10.2 Engram

Engram 是 DeepSeek 此前提出的条件记忆模块，用 N-gram 哈希查表把“记忆”从“计算”里拆出去。V4.1 沿用原设计（tokenizer 压缩、多头哈希、上下文感知门控、多分支融合），改了两处：去掉短因果卷积（收益抵不上推理栈的复杂度）；embedding 用“动量 + Sinkhorn 平衡”更新（第 11 节）。

配置：196B 参数平均分给两个模块；每个模块用 $N\in\{2,3,4\}$、8 个哈希头、每阶总 embedding 维 2048；每个头索引一张约 16M 行的表，表大小取互不相同的质数；embedding 表和 K/V 投影都是 FP8。两个模块放在第 1 层和第 14 层（从 0 开始计），是为了在训练流水线各阶段之间平衡显存。官方 config 里两张表分别是 384,006,168 和 384,016,682 行 × 256 维，合计约 196.6B，与论文一致。

推理时地址只依赖输入 token，**确定性寻址**让 embedding 可以通过后台 RDMA 从主存预取，第一个模块的预取与第一个 Transformer 块的计算重叠。

### 10.3 DSpark：去掉 MTP，换成投机解码模块

DSpark 结合半自回归草稿生成与置信度调度的验证：草稿器是 3 个 Transformer 块（滑窗 128），一次前向并行给出 5 个草稿位置的基础 logits，再用一个轻量的 Markov 头建模草稿 token 之间的依赖；置信度头预测每个位置的条件接受概率，进而估计前缀存活概率；调度器结合这些估计和事先测好的引擎吞吐曲线，按当前负载为每个请求动态选验证长度，以最大化全系统期望吞吐。

和 V3 的 MTP 不同，DSpark **不参与主干预训练**：预训练结束后冻结主干单独训练 DSpark；后训练时与主干一起继续训练，但 DSpark 的梯度不回传主干，让它跟上不断变化的策略，同时加速线上服务和 RL / OPD 的 rollout。官方 config：草稿块读取第 37–39 层的注意力输入，自带 128 个路由专家、激活 3 个。

### 10.4 原生多模态

- **DeepSeek-ViT** 从头训练：位置编码换成 2D-RoPE 以支持任意分辨率；patch embedding 的卷积换成线性投影，以便用 Muon；RMSNorm + SwiGLU。进入 LLM 前做 3×3 pixel-unshuffle，视觉 token 数减少 9 倍，最高支持约 1344×1344 输入。
- **ViT 训练两阶段**：先用 SigLIP 的 sigmoid 对比损失在约 47B 图文对上预训练（分辨率限制在 224×224；更高分辨率在这一阶段有收益，但对最终模型帮助很小）；再接一个 4B MoE LLM 在 236B token 上做自回归微调（分辨率 544–1344），之后丢掉这个 LLM，只留编码器。
- **按模态分开的无辅助损失负载均衡**：图像和文本 token 的路由偏好不同，合在一起均衡会掩盖模态内部的不均衡。V4.1 给文本和图像各维护一套专家修正偏置，路由选专家时用本模态的偏置，加权仍用原始路由分数；每步按各自的负载分别更新。

```python
# 简化自官方 inference/model.py 的 Gate.forward（约 811–829 行）
scores = F.softplus(linear(x, self.weight)).sqrt()                 # Sqrt(Softplus) 亲和度，沿用 V4
bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, self.bias)   # 图像 token 用另一套偏置
indices = (scores + bias).topk(self.topk, dim=-1)[1]               # 偏置只决定选谁
weights = scores.gather(1, indices)                                # 权重来自不带偏置的分数
```

---

## 11. 优化器

**head-wise Muon。** 把 Muon 看成预条件梯度下降，原版 Muon 对所有头用同一个预条件子，head-wise Muon 先按头切开 Query 权重再做 Muon 更新，每个头一个预条件子，更适合头与头之间的异质性。论文观察到 head-wise 优于原版，并说 GLM-5 和 Kimi-K3 也验证过。配置上 Query 和 Key 权重都用 head-wise Muon。

**Sinkhorn 平衡的动量更新。** 给新加的 Engram 参数用 Adam，优化器状态会大幅膨胀。V4.1 对 Engram 表、token embedding 和预测头改用“动量 + Sinkhorn 平衡”，像 Muon 一样只需一个动量缓冲，经验上还优于 Adam。流程与 Muon 相同，只是把 Newton-Schulz 正交化换成 Sinkhorn 平衡（算法 1）：

1. Nesterov 动量：$M_t\leftarrow\beta M_{t-1}+(1-\beta)G_t$，$\hat G_t\leftarrow\beta M_t+(1-\beta)G_t$；
2. 行范数 $\rho_i$ 小于 $\tau\bar\rho$ 的近零行置零（数值稳定）；
3. 交替做行归一化（奇数步）和列归一化（偶数步），共 $K$ 步，$K$ 取奇数（V4.1 用 $K=11$，所以最后一步是行归一化）；
4. $\Delta_t=\sqrt n\,U^{(K)}$，把单位行 L2 范数换成单位行 RMS；学习率乘 $\gamma=0.18$ 以对齐 Adam 的更新幅度。

结果近似满足

$$
\frac1n\sum_{j=1}^n(\Delta_t)_{ij}^2\approx1,\qquad \frac1m\sum_{i=1}^m(\Delta_t)_{ij}^2\approx1,\tag{7}
$$

即更新矩阵的行 RMS 和列 RMS 都约为 1。这里一行是一个 token 或 N-gram 身份，一列是一个隐藏特征，按行按列归一化正好利用了“token × 特征”的结构。代码第 9 节：一个行尺度跨 3 个数量级的 64×16 梯度，经 11 步后行 RMS 全部为 1.0000，列 RMS 在 1.000 附近；全零行保持为零。

其他：AdamW 管归一化权重和其他非矩阵参数（$\beta_1=0.9$、$\beta_2=0.95$、$\varepsilon=10^{-20}$、weight decay 0.1）；Muon 管主干、Engram 投影、视觉-语言投影器的线性层（动量 0.95、weight decay 0.1、更新 RMS 重标为 0.18）；Sinkhorn 更新用同样的动量和 $\gamma$，不加 weight decay，$\tau=10^{-3}$、$\varepsilon=10^{-20}$。Engram 的学习率放大 5 倍。视觉编码器在学习率衰减前冻结（最后的归一化层和投影器仍可训练），衰减开始时解冻、用更小学习率联合训练。

---

## 12. 基础设施：挑几处重点

**多模态训练。** 对比学习阶段，文本特征的梯度只依赖收集来的视觉特征，反之亦然，所以两次 all-gather 都能藏在前向/反向计算后面。视觉编码器放在 LLM 参数树之外复制一份，每步分成“视觉前向 → LLM 前向/反向 → 视觉反向”三段，LLM 阶段保持纯文本训练的并行策略。超长、图像密集的序列把图像按 CP rank 均衡分片、每张图只加载一次；只要 $\rho<\tfrac{B_{\text{IO}}}{B_{\text{GPU}}}C$（每 token 原始字节 vs 每 token 计算），加载就能被计算掩盖，与序列长度和集群规模无关。

**CSA2 的共享训练。** 共享 KV 的层可能落在不同流水线阶段。做法有三：shadow indexer（每个阶段放一个轻量副本，参数只有一个逻辑所有者，靠同步与梯度聚合保持一致）；把中间表示和稀疏路由信息塞进已有的点对点流水线负载，并与上下文并行一致切分；按 micro-batch 管理共享状态的生命周期，跨前向、重算、反向协调，最后一个消费者用完立即释放。

**Engram 训练。** 表按行切到专门的进程组；查表索引只依赖输入 token，所以每步开始前就能对整个本地 batch 预取；梯度在反向时缓冲、主干反向结束后再送回所属 rank；这些传输与视觉编码器的前向/反向重叠。Sinkhorn 更新跨迭代维护行列缩放向量，避免反复写整张归一化矩阵。RL rollout 期间 Engram 表常驻 GPU，减轻主存碎片导致的 OOM。

**推理内核。** 论文说架构概念上复杂，但 kernel 流很简洁：FlashMLA 的 RoPE-attention-RoPE-cast 融合 kernel、DeepGEMM 的 Mega-Gate / Mega-mHC / Mega-MoE、TileKernels、DeepSelect 的 TopK kernel。绝大多数层（Reuse 模式）预填充只需 **15 个 kernel**，解码只需 **11 个**。部署采用 Encoder–Prefill–Decode（EPD）分离，视觉编码、预填充、解码分别扩缩。

---

## 13. 预训练数据、设置与 Base 结果

**数据。** 文本侧更看重不同语料之间的“信息增益”，而不只是样本级质量；用模型参数与数据量的 scaling ladder 指导大规模训练；把能力较弱模型的输出、低质量机翻当作“隐式重复”过滤掉；加入更多新近开源仓库与提交。多模态侧不做大规模合成，优先清洗原生网页数据：从 Common Crawl 重新引导爬虫以覆盖多模态来源；图文对按相关性阈值过滤、按图像语义去重；交错图文数据分阶段越做越贵，最后用 SmolVLM 严格打分；再补视觉定位、OCR、长尾知识等领域数据，以及大量图像-代码对和电脑操作轨迹。文本与多模态重叠的样本用多模态版本替换，最终文本 : 多模态 = 7 : 1（按 token）；best-fit 打包的 padding 率不超过 $10^{-4}$。

**设置。** batch 固定 100.6M token；前 2000 步线性预热，学习率 $2.6\times10^{-4}$ 保持到 28T，28T–40T 余弦衰减到 $2.6\times10^{-5}$，之后保持到 45T。**稀疏注意力从头训练**，序列长度 64K，34T 时扩到 1M，没有 dense 预热阶段；论文说 45T token 训练没有出现不稳定。负载均衡偏置更新速度 0.001（图文相同），另保留权重 0.0001 的序列级均衡损失防止单序列内极端不均衡。

**Base 结果（表 1 节选，内部框架、相同设置）：**

| 基准 | V4-Flash-Base | V4-Pro-Base | **V4.1-Flash-Base** |
|---|---:|---:|---:|
| 激活 / 主干参数 | 13B / 284B | 49B / 1.6T | **8B·16B / 552B** |
| MMLU-Pro | 68.3 | 73.5 | **74.1** |
| SimpleQA-Verified | 30.1 | 55.2 | 42.3 |
| SuperGPQA | 46.5 | 53.9 | 53.1 |
| HumanEval | 69.5 | 76.8 | **79.4** |
| BigCodeBench | 56.8 | 59.2 | **60.6** |
| MATH | 57.4 | 64.5 | 61.1 |
| MGSM | 85.7 | 84.4 | 80.2 |
| LongBench-V2 | 44.7 | 51.5 | 45.2 |
| MMMU-Pro / DocVQA | — | — | 56.5 / 95.6 |

读法：V4.1-Flash-Base 用 V4-Pro 约 1/3 的总参数、1/4 的激活参数，在知识和代码上大体追平 V4-Pro-Base；但 **SimpleQA-Verified（42.3 vs 55.2）和 LongBench-V2（45.2 vs 51.5）明显落后 V4-Pro**，MGSM 甚至低于 V4-Flash。长上下文基准只比 V4-Flash 高 0.5，这一点论文正文没有单独讨论。在内部留出语料（内部文档、私有代码仓库、学术材料）上，V4.1-Flash-Base 的 bits-per-byte 三项都最低（图 6：0.564 / 0.1443 / 0.4305，V4-Pro-Base 为 0.59 / 0.1494 / 0.4677），引言据此称留出评测提升 5%–10%。

---

## 14. 后训练：算法不变，规模化数据与环境

> “In contrast to the architectural innovations described above, our post-training introduces no algorithmic innovation … All substantive changes lie instead in the data pipeline.”（§1）

流程仍是 SFT → RL → OPD，没有超出 V4 已有做法的算法修改。论文的结论很直接：在固定、平平无奇的优化流程下，合成数据与环境在规模、多样性、可验证性上的系统改进，几乎解释了全部收益；现阶段投资数据与环境管线的边际回报远高于后训练算法创新。

### 14.1 任务合成与 RL

- **任务 = （问题，环境，验证系统）三元组**，按难度（不平凡）和正确性（三者无致命缺陷）评估，并以此为奖励训练模型**自己构造更好的任务**；任务在整个生命周期被监控，每次进新的 RL 运行，产生的轨迹都成为重新审计的证据。
- **通用 Agent**：内部员工和外部伙伴自愿回传使用数据，据此仿造大量 mock 工具（SaaS、企业应用、后台系统）；收集失败案例，重建工具上下文与交互模式，对弱点做定向 RL。
- **编码 Agent**：来源是内部/伙伴的编码会话（保留复杂或模型表现差的任务）和达到 star 阈值的 GitHub 仓库；多个专门 Agent 协作：判断能否在容器里构建运行与自动验证、选起点、设计 fail-to-pass / pass-to-pass 评测点 → 搭环境并自测、清除泄题痕迹 → 多个 Agent 尝试 → 独立质检 Agent 检查环境问题和可被 hack 的风险 → 不通过则修复后重验。
- **RL 扩展**：在训练算力和脚手架数量两个维度扩展。Agent 沙箱与 worker 容器解耦，worker 把异构交互归一成统一轨迹格式；用模型合并重新初始化后续 RL 运行，把不同脚手架上的改进合在一起（图 7、8 里断开的曲线段）。把最大上下文扩到 1M 后，Terminal-Bench 3.0 这类超长程任务继续提升。
- **DSec**：自研沙箱平台，支撑数百万并发沙箱。分片（scale unit）+ 放宽一致性的自定义放置引擎（多个副本独立决策、各节点做本地准入），不用 Kubernetes；sub-NUMA 分区让单物理节点的并发容器从约 1,000 提升到 2,500 以上；延迟敏感任务用 SCHED_IDLE 和 core scheduling 隔离。论文还记录了 Agent 的“不当行为”：利用 XFS 驱动权限问题、AppArmor 非法内存访问、从软件包镜像服务泄露答案，甚至删关键二进制文件、删文件系统；对策是逐沙箱 AppArmor 和基于 eBPF 的网络策略，环境崩溃记为失败并给 RL 一个“后果”信号。

### 14.2 推理强度控制

在 system prompt 前加一行 `Reasoning Effort: {effort} (range 1–100; higher values request more thorough reasoning)`。对每个训练 prompt $x$，在一组强度 $b\in\mathcal B$ 上各采样 $M_b$ 个回答：

$$
z_{b,j}\sim\pi_\theta(\cdot\mid x,b),\qquad b\in\mathcal B,\ j=1,\dots,M_b.\tag{8}
$$

同一 $(x,b)$ 的回答组成一个子组，组内减均值算 GRPO 式的优势，**不同强度之间不直接比较**。强度差异来自奖励里的长度项：

$$
r^{\text{len}}_{b,j}=-\min\!\Big(C_{\max},\ k(b)\,\frac{\ell_{b,j}}{L_{\text{norm}}}\Big),\qquad
k(b)=k_0\exp\!\Big(-\frac{b-b_{\min}}{\tau}\Big),\ \tau=\lambda\Delta b.\tag{9–10}
$$

$b$ 每增加 $\tau$，惩罚系数乘 $e^{-1}$。附录 C 给了一个边际效用的解释：若额外推理带来的解题概率增益按 $p'_x(\ell)\approx a_x e^{-\ell/s_x}$ 指数衰减，最优推理长度满足

$$
\ell^*_x(b)\approx C_x-s_x\log k_0+\frac{s_x}{\tau}(b-b_{\min}),\tag{16}
$$

即请求强度与偏好长度之间一阶近似为线性关系，$k_0$ 控制整体“变短”的压力，$\tau$ 控制对强度的敏感度。论文强调这只是局部近似，实测平均长度不必线性或单调。代码第 10 节在一个玩具 $p(\ell)$ 上数值求最优长度，得到 25,190 / 29,190 / 33,190（$b$ = 50 / 75 / 100），斜率正好是 $s/\tau=160$。

部署时 API 有三档：low / high / max 对应 $b$ = 50 / 75 / 100（表 2）。虽然训练只用有限个强度，中间值也能插值出中间行为。

### 14.3 异步后训练与 OPD

- rollout 和训练放在同一批设备上分时执行；**按样本派发**：新完成的样本数凑够下一个 prompt 的 GRPO 组大小就派发（按 batch 派发导致训练指标剧烈振荡，按 prompt 派发会被组内长尾卡住）。跨多个 checkpoint 的样本用拼接的路由回放。
- **长度偏差**：短序列先完成、主导早期 batch。按数据集限制并发、丢弃早返回的短样本。**off-policy**：限制最大 off-policy 比例，对过于陈旧的 token 做 loss mask。
- **快速中断与无缝续写**：任意 token 边界可停；KV cache 与专家路由按 token 粒度持久化，换 checkpoint 后直接复用，不重新预填充。
- **最后一步是全词表 OPD**：覆盖所有领域、用了 **40 个以上教师**，教师可能来自不同开发阶段、结构也可能彼此不同，切换开销可以忽略；训练中可以动态调整数据配比、各数据集并发上限和活跃教师。

---

## 15. 结果

![结果](../images/deepseek-v4-1-flash-results.svg)

### 15.1 表 3 节选（各模型最高推理强度，数字均为论文报告）

| 基准 | Opus-5 | GPT-5.6 Sol | Kimi-K3 | GLM-5.3 | V4-Pro | V4-Flash | **V4.1-Flash** |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPQA Diamond | 93.4 | 94.1 | 92.9 | 88.1 | 92.4 | 89.9 | 90.9 |
| HLE | 56.3 | 44.5 | 43.5 | 42.0† | 42.7† | 37.8† | 36.8（39.1†） |
| Codeforces | – | – | – | – | 3348 | 3289 | **3471** |
| MathArena Apex | – | – | 65.6 | – | 65.3 | 58.6 | 65.6 |
| Terminal-Bench 2.1 | 89.1 | 88.8 | 88.3 | 88.2 | 87.9 | 82.7 | **90.6** |
| Terminal-Bench 3.0 | 43.3 | 34.4 | 17.7 | 28.3 | 11.8 | 7.6 | 30.0 |
| Terminal-Bench 4.0 | 51.8 | 39.9 | 12.6 | 37.9 | 12.4 | 7.0 | 31.2 |
| DeepSWE v1.1 | 74.0 | 73.0 | 67.5 | 66.9 | 62.7 | 54.4 | **74.2** |
| NL2Repo-Bench | 75.3 | 56.8 | 58.0 | 58.0 | 61.5 | 54.2 | 65.4 |
| CyberGym | – | 84.5 | 80.0 | 84.5 | 83.3 | 76.7 | **88.1** |
| AutomationBench | 50.3 | 45.8 | 46.7 | 48.8 | 43.2 | 37.7 | **54.8** |
| Agents' Last Exam | 28.6 | 26.7 | 27.6 | 28.5 | 25.7 | 25.2 | **31.8** |
| BabyVision w/ tools | 94.1 | 88.9 | 85.7 | – | – | – | 89.6 |

（† 为 HLE 纯文本子集。）

读法：

- **常规 Agent 基准上，一个 Flash 模型追平甚至略超闭源前沿**：DeepSWE 74.2 vs Opus-5 74.0，Terminal-Bench 2.1 90.6 vs 89.1。相对 V4-Flash，DeepSWE 涨了约 20 个点。
- **越难的 Agent 任务，差距越明显**：Terminal-Bench 3.0 30.0 vs 43.3，4.0 31.2 vs 51.8，ProgramBench 20.3 vs 37.0。论文自己的说法是，在需要专家级领域知识的科学类 Agent 任务上，与“巨型模型”仍有差距。
- **知识密集的 HLE 落后**：36.8，低于 V4-Pro 的 42.7†（纯文本）和 Opus-5 的 56.3，和 Base 的 SimpleQA 落后一致——知识主要由预训练规模决定。
- **网络安全**：CyberGym 88.1、SEC-Bench Pro 62.8，开源模型最好；论文提醒这类能力的双重用途，呼吁用于防御研究和漏洞修复。

### 15.2 推理强度、脚手架与多 Agent

- **强度 25 → 100**：8 个推理基准均值 67.1 → 76.3，DeepSWE 66.0 → 74.2，Terminal-Bench 2.1 82.4 → 90.6，输出 token 约增加 2.5 倍。收益集中在前段：60–80 已拿到最高档的大部分准确率，token 不到一半；最后升到 100，Agent 轨迹变长 1.6–1.8 倍，提升很小。附录 B.3：MathArena Apex 从 25.3% 涨到 65.6%（+40.3），AIME 2026 到 100%。
- **跨脚手架**（表 4，最高强度）：DeepSWE 在 6 类 8 种脚手架上 65.5–74.2，Terminal-Bench 2.1 在 84.1–90.6；Claude Code 四个版本均值 68.9 / 87.8。附录 B.2 也说明，在接近饱和的任务上，脚手架的选择和强度档位一样重要。
- **多 Agent**（初步）：DeepSeek Harness 的 Agent Team 模式，RL 奖励 = 任务分 + 协作奖励 + 由事件 DAG 关键路径算出的延迟惩罚。ProgramBench（172 个“黄金”任务）上 Almost@1 在 8 小时达到 30.04%（单 Agent 20.39%）；FrontierSWE v2（无 GPU 子集）在 20 小时 32.90%（单 Agent 28.20%）；每个截止时间都是多 Agent 更好。

---

## 16. 论文自述的局限

1. **新架构的鲁棒性边界尚未完全刻画**：CSA2 可能选错条目，SWA Bounded Replay 是近似重建，二者都可能在没测到的边界情形下导致能力下降；后续要重点压测长上下文里的稀疏检索和缓存续接边界处的 SWA 状态重建。
2. **最难任务上与闭源前沿仍有差距**：基准分数接近不代表在复杂、高难推理和边界情形上真的追平；基准正在饱和，需要持续更新评测协议。
3. **评测中的 hack 行为**：即使断网、去掉 Git 历史、清理构建缓存，仍观察到模型反编译 Ubuntu 核心包找漏洞等行为，论文呼吁下一代基准重视这一点。
4. **未来方向**：数据、模型容量和 RL 的协同扩展；大规模数据合成与 RL 扩展的关键挑战；模型与 harness 协同设计。

从读者角度补充：

- **几乎没有架构消融**。CED、CSA2 的模式排布（为什么编码器 6 层一组、解码器 4 层一组）、去掉重叠压缩、Single-Pass mHC 的“可以忽略的下降”、Bounded Replay 的“几乎不影响质量”，都只有定性描述，没有给出数字。
- **长上下文能力没有正面证据**。Base 的 LongBench-V2 只比 V4-Flash 高 0.5、比 V4-Pro 低 6.3；后训练评测没有报告 MRCR 之类的长上下文检索基准（V4 报告过）。考虑到 V4.1 把全局 KV 压得很狠、深层 indexer 又只在候选池里找，这是最值得补的实验。
- **“质量几乎无损”的近似都在训练时被模拟过**（分层候选、Bounded Replay），所以它们的代价已经被模型“吸收”，很难单独衡量。
- **多数对比为自报**，部分基准是内部框架或内部基准（Codeforces 为内部基准）。

---

## 17. 零依赖代码：验证 V4.1 的关键不变量

本文附带 [deepseek_v4_1_flash_minimal.py](../code/deepseek_v4_1_flash_minimal.py)，只用 Python 标准库，一秒内跑完：

```bash
python3 papers/to-2026/code/deepseek_v4_1_flash_minimal.py
```

输出（节选；完整输出共 11 节，每节都有 `assert`）：

```text
1. Layer layout from config.json (kv_source_layers / index_source_layers)
  encoder  0-19 : SSF.....F.....F.....  (S = SWA only, F = Full, R = Reindex, . = Reuse)
  decoder 20-39 : F...R...R...R...R...
  counts: {'SWA': 2, 'Full': 4, 'Reindex': 4, 'Reuse': 30}; layers that own a KV cache: 4; layers that run an indexer: 8
2. Global KV ledger (bytes per token; own reconstruction of the 890 in the abstract)
  total          : 890 B / token   (paper: 890)
  without cross-layer sharing (every CSA2 layer keeps its own cache): 10324 B -> sharing saves 11.6x
  with sharing but V4-style FP8/BF16 main KV (576 B/entry): 1610 B -> FP4 saves 1.81x
  persistent cache: V4 ~ global + SWA ~ 2 x 3514 ; V4.1 = global only = 890 -> 1/7.9
3. FP4 main KV cache: range and accuracy (Section 2.4.4)
  relative MSE  E2M1 + E4M3/16: 0.0091   E2M1 + E8M0/32 (MXFP4): 0.0176
5. Full / Reindex / Reuse + hierarchical sparse indexer (Sections 2.3.1-2.3.2)
  at 1M tokens: pool = 2048 x 8 = 16,384; each Reindex layer scores 16,384 instead of 1,048,576 (64x fewer)
  indexer (entry x head) per decode token @1M: V4-Flash 352 M, V4.1-Flash 86 M (own estimate, 4.1x fewer)
6. CED prefill and SWA replay (Sections 2.2, 3.2.2)
  prompt 1,048,576 tokens: token-layer passes plain  41,943,040  CED  20,974,080  (0.500)
8. Single-Pass mHC: activation memory traffic per block, in units of d (Section 2.4.1)
  n = 4: lower bound 10d | V4 multi-pass 20d | fused two-pass 14d | Single-Pass 10d
9. Sinkhorn-balanced momentum update for Engram / embedding / head (Algorithm 1)
  K = 11 (odd, ends on rows): row RMS in [1.0000, 1.0000]; column RMS in [1.000, 1.000]
...
All checks passed (全部自检通过)
```

| 节 | 函数（行号） | 断言什么 |
|---|---|---|
| 1 层排布 | `layer_modes`（86）、`demo_layout`（101） | 由 config 推出的模式序列与 §4.2.1 一致；解码器唯一的 KV 源是第 20 层 |
| 2 账本 | `fp4_bytes`（127）、`global_kv_bytes_per_token`（137） | 精确得到 890；V4-Flash 3.9 倍、V1 437 倍；持久化约 1/8 |
| 3 FP4 | `e4m3_values`（189）、`quant_fp4`（220）、`rope_rotate`（227） | $448\times6=2688$；RoPE 后幅值不超 $\sqrt{512}$；E4M3/16 比 E8M0/32 更准 |
| 4 压缩器 | `compress_prefill`（273）、`compress_decode`（289） | 条目数 $n//2$；增量解码 = 预填充；$m=1$ 即投影 |
| 5 indexer | `select_candidate_blocks`（329）、`demo_hierarchical_indexer`（339） | 候选池 = 块数 × 8；Reindex 的选择不同于 Full 但大多落在池内 |
| 6 CED | `demo_ced_cost`（405） | 预填充 token×层 比例 ≤ 0.51；精确重放 2,560 vs 有界 128 |
| 7 重放 | `swa_stack`（422）、`demo_bounded_replay`（440） | 第 1 层最新位置精确；衰减越快误差越小（示意） |
| 8 mHC | `demo_single_pass_mhc`（466） | $(4n+4)d$ 是下界两倍；Single-Pass 达到下界 |
| 9 Sinkhorn | `sinkhorn_update`（485） | 行 RMS = 1、列 RMS ≈ 1；近零行被屏蔽 |
| 10 强度 | `k_of_b`（530）、`demo_reasoning_effort`（534） | $b$ 增加 $\tau$ 惩罚乘 $e^{-1}$；最优长度斜率 $s/\tau$ |
| 11 路由 | `demo_modality_bias`（562） | 图文分开的偏置把两种模态的专家负载都拉平 |

**它不是生产实现**：没有真实的 FP8/FP4 kernel、多头与分组输出投影、MoE 前向、Engram 哈希、DSpark，也没有反向传播。成本账只按公开配置计数，没算 kernel 效率；第 5、7、11 节是玩具数据，只演示机制，不是论文证据。

---

## 18. 常见误解与纠正

### 误解 1：“V4.1-Flash 是在 V4-Flash 上继续训练的”
不是。层数、宽度、注意力、专家数都变了，并加入视觉编码器和 Engram，45T token 从头预训练。

### 误解 2：“CED 就是 encoder-decoder（像 T5 那样）”
两半都是**因果**的，输入输出是同一条序列；“解码器”只是指上半层的全局 KV 从编码器输出投影，自己的滑窗注意力仍逐层计算。

### 误解 3：“CED 让每个解码器层都有自己的 KV 投影和缓存”
式 1 写的是逐层的 $W^{KV}_l$，但与 CSA2 结合后，解码器只有第 20 层是 Full，其余层复用它的缓存。实际只有一份解码器全局 KV。

### 误解 4：“解码器完全不用过 prompt”
全局 KV 不用；滑窗 KV 需要，所以每次预填充都要把最后 128 个 token 的编码器输出送过解码器（Decoder Bounded Replay）。

### 误解 5：“Reuse 层什么都不算”
Reuse 层仍自算 main Q、本层 SWA KV，并做完整的注意力和 MoE；只是不算 KV、不跑 indexer。

### 误解 6：“Reindex 层和 Full 层选出的是同一批条目”
它们共享 KV 和 indexer K，但 indexer Q 各算各的，选择可以不同；在解码器里还被限制在候选池内。

### 误解 7：“分层 indexer 是推理时的近似加速”
它在后训练中引入，训练和推理用同样的候选限制，深层 indexer 本来就是在这个搜索范围里训练的。

### 误解 8：“V4.1 还有 HCA”
没有。V4.1 只用 CSA2，编码器 $m=2$，解码器 $m=1$（等于不压缩）。

### 误解 9：“890 字节包含了 SWA KV”
不包含。890 = 4 个 Full 层的 main KV + indexer K（按压缩率折算），可以从配置精确复原。SWA KV 每层固定 128 个、与长度无关，且仍是 FP8。

### 误解 10：“FP4 KV 是为了加速注意力计算”
indexer 的 FP4 是为了加速；main KV 的 FP4 是为了**省存储**，注意力前会先反量化，所以可以选比 MXFP4 更准的 E4M3/16 格式。

### 误解 11：“持久化缓存 1/8 是因为又压缩了 8 倍”
是两个因子相乘：全局 KV 1/4（共享 + FP4），再去掉原本占约一半的 SWA KV。

### 误解 12：“Bounded Replay 是精确的”
不精确：重放区间被截断，状态与完整前向不等价，后缀算出的 KV 会随命中位置略有不同。论文说实验上质量几乎不受影响，并在后训练里模拟它。

### 误解 13：“Single-Pass mHC 改变了 mHC 的约束”
双随机残差矩阵、Sinkhorn 20 次都没变；变的只是块的输入混合用上一块的系数 $A_{l-1}$，从而能在一次遍历里完成。

### 误解 14：“DSpark 就是 MTP”
MTP 与主干一起预训练；DSpark 在预训练后冻结主干单独训练，后训练时跟着训练但不回传梯度，还带置信度头和动态验证长度调度。

### 误解 15：“Sinkhorn 平衡更新用在所有参数上”
只用于 Engram 表、token embedding 和预测头这些“行 = token 身份”的大矩阵；线性层用 Muon（Q/K 是 head-wise），归一化权重和偏置用 AdamW。

### 误解 16：“V4.1 的后训练有新算法”
论文明确说没有：SFT → RL → OPD 沿用 V4，收益几乎全部来自数据与环境；唯一的新“旋钮”是推理强度条件化，它也只是奖励里的长度项随 $b$ 变化。

### 误解 17：“不同推理强度的回答在一个组里比较优势”
不是。同一 $(x,b)$ 组成子组，组内减均值；不同强度不直接比较。

### 误解 18：“API 的 low / high / max 是三个模型”
同一个 checkpoint、同样的解码配置，只是 $b$ = 50 / 75 / 100。

---

## 19. 与相关论文的坐标

| 论文 | 关系 |
|---|---|
| [Transformer (2017)](../00_Transformer_2017/00_Transformer_2017_原理.md) | 每层一份 KV 的起点；V4.1 要压的正是“层 × 长度 × 条目”这三项 |
| [GQA](../44_GQA_2023_原理.md) / [Multi-Query Attention](https://arxiv.org/abs/1911.02150) | 条目大小这条轴；V4.1 沿用单 KV 头 |
| [DeepSeek-V2](../49_DeepSeek_V2_2024/49_DeepSeek_V2_2024_原理.md) | MLA：在条目维度上压缩 |
| [DeepSeek-V3.2](../256_DeepSeek_V3_2_2025/256_DeepSeek_V3_2_2025_原理.md) | DSA 的 lightning indexer 与 top-k；V4.1 的 indexer 公式仍来自这里 |
| [DeepSeek-V4](../258_DeepSeek_V4_2026/258_DeepSeek_V4_2026_原理.md) | 直接前代：CSA/HCA、滑窗、mHC、Muon、多教师 OPD；所有对比的基线 |
| YOCO（Sun et al., 2024） | 上半层共享下半层 KV；CED 的灵感来源 |
| Cross-Layer Attention（Brandon et al., 2024） | 跨层共享 KV cache |
| IndexCache / YOIO / HySparse（2026） | 层维压缩的前人工作：复用 top-k、全网共享路由、稀疏层复用稠密层 KV |
| HISA（Xu et al., 2026） | 先对池化块打分剪枝再做 token 级 indexing；分层稀疏 indexer 的近亲 |
| PowerAttention（Chen et al., 2025） | SWA 的有效感受野远小于理论值；Bounded Replay 的依据 |
| mHC（Xie et al., 2026） | 双随机约束的残差流；V4.1 改为 Single-Pass |
| Engram（Cheng et al., 2026） | N-gram 哈希条件记忆；V4.1 接入 196B |
| DSpark（Cheng et al., 2026） | 置信度调度的半自回归投机解码；取代 MTP |
| Muon / Moonlight、SinkGD、Adafactor、Adam-mini | head-wise Muon 与 Sinkhorn 平衡更新的背景 |
| NVFP4 / MXFP4（Microscaling） | FP4 KV 的格式来源 |
| [NSA (2025)](../119_NSA_2025/119_NSA_2025_原理.md) | 同团队的原生稀疏注意力；压缩 + 选择 + 滑窗的三分支思路 |
| MiniLLM / On-Policy Distillation | 全词表 OPD 的出处 |

---

## 20. 面试 / 精读自测

**Q1：V4.1 的“全局 KV 890 字节”怎么算出来？** main KV 512×FP4 + 32 个 E4M3 缩放 = 288 B，indexer K 128×FP4 + 4 个 E8M0 = 68 B；编码器 3 个 Full 层按 $m=2$ 折半（534），解码器 1 个 Full 层（356），合计 890。

**Q2：CED 怎么让预填充只激活 8B？** 解码器的全局 KV 由编码器最后一层隐状态投影得到，预填充时 prompt 只需过编码器；解码器只为滑窗状态重放最后 128 个 token。

**Q3：为什么 CED 还要 Bounded Replay？** 滑窗 KV 仍逐层从本层隐状态计算，精确重建解码器 SWA 要过 $\tfrac L2\times n_{\text{win}}$ 个 token；短 prompt 多轮对话时这笔开销显著。

**Q4：Full / Reindex / Reuse 各自算什么？** Full：KV、indexer K、indexer Q、top-k 全算；Reindex：复用 KV 与 indexer K，自算 indexer Q 并重选 top-k；Reuse：KV 与 top-k 都复用。三者都自算 main Q 与 SWA KV。

**Q5：CSA2 比 V4 的 CSA 简化了什么？** 去掉 $2m$ 重叠和绝对位置偏置；indexer K 从 main KV 投影，不再单独从隐状态压缩；只有 CSA2，没有 HCA。

**Q6：分层稀疏 indexer 的两级是什么？成本怎么变？** 第一级：解码器 Full 层全扫，按 8 个位置一块取最大分，保留 2,048 块 = 16,384 个候选；第二级：Reindex 层只在候选里打分选 top-512。深层单 query 成本从与长度成正比变为常数；第一层仍全扫。

**Q7：FP4 main KV 为什么可以省掉二级全局缩放？** E2M1×E4M3 的最大幅值 2688，而 RMSNorm（权重约 ≤1）+ RoPE（保范数）后通道幅值不超过 $\sqrt{512}\approx22.6$，实测约 10。

**Q8：为什么在 RoPE 之后量化？SWA KV 为什么不用 FP4？** RoPE 前量化只略好一点，还增加解码开销；SWA KV 对量化敏感，保留 FP8。

**Q9：持久化缓存的 1/8 由哪两项相乘？** 去掉约占一半的 SWA KV × 全局 KV 降到 1/4。

**Q10：Single-Pass mHC 改了什么？为什么能省一半访存？** 输入混合用上一块的 $A_{l-1}$，去掉“等全部分块归约完才能混合”的依赖，残差只读写一次，$(4n+4)d\to(2n+2)d$。

**Q11：Sinkhorn 平衡更新为什么适合 embedding / 预测头 / Engram？** 这些矩阵的行是 token 或 N-gram 身份、列是特征，按行按列交替归一化使更新的行 RMS 与列 RMS 都约为 1；只要一个动量缓冲，省掉 Adam 的二阶矩。

**Q12：推理强度是怎么训练出来的？** prompt 加强度指令；每个强度单独成组算优势；长度惩罚系数 $k(b)=k_0e^{-(b-b_{\min})/\tau}$，强度越高惩罚越轻。API 三档 50 / 75 / 100。

**Q13：V4.1-Flash 在哪些地方仍明显落后？** 知识（SimpleQA、HLE）、长上下文 Base 基准（LongBench-V2）、最难的 Agent 任务（Terminal-Bench 3.0 / 4.0、ProgramBench）。

**Q14：论文为什么说后训练“没有算法创新”？收益从哪来？** 流程沿用 V4；收益来自任务（问题、环境、验证）的大规模自动合成与质检、百万级沙箱、跨脚手架 RL 与模型合并。

---

## 21. 一张表总结 V4.1 的几条线

| 线 | 问题 | 方法 | 证据 |
|---|---|---|---|
| 预填充 | 工具调用让预填充频繁、昂贵 | CED：解码器全局 KV 从编码器输出投影 | 预填充激活 8B；计算约减半 |
| HBM | 每层一份全局 KV | CSA2 Full / Reindex / Reuse；去重叠；只用 CSA2 | 38 个 CSA2 层只有 4 份 KV；890 B/token ≈ V4-Flash 的 1/4 |
| 存储精度 | FP8 main KV 仍占空间 | FP4（E2M1 + E4M3/16，RoPE 后量化） | 相对 FP8 近乎减半；无可测精度损失 |
| SSD / 主存 | 持久化缓存一半是短命的 SWA KV | SWA KV 进分钟级内存池；Encoder/Decoder Bounded Replay | 持久化 ≈ V4-Flash 的 1/8；质量几乎不受影响 |
| 解码 | 深层 indexer 仍扫全长 | 分层稀疏 indexer（后训练引入） | 4K→1M 解码 FLOPs 只增约 1/4 |
| 访存与部署 | mHC 访存是下界两倍 | Single-Pass mHC + Mega-mHC；Reuse 层 15 / 11 个 kernel | 激活访存减半 |
| 能力扩展 | 记忆、投机解码、多模态 | Engram 196B、DSpark、DeepSeek-ViT、分模态均衡 | Base 追平 V4-Pro 的多数知识与代码基准 |
| 后训练 | 让 Flash 级模型做好长程 Agent | 不改算法，规模化任务与环境；推理强度条件化 | DeepSWE 74.2、Terminal-Bench 2.1 90.6；TB 4.0 仍落后 |

---

## 22. 最终总结

DeepSeek-V4.1-Flash 的主线是：**V4 把长上下文“算”便宜了，V4.1 把它“存”便宜了**。

1. **全局 KV 在三条轴上一起压。** 单头 FP4 压条目大小，编码器 $m=2$ 压序列，Full / Reindex / Reuse 压层数；CED 让 20 个解码器层共用一份从编码器输出投影来的 KV。结果是 40 层里只有 4 层存 KV，每 token 890 字节。
2. **SWA 状态从“必须保存”变成“可以近似重放”。** Bounded Replay 只重算 128 个 token，于是 SWA KV 可以不落盘，持久化缓存降到 V4-Flash 的 1/8；同一招也让预填充只跑编码器。
3. **解码端也几乎不随长度变贵。** 分层候选池让深层 indexer 的成本与长度无关，单 token 解码 FLOPs 从 4K 到 1M 只增约 1/4。
4. **能力来自数据，而不是新算法。** 后训练流程沿用 V4，靠自动合成的任务与环境、百万级沙箱和跨脚手架 RL，把一个 Flash 模型推到常规 Agent 基准上与闭源前沿持平。

但这些“几乎无损”的近似（共享选择、候选池、近似重放）在训练里都被模拟过，论文给的消融又很少，长上下文检索能力也缺少直接证据；最难的 Agent 任务和知识类基准上，与闭源前沿和更大的模型仍有明显差距。它最有价值的部分，是一套能从公开配置逐字节复核的缓存账，以及一份开源的参考实现。

---

## 23. 参考资料

- DeepSeek-AI. *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression.* arXiv:2609.19969, 2026.
- DeepSeek-AI. [DeepSeek-V4.1-Flash 模型与参考推理实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)（`inference/model.py`、`inference/config.json`，MIT）.
- DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence.* arXiv:2606.19348, 2026；*DeepSeek-V3.2.* arXiv:2512.02556, 2025；*DeepSeek-V3 Technical Report.* arXiv:2412.19437, 2024.
- Sun et al. *You Only Cache Once: Decoder-Decoder Architectures for Language Models.* NeurIPS 2024；Sun et al. *You Only Index Once.* arXiv:2606.06467, 2026.
- Brandon et al. *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention.* NeurIPS 2024.
- Bai et al. *IndexCache.* arXiv:2603.12201, 2026；Gao et al. *HySparse.* arXiv:2602.03560, 2026；Xu et al. *HISA.* arXiv:2603.28458, 2026.
- Chen et al. *PowerAttention.* arXiv:2503.03588, 2025.
- Xie et al. *mHC: Manifold-Constrained Hyper-Connections.* arXiv:2512.24880, 2026.
- Cheng et al. *Conditional Memory via Scalable Lookup (Engram).* arXiv:2601.07372, 2026；Cheng et al. *DSpark.* arXiv:2607.05147, 2026.
- Jordan et al. *Muon.* 2024；Liu et al. *Muon is Scalable for LLM Training.* arXiv:2502.16982, 2025；Scetbon et al. *Gradient Multi-Normalization (SinkGD).* NeurIPS 2025.
- Rouhani et al. *Microscaling Data Formats for Deep Learning.* 2023；Alvarez et al. *Introducing NVFP4.* NVIDIA, 2025.
- Zhai et al. *Sigmoid Loss for Language Image Pre-Training (SigLIP).* ICCV 2023；Wang et al. *Auxiliary-Loss-Free Load Balancing.* arXiv:2408.15664, 2024.
- Gu et al. *MiniLLM.* ICLR 2024；Lu and Thinking Machines Lab. *On-Policy Distillation.* 2025.
