# DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression — 图解

## 论文信息

- 论文：[arXiv:2609.19969v1](https://arxiv.org/abs/2609.19969v1) · 本地 PDF：[DeepSeek-V4.1-Flash_Pushing_the_Limits_of_KV_Cache_Compression_arXiv_v1.pdf](../DeepSeek-V4.1-Flash_Pushing_the_Limits_of_KV_Cache_Compression_arXiv_v1.pdf)
- 配套导读：[DeepSeek-V4.1-Flash 原理导读](../201_DeepSeek_V4_1_Flash_2026_原理.md) · 故事版：[DeepSeek_V4_1_Flash_2026_storytelling.html](../DeepSeek_V4_1_Flash_2026_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 架构与 KV / 计算效率（CED、CSA2、分层稀疏 indexer、FP4 主 KV、SWA Bounded Replay、Single-Pass mHC、Engram、DSpark），橙 = 训练与后训练（优化器、数据与环境、RL、推理强度控制、OPD），灰 = DeepSeek-V4-Flash、更早的 DeepSeek 模型与其他对照模型，黑 = 中性流程与表格里的数值
- 数值取自 arXiv v1。标注“图中读数”的是从论文图上读出的近似值：第 5 页的单 token decode FLOPs 曲线（图 2，V4.1-Flash 约 22 → 27 GFLOPs，V4-Flash 约 18 → 60，V3.2 约 75 → 600，V1 约 140 → 3000，4K → 1M；中间各点同样是读数）。标注“自己算”的是按论文配置与官方推理代码推出来的，不是论文原文结论：每 token 890 字节的拆解（主 KV 288 B + indexer K 68 B，编码器 3 × 356 / 2 + 解码器 1 × 356，第 4 页；结果与论文完全吻合），不共享时 10,324 B、主 KV 用 FP8/BF16 时 1,610 B 及对应倍数（第 4 页），1M 请求的 0.87 / 3.43 GiB（第 4 页），1M 时 Reindex 层少打 64 倍的分、每个 decode token 的 indexer 工作量 352M vs 86M（第 3 页），40 层逐层模式与 4 Full / 4 Reindex / 30 Reuse 的计数（第 1 页，按 config.json 的 kv_source_layers / index_source_layers 推出），Single-Pass mHC 在 n = 4 时的 20d / 14d / 10d（第 6 页）。标注“示意”的有：第 3 页的格子数与分值、第 5 页滑窗感受野的格子（n_win 取 4）、封面条形图的对数刻度长度
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：DeepSeek-V4.1-Flash 从三个层面一起压 KV cache。架构上，因果编码器–解码器（CED）让解码器的全局 KV 直接由编码器输出投影得到，CSA2 再让全局 KV、indexer K 和 Top-K 跨层共享；精度上，主 KV cache 降到 FP4；部署上，SWA Bounded Replay 让滑窗 KV 不再写进持久化缓存。右侧按论文图 1(b) 画出四代模型每 token 的全局 KV：V1 389,120 字节、V3.2 48,068、V4-Flash 3,514、V4.1-Flash 890，原图标注的逐代缩减是 8.1×、13.7×、3.9×（相对 V1 约 437 倍）。底部四个数字：552B 骨干参数加 196B Engram 参数；prefill 每 token 激活 8B、decode 激活 16B；每 token 全局 KV 890 字节，约为 V4-Flash 的 1/4；持久化 KV 约为 V4-Flash 的 1/8。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：按论文图 3 重画 40 层骨干。前 20 层是因果编码器：第 0、1 层只有滑窗注意力（SWA），其余 18 层分成 3 组，每组第 1 层是 CSA2(2, Full)，后 5 层是 CSA2(2, Reuse)，压缩率 m = 2。后 20 层是解码器，压缩率 m = 1（即不压缩）：第 20 层是 CSA2(1, Full)，接 3 个 Reuse；之后 4 组各是 1 个 Reindex 加 3 个 Reuse。每层的 FFN 都是 DeepSeekMoE。CED 的关键是式 1：解码器的全局 KV 不由各层自己的隐藏状态算，而由编码器最后一层的输出 H_{L/2} 线性投影得到；在官方实现里，解码器唯一的 KV 来源就是第 20 层，它的输入正是 H_{L/2}，其余解码器层全部读这份缓存。第 20 层的 indexer 还负责为后面的 Reindex 层挑候选池（分层稀疏 indexer，第 3 页）。输入侧，DeepSeek-ViT 处理图像，经 3×3 pixel-unshuffle 和 MLP 投影后与文本嵌入拼在一起；Engram 条件记忆注入第 1 层与第 14 层；顶部是预测头和 DSpark 草稿器。底部条带是按官方 config.json 的 kv_source_layers / index_source_layers 逐层推出的模式，共 4 个 Full、4 个 Reindex、30 个 Reuse（自己数）。右侧区分新增与继承：CED、CSA2、分层 indexer、FP4 主 KV、Single-Pass mHC、Engram、DSpark 和原生多模态是新的；128 token 滑窗、lightning indexer + Top-512、单 KV 头 512 维、8 组分组输出投影、DeepSeekMoE（1 共享 + 384 路由，激活 6，SwiGLU 钳位 10）、mHC（扩展 4，Sinkhorn 20 次）、Muon 和 SFT → RL → OPD 沿用 V4。

## 第 2 页：CSA2 的三种模式

![CSA2 的三种模式](02-csa2-modes.png)

**讲解**：按论文图 4 重画。三种模式下，每层都自己算主 Q 和滑窗 KV，再把选出的主 KV 与滑窗 KV 拼接后做核心注意力；区别在于主 KV、indexer K 和 Top-K 从哪里来。Full 层自己生成主 KV，从主 KV 投影出 indexer K，用自己的 indexer Q 打分并选出 Top-K，与 V4 的完整 CSA 层职责相同。Reindex 层借最近 Full 层的主 KV 和 indexer K，但用自己的 indexer Q 重新打分，所以选中的条目可以逐层变化，缓存仍然共享；这种模式只出现在解码器。Reuse 层主 KV 和 Top-K 都借（Top-K 来自最近一个 Full 或 Reindex 层），不算 indexer，直接做稀疏注意力。左下是 CSA2 相对 V4 CSA 的减法：压缩不再重叠（V4 每条用 2m 个原始条目），去掉压缩时的绝对位置编码，indexer K 由主 KV 投影而不是另走一条压缩路径，也不再与 HCA 交替；论文说这些简化让实现更简单、训练更快。右下是论文 §2.3 的框架：KV 成本是“条目大小 × 条目数 × 层数”三个维度相乘，GQA/MLA 压条目大小，V4 的 CSA/HCA 压序列维，CLA、IndexCache、YOIO、HySparse 压层维；论文认为已有工作只覆盖其中一两个维度，CSA2 把三者一起用上。

## 第 3 页：分层稀疏 indexer

![分层稀疏 indexer](03-hierarchical-indexer.png)

**讲解**：跨层复用减少了 indexer 的次数，但剩下的每个 indexer 仍要给全部可见位置打分；解码器压缩率是 1，1M 上下文就是 1M 个位置。分层稀疏 indexer 只用在解码器：第 20 层（Full）照常扫全长并选出自己的 Top-512，同时按块（8 个位置一块）取块内最大分，挑出分最高的块组成候选池，真实配置最多 2,048 块、16,384 个位置；正在写入的最新块只填了一部分，官方代码强制让它入选，以免被更早的满块挤掉。之后的 4 个 Reindex 层借同一份主 KV 与 indexer K，但只给候选池里的位置打分，各自选自己的 Top-512，所以选择互不相同；Reuse 层不打分。池子大小固定，深层 indexer 的成本因此与上下文长度无关，1M 时每个 Reindex 层少打 64 倍的分（自己算）。论文强调这一机制不增加额外状态，并且在后训练阶段引入、训练与推理使用同一套候选限制（train-aware）。底部是自己算的粗估：按“打分位置 × indexer 头数”计，每个 decode token 的 indexer 工作量从 V4-Flash 的约 352M（21 个 CSA 层 × 1M/4 × 64 头）降到 V4.1-Flash 的约 86M（编码器 3 个 Full 层 × 1M/2 × 32 头，加解码器 1M + 4 × 16,384 个位置 × 32 头），约少 4 倍。

## 第 4 页：KV 账本

![KV 账本](04-kv-ledger.png)

**讲解**：论文摘要只给了“每 token 全局 KV 890 字节”这个结果，这一页按 §4.2.1 配置与官方推理代码的量化格式把它拆开（自己算，与论文完全吻合）。一个主 KV 条目是 512 维 E2M1（FP4），每 16 个通道一个 E4M3 缩放，共 256 + 32 = 288 B；一个 indexer K 条目是 128 维 MXFP4（每 32 个一个 E8M0 缩放），共 64 + 4 = 68 B；每个 Full 层每个条目合计 356 B。只有 4 个 Full 层存全局 KV：编码器 3 层、压缩率 2，贡献 534 B；解码器 1 层、压缩率 1，贡献 356 B；合计 890 B。中间是两根杠杆各自的作用：如果 38 个 CSA2 层各存一份，是 10,324 B；只共享、但主 KV 仍用 V4 的 448 维 FP8 + 64 维 BF16（576 B），是 1,610 B；跨层共享省 6.4×，FP4 再省 1.81×，合计 11.6×，相对 V4-Flash 的 3,514 B 约 3.9×。右侧是 FP4 主 KV 为什么够用（§2.4.4）：格式参考 NVFP4 但去掉第二级全局缩放，可表示上限 448 × 6 = 2688；RMSNorm 权重最大约 1，512 维 latent 的 L2 范数至多约 √512，RoPE 是旋转、不改范数，所以每个通道绝对值不超过约 22.6，训练中实际观测到的最大值约 10，离上限还差两个数量级。量化放在 RoPE 之后，RoPE 与非 RoPE 部分同一格式，后训练时用 QAT 适配；滑窗 KV 对量化更敏感，仍用 FP8。底部换算到一个 1M token 的请求：V4.1-Flash 全局 KV 约 0.87 GiB，V4-Flash 约 3.43 GiB（自己算）。

## 第 5 页：CED 与 SWA Bounded Replay

![CED 与 SWA Bounded Replay](05-ced-bounded-replay.png)

**讲解**：左上是 CED 省掉的 prefill：全部 N 个 prompt token 只需过编码器的 20 层，解码器全局 KV 由编码器输出投影得到，解码器只需处理最后 n_win 个 token 来生成自己的滑窗 KV；复杂度从 O(NL) 降到 O(NL/2 + n_win·L/2) ≈ O(NL/2)，这也是 prefill 激活 8B、decode 激活 16B 的原因，设计灵感来自 YOCO。中上是 SWA 的问题：每层只看最近 n_win 个位置，但层层相叠后，精确重建最后一层的状态要回溯约 L × n_win 个 token（灰格，示意中 n_win = 4）。SWA Bounded Replay 只重放最近 n_win 个 token，并把滑窗截断在重放起点 s：位置 i 只看 [max(s, i − W + 1), i]（蓝格）。得到的状态是近似的，论文实验称对回答质量几乎没有影响，后训练里也模拟同样的重放做适配。右上按论文图 2 重画单 token decode FLOPs（BF16 / FP8 / FP4 运算按 1 / 0.5 / 0.25 加权，数值为图中读数）：从 4K 到 1M，V4.1-Flash 约从 22 涨到 27 GFLOPs，论文原文是“只增加 1/4”；V4-Flash 约从 18 涨到 60，V3.2 约 75 到 600，V1 约 140 到 3000。下排是持久化缓存的管理（§3.2.1）：V4 把全局 KV 与 SWA KV 都放在 SSD 上，SWA KV 只在 prompt 末尾和输出末尾各存 n_win 条，却仍占持久化容量的近一半，而且会话一结束就没用了；V4 报告提出的 Zero SWA Caching 要重算 L × n_win 个 token，生产中代价太高。V4.1 把 SWA KV 移到每台机器 10% 主存组成的分布式池，TTL 只有几分钟；全局 KV 留在 SSD，保证至少 72 小时。命中全局 KV 但 SWA KV 已过期时，Encoder SWA Bounded Replay 只重算 n_win 个 token。两个因子相乘：不再存 SWA KV 约 1/2，全局 KV 本身是 V4 的 1/4，持久化缓存约为 V4 的 1/8。Decoder SWA Bounded Replay 则在每次 prefill 时把最后 n_win 个 token 的编码器输出过一遍解码器，生成的解码器滑窗 KV 只供 decode 用、不进前缀缓存。

## 第 6 页：配套改动与优化器

![配套改动与优化器](06-extensions-and-optimizer.png)

**讲解**：左上是 Single-Pass mHC。V4 的 mHC（式 2）里，块的输入混合系数 A_l 要等系数预测器 H 对整条隐藏维度归约完才能得到，所以输入混合必须再读一遍残差 X_l；V4.1 改为用上一块产生的 A_{l−1}（式 6），每个 tile 读进来就能同时做输入混合和系数累加，论文称性能损失可以忽略。每块激活读写量从 V4 多 kernel 实现的 (4n+4)d，到融合成两遍的 (3n+2)d，再到 Single-Pass 的 (2n+2)d，也就是理论下界；n = 4 时为 20d、14d、10d（自己代入）。部署时用单个 Mega-mHC kernel，还融合了 pre-norm 和 FP8 转换。右上是 Engram：对最近 2/3/4 个 token 做 8 头哈希、查表、经上下文门控写回残差流，把“记”和“算”分开。196B 参数平分给两个模块，放在第 1 层和第 14 层；每个 N-gram 阶数 8 个哈希头、总嵌入维 2048，每头一张约 16M 行的表，表长取不同素数，表与 K/V 投影都用 FP8；去掉了原设计里的短因果卷积。查表地址只取决于输入 token，推理时可以经 RDMA 从主存预取。左下是 DSpark：3 个 Transformer 块的草稿器（滑窗 128）一次前向并行给出 5 个草稿位置的 base logits，Markov 头建模草稿 token 间的依赖，置信度头预测每个位置的条件接受概率，调度器结合实测吞吐曲线按负载为每个请求选验证长度。它在预训练之后单独训练（骨干冻结），后训练时随策略一起训但梯度不回传骨干，所以 V4.1 预训练不再带 MTP。右下是优化器：骨干线性层、Engram 投影、视觉投影器用 Muon（动量 0.95，更新 RMS 重标到 0.18）；Q、K 权重按头拆开用 head-wise Muon，让不同头有不同预条件器；Engram 表、token embedding 和预测头改用“动量 + Sinkhorn 平衡”更新，只需一个动量缓冲，论文称比 Adam 省显存且效果更好；归一化层权重、偏置与缩放因子仍用 AdamW。底部是算法 1 的概括（K = 11 步交替行/列归一化，最后乘 √n 与 γ = 0.18；Engram 学习率放大 5 倍），以及多模态 MoE 的负载均衡：图像与文本各有一套专家修正偏置，偏置只用于选专家，门控权重仍取原始分数。

## 第 7 页：训练与结果

![训练与结果](07-training-and-results.png)

**讲解**：左上是预训练：45T token 多模态语料，文本与多模态 7 : 1；batch 固定 1.006 亿 token；学习率前 2000 步线性 warmup，保持 2.6e-4 到 28T，28T–40T 余弦衰减到 2.6e-5，之后保持到 45T；从头就用稀疏注意力和 64K 序列，没有 dense 预热，34T 时把序列扩到 1M；论文称全程没有不稳定。视觉编码器先冻结，到学习率衰减阶段再解冻联合训练。中上是 Base 模型（表 1 节选）：V4.1-Flash-Base 激活 8B / 16B、骨干 552B，MMLU-Pro 74.1 高于 V4-Pro-Base 的 73.5，HumanEval 79.4 也最高；SimpleQA-Verified 42.3、MATH 61.1、LongBench-V2 45.2 介于 V4-Flash 与 V4-Pro 之间。图 6 的内部留出集 BPB 上，V4.1-Flash-Base 三项都最低（内部文档 0.564、内部代码 0.144、学术材料 0.431）。右上是后训练：论文明确说没有算法创新，仍是 SFT → RL → OPD，收益几乎全部来自数据与环境管线，包括让模型自己造任务、多智能体搭建与质检代码环境、跨多个 scaffold 的异步 RL、用模型合并重新初始化后续 RL，以及最后用 40 多个教师的全词表 OPD；DSec 沙箱支撑数百万并发实例。推理强度 b ∈ 1..100 写进 system prompt，长度惩罚系数 k(b) = k_0·exp(−(b − b_min)/τ)，API 的 low / high / max 对应 50 / 75 / 100。左下是表 3 节选（均为 Max 推理强度）：DeepSWE v1.1 74.2（Opus-5 74.0，V4-Flash 54.4），Terminal-Bench 2.1 90.6，AutomationBench 54.8，Agents' Last Exam 31.8，Codeforces 3471；但 Terminal-Bench 4.0 只有 31.2（Opus-5 51.8），HLE 36.8（Opus-5 56.3），科学类 Agent 与最难推理任务上仍明显落后最强闭源模型。中下是推理强度从 25 到 100 的变化（图 9）：8 项推理基准平均 67.1 → 76.3，DeepSWE 66.0 → 74.2，Terminal-Bench 2.1 82.4 → 90.6，代价是输出 token 约多 2.5 倍；60–80 已拿回大部分精度，最后升到 100 让 Agent 轨迹长 1.6–1.8 倍、收益很小。右下是论文自述的局限：CSA2 的稀疏选择可能出错，SWA Bounded Replay 是近似重建，二者在没测到的边界情况下可能掉能力；新架构的鲁棒性边界还没完全刻画；基准分数接近顶级闭源，不等于在最难任务和边缘情况上能力持平。底部补充两组结果：多智能体（初步）在 ProgramBench 8 小时达到 30.04%，单智能体为 20.39%；FrontierSWE v2 20 小时 32.90% vs 28.20%。跨 6 类 scaffold 时，DeepSWE 在 65.5–74.2、Terminal-Bench 2.1 在 84.1–90.6 之间（表 4）。

## 总结：3 个核心要点

1. **KV 在三个维度上一起压**：CED 让解码器的全局 KV 直接取自编码器输出，CSA2 让 4 个 Full 层的缓存供 38 层使用、Top-K 也跨层复用，主 KV 再降到 FP4。按配置自己算，每 token 全局 KV 正好是论文给的 890 字节，约为 V4-Flash 的 1/4。
2. **部署侧用近似换存储**：SWA Bounded Replay 只重放最近 128 个 token 来近似重建滑窗状态，滑窗 KV 因此不再落盘，持久化缓存约为 V4 的 1/8；分层稀疏 indexer 让深层 indexer 的成本与上下文长度无关。论文也承认，稀疏选择出错和近似重建是尚未完全刻画的风险。
3. **模型更省，能力没有退**：552B 骨干、prefill 只激活 8B，Base 在知识与代码上追平 V4-Pro；后训练算法不变、全押数据与环境，Agent 基准上与闭源前沿相当，但科学类 Agent 和最难推理任务上仍有明显差距。
