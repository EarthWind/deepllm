# DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence — 图解

## 论文信息

- 论文：[arXiv:2606.19348v1](https://arxiv.org/abs/2606.19348v1) · 本地 PDF：[DeepSeek-V4_Towards_Highly_Efficient_Million-Token_Context_Intelligence_arXiv_v1.pdf](../DeepSeek-V4_Towards_Highly_Efficient_Million-Token_Context_Intelligence_arXiv_v1.pdf)
- 配套导读：[DeepSeek-V4 原理导读](../258_DeepSeek_V4_2026_原理.md) · 故事版：[DeepSeek_V4_2026_storytelling.html](../DeepSeek_V4_2026_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 架构与长上下文效率（CSA/HCA 混合注意力、mHC、Muon、KV cache 与 FLOPs 的节省），橙 = 后训练（专家训练、GRM、多教师 OPD、FP4 QAT），灰 = DeepSeek-V3.2 与其他对照模型、从 V3 继承的部件，黑 = 中性流程与表格里的 V4 数值
- 数值取自 arXiv v1（论文自称 preview 版本）。标注“图中读数”的数字是从论文图上读出的近似值：第 3 页两条曲线的端点（FLOPs 约 1.2 / 0.32 / 0.12 T，KV cache 约 49 / 5.2 / 3.6 GB），读自图 1 右侧；第 7 页 MRCR 8-needle 曲线的各点是图 9 上直接标注的数值。标注“自己算”的数字是按论文数据推出来的，不是论文原文结论：1M 时 n/4 约 25 万条、n/128 约 8 千条（第 0 页），倍数与比例的换算 1/3.7 ≈ 27% 等（第 3 页），lcm(4, 128) = 128 与 k₁ = 32、k₂ = 1（第 3 页），mHC 生成矩阵输出维 4 + 4 + 16 = 24（第 4 页），Newton-Schulz 奇异值轨迹与 p(1) = 1、p′(1) = 0（第 5 页）。标注“示意”的有：token 格子数与压缩示意、层排布里 CSA/HCA 的交替起点（按官方推理代码 config 画）、第 4 页的 4×4 矩阵数值（随手取的 B̃，Sinkhorn 20 次迭代是真算的）、第 5 页的时间线与钳位函数图
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：DeepSeek-V4 保留 DeepSeekMoE 和 MTP，换掉了三样东西：注意力改成 CSA 与 HCA 交替的混合压缩注意力，残差连接换成 mHC，优化器换成 Muon。右侧按比例画出同一段长度为 n 的上下文在一层注意力里剩下多少 KV 条目：CSA 每 4 个 token 压成 1 条，再由 lightning indexer 挑 top-k（Pro 1024 / Flash 512）；HCA 每 128 个 token 压成 1 条，不再做稀疏选择。两者都附带最近 128 个未压缩 token 的滑窗分支。底部四个数字：两个模型都支持 1M 上下文；V4-Pro 1.6T 总参数 / 49B 激活（61 层，33T token）；V4-Flash 284B / 13B（43 层，32T token）；1M 时 V4-Pro 的单 token FLOPs 是 V3.2 的 27%，KV cache 是 10%（Flash 为 10% / 7%）。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：左边按论文图 2 自下而上重画一层。残差流有 n_hc = 4 条，每个子层前后各有三个 Mixing：Pre-Block Mixing 把 4 条流合成层的输入（mHC 的 A），Residual Mixing 在 4 条流之间做 4×4 混合（B），Post-Block Mixing 把层的输出分回 4 条流（C）。注意力子层是 CSA 或 HCA，FFN 子层是 DeepSeekMoE，顶部是预测头和深度为 1 的 MTP（MTP 损失权重 0.3，学习率衰减开始后降到 0.1）。中间是预训练：语料超过 32T token，词表仍为 128K；序列长度按 4K → 16K → 64K → 1M 逐步拉长；注意力先用 dense 预热（Flash 前 1T token，Pro 的 dense 阶段更长），到 64K 时先短暂预热 indexer，再转成稀疏注意力训练到结束。Flash 与 Pro 的训练 token、最大 batch、学习率见表格。右边是后训练：先按领域（数学、代码、Agent、指令遵循等）各自做 SFT + GRPO，再用多教师 on-policy 蒸馏合成一个统一模型，取代 V3.2 的混合 RL 阶段。底部区分继承与新增：DeepSeekMoE 只做了小改（亲和度激活换成 Sqrt(Softplus)、去掉路由节点数限制、前 3 层用 Hash 路由），MTP 完全沿用 V3；新引入的是混合注意力（CSA 沿用 V3.2 的 DSA 思路）、mHC（Xie et al., 2026）和 Muon（Jordan et al., 2024；Liu et al., 2025）。

## 第 2 页：混合注意力 CSA 与 HCA

![混合注意力](02-hybrid-attention.png)

**讲解**：CSA 先把 KV 压缩。每条压缩条目由 2m = 8 个 token 算出：本块的 C^a 与上一块的 C^b，两组共 2m 个权重一起做 softmax（另加可学习的位置偏置）再加权求和。相邻条目有重叠，但每 m 个 token 只产出一条，所以长度变成 n/m。之后照搬 V3.2 的 DSA：indexer key 用同样的方式压缩，indexer query 从 query 的低秩向量 c_t^Q 得到（与注意力 query 共用 c_t^Q），打分 I_{t,s} = Σ_h w_{t,h}·ReLU(q_{t,h}·K_s)（n_h^I = 64 头、c^I = 128），top-k 选出 1024（Pro）/ 512（Flash）条，与最近 128 个未压缩 KV 拼接，再做 shared-KV MQA：每个 KV 条目只有一个头，同时当 key 和 value。query 头 128 / 64 个、头维 512，输出分 16 / 8 组，每组先投到 1024 维再投回 d（分组输出投影）。HCA 结构相同，区别是每 128 个 token 不重叠地压成 1 条，不用 indexer，所有压缩条目都参与 dense 注意力。层排布上，Pro 前两层是 HCA，Flash 前两层是纯滑窗注意力，之后 CSA 与 HCA 交替。右下是两者共有的细节：query 头和 KV 头在核心注意力前做 RMSNorm；RoPE 只作用在最后 64 维，输出再乘位置 −i 的 RoPE，使输出带上相对位置；attention sink 在分母上加 exp(z′_h)，让每个头的注意力总和可以小于 1；因为只看此前完整的压缩块，块内的信息靠滑窗分支补上。

## 第 3 页：效率

![效率](03-efficiency.png)

**讲解**：左边按论文图 1 右侧重画两条曲线。单 token FLOPs（按等效 FP8 计）在 1M 处，V3.2 约 1.2 T，V4-Pro 约 0.32 T，V4-Flash 约 0.12 T（图中读数），原图标注 Pro 低 3.7×、Flash 低 9.8×；累计 KV cache 在 1M 处约 49 / 5.2 / 3.6 GB（图中读数），原图标注小 9.5× 与 13.7×。论文正文给出的比例是：Pro 的 FLOPs 27%、KV cache 10%，Flash 为 10% 与 7%；Pro 的激活参数（49B）比 V3.2（37B）还多，长序列上照样更省。若以 BF16 GQA8、head dim 128 为基线，1M 时 KV cache 约为基线的 2%。省下来的来源有五个：压缩与混合注意力本身（最主要）；KV 条目的 RoPE 维用 BF16、其余维用 FP8，比纯 BF16 小近一半；lightning indexer 内的注意力用 FP4；top-k 比 V3.2 小，短、中等长度也更快；路由专家权重用 FP4（目前 FP4×FP8 峰值与 FP8×FP8 相同，论文说未来硬件上理论可再快 1/3）。下排是推理侧的配套：state cache 存滑窗 KV 和还没凑满压缩块的尾部 token，经典 KV cache 按块分配，每块覆盖 lcm(m, m′) 个原始 token；磁盘 KV cache 把压缩条目全部落盘，SWA 条目约为压缩条目的 8 倍，提供全量缓存、周期检查点、不存重算三种策略；MoE 层用 MegaMoE 把通信藏进计算，一般推理加速 1.50–1.73×，RL rollout 等延迟敏感场景最高 1.96×。

## 第 4 页：mHC

![mHC](04-mhc.png)

**讲解**：上排对比三种残差。普通残差只有一条宽度为 d 的流。HC 把残差流拓宽成 n_hc 条，更新写成 X_{l+1} = B_l X_l + C_l F_l(A_l X_l)，其中 A 把 n_hc 条流合成层的输入，B 在流之间混合，C 把输出分回各条流；论文发现层数一多，HC 训练常出现数值不稳定。mHC 给这三个映射加约束：B 投影到双随机矩阵（Birkhoff 多面体，每行和、每列和都为 1 且元素非负），A = σ(Ã)，C = 2σ(C̃)。左下用一个随手取的 B̃ 演示投影：先取 exp 保证为正，再交替做列归一化和行归一化，V4 固定做 20 次；左侧矩阵的行和、列和各不相同，右侧都变成 1。为什么稳：双随机矩阵的谱范数不超过 1，残差变换不会放大信号；这个集合对乘法封闭，多层相乘仍是双随机矩阵；A、C 非负且有界，避免信号相互抵消。右下是参数怎么来：先把 4 条流拼起来做 RMSNorm，再线性生成 Ã、B̃、C̃ 的动态部分，加上静态偏置 S，门控因子 α 初始化为小值（S 与 α 用 AdamW 更新）。V4 中 n_hc = 4，所以生成矩阵的输出维是 4 + 4 + 16 = 24（自己算），与 §3.3 提到的 mHC 矩阵乘输出维 24 一致。工程上用融合 kernel、选择性重算并调整 DualPipe 1F1B，把墙钟开销压到 1F1B 流水阶段的 6.7%。

## 第 5 页：Muon 与训练稳定性

![Muon 与训练稳定性](05-muon-and-stability.png)

**讲解**：左边是算法 1：求梯度、累积动量（μ = 0.95）、对 μM_t + G_t（Nesterov）做混合 Newton-Schulz 正交化、按 √max(n, m)·γ 缩放让更新 RMS 为 0.18（以便复用 AdamW 的学习率）、做 weight decay（0.1）并更新。混合 Newton-Schulz 共 10 步：前 8 步用 (3.4445, −4.7750, 2.0315) 快速把奇异值推到 1 附近，后 2 步用 (2, −1.5, 0.5) 把奇异值稳定在 1。图中轨迹是把这两组系数代入 σ ← aσ + bσ³ + cσ⁵ 自己算的：前 8 步结束时奇异值在约 0.7–1.13 之间摆动，后 2 步收到 1。embedding、预测头、mHC 的静态偏置与门控因子、所有 RMSNorm 权重仍用 AdamW；因为注意力的 query 和 KV 条目可以直接做 RMSNorm，没有用 QK-Clip。右边是 §4.2.3 的两个稳定手段。论文观察到 loss spike 总伴随 MoE 层的离群值，而路由会放大离群值。Anticipatory Routing 让第 t 步的特征用当前参数 θ_t 计算，路由索引则用 θ_{t−Δt} 提前算好并缓存；系统检测到 spike 时自动短暂回滚并开启这一模式，一段时间后恢复普通训练，开启期间额外墙钟约 20%，整体开销可以忽略。SwiGLU Clamping 把 SwiGLU 的 linear 分量钳到 [−10, 10]、gate 分量上限设为 10，两个模型全程使用。论文明确说这两个办法有效，但对其机制的理论理解仍是开放问题，并在结论中把它列为局限。

## 第 6 页：后训练

![后训练](06-post-training.png)

**讲解**：第一阶段按领域训专家，每个专家从 base 开始先 SFT、再用 GRPO 做 RL。易验证任务用规则验证器或测试用例给奖励；难验证任务用带 rubric 的 RL 数据和生成式奖励模型 GRM，而且 GRM 就是 actor 自己，评判能力和生成能力一起被 RL 优化。第二阶段用多教师 On-Policy Distillation 合并：学生从自己采样的轨迹上，对各教师做加权的反向 KL，L_OPD = Σ w_i · D_KL(π_θ ‖ π_{E_i})，共用了十多个教师；论文用全词表 logit 计算 KL，而不是逐 token 的估计，梯度方差更小。这一步取代了 V3.2 的混合 RL。左下是三种推理模式：Non-think 直接输出 </think> 后的总结，Think High 先在 <think> 中思考，Think Max 还在 system prompt 开头注入专门指令；评测时上下文分别设为 8K、128K、384K。每种模式在 RL 时用不同的长度惩罚和上下文窗口单独训。中下是思考保留规则：工具调用场景中全部思考都保留，跨 user 轮也不清空（V3.2 在新 user 消息到来时会清空）；普通对话仍在新 user 消息到来时丢弃此前思考。工具调用改用 |DSML| 特殊 token 加 XML 格式。右下是支撑这一流程的基础设施：FP4（MXFP4）量化感知训练作用在 MoE 专家权重和 CSA indexer 的 QK 路径上，FP32 主权重量化到 FP4 再无损反量化到 FP8；index score 从 FP32 降到 BF16，top-k 选择快 2×，召回率 99.7%；rollout 和推理直接用原生 FP4 权重。全词表 OPD 的教师调度把教师权重放在分布式存储按需加载，只缓存教师最后一层隐状态、用时再过预测头重建 logit，并按教师排序样本，保证显存里最多只有一个教师 head。

## 第 7 页：结果

![结果](07-results.png)

**讲解**：左边是表 6 节选，各模型都用最高推理强度。知识类上，V4-Pro-Max 的 SimpleQA-Verified 为 57.9，明显高于 K2.6、GLM-5.1，但低于 Gemini-3.1-Pro 的 75.6；GPQA、HLE 也落后闭源模型。推理与代码上，LiveCodeBench 93.5、Codeforces 3206、Apex Shortlist 90.2 是表中最高（论文称 Codeforces 成绩在人类选手中排第 23）。1M 上下文上，MRCR 1M 为 83.5、CorpusQA 1M 为 62.0，都高于 Gemini-3.1-Pro、低于 Opus-4.6。Agent 方面与 K2.6、GLM-5.1 相当，Terminal Bench 2.0 67.9、SWE Verified 80.6，与闭源前沿还有差距。中间是图 9：MRCR 8-needle 在 128K 以内基本稳定（Pro 0.85–0.94），超过 128K 后下降，1M 时 Pro 0.59、Flash 0.49。右上是图 8：Putnam-200 Pass@8 上 V4-Flash-Max 81.00，其他模型在 26.50–35.50；Putnam-2025 在形式与非形式混合、大算力设置下 V4 拿到 120/120。右下是表 8 的内部 R&D 编码任务（30 题）：V4-Pro-Max 67，高于 Sonnet 4.5 的 47，接近 Opus 4.5 的 70。底部是论文自述的局限：架构偏复杂；Anticipatory Routing 与 SwiGLU Clamping 原理未明；知识类落后 Gemini-3.1-Pro，推理略逊 GPT-5.4 和 Gemini-3.1-Pro，论文估计落后前沿约 3–6 个月；Agent 落后闭源模型，Flash 在难的 Agent 任务上弱于 Pro。

## 总结：3 个核心要点

1. **长上下文变便宜，靠的是先压缩再稀疏**：CSA 把 KV 压到 1/4 后用 lightning indexer 取 top-k，HCA 压到 1/128 后直接 dense，两者交替，再配上滑窗分支、FP8/BF16 混合存储和 FP4 indexer。1M 时 V4-Pro 的单 token FLOPs 是 V3.2 的 27%，KV cache 是 10%。
2. **残差和优化器也换了，稳定性靠约束与经验手段**：mHC 把残差流拓宽到 4 条，并把混合矩阵限制为双随机矩阵；Muon 用两段式 Newton-Schulz 正交化更新。训练中的 loss spike 用 Anticipatory Routing 和 SwiGLU Clamping 压住，但论文承认原理还没弄清。
3. **后训练改成“专家 + 蒸馏”**：各领域专家先各自做 SFT 和 GRPO，再用十多个教师的全词表 on-policy 蒸馏合成一个模型，取代 V3.2 的混合 RL；工具调用场景里思考全程保留，充分利用 1M 上下文。
