# DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models — 图解

## 论文信息

- 论文：[arXiv:2512.02556v1](https://arxiv.org/abs/2512.02556v1) · 本地 PDF：[DeepSeek-V3.2_Pushing_the_Frontier_of_Open_Large_Language_Models_arXiv_v1.pdf](../DeepSeek-V3.2_Pushing_the_Frontier_of_Open_Large_Language_Models_arXiv_v1.pdf)
- 配套导读：[DeepSeek-V3.2 原理导读](../256_DeepSeek_V3_2_2025_原理.md) · 故事版：[DeepSeek_V3_2_2025_storytelling.html](../DeepSeek_V3_2_2025_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = DSA（lightning indexer、top-k 选择、注意力侧与推理效率），橙 = 后训练（规模化 GRPO、工具调用中的思考、Agent 任务合成、Speciale），灰 = DeepSeek-V3.1-Terminus、dense 注意力、闭源 / 其他对照模型，黑 = DeepSeek-V3.2 整体与中性流程
- 数值取自 arXiv v1；标注“图中读数”的数字（第 3 页推理成本曲线、第 6 页 τ²-bench 曲线、第 7 页 BrowseComp 曲线的步数）是从论文图 3 / 图 5 / 图 6 读出的近似值；标注“自己算”的数字（成本倍数 ≈3.5× / ≈8.6×、warm-up token 占比 ≈0.2%、表 1 四类任务合计 85,267）是按论文数据计算的，不是论文原文结论
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：DeepSeek-V3.2 针对开源模型的三处短板各给了一个办法。架构上只加了 DSA，每个 query 只看 top-2048 个 KV，长序列变便宜；后训练把 RL 算力提到预训练成本的 10% 以上，并补了四个稳定器；Agent 能力靠大规模合成环境和任务来练。底部四个数字依次对应 DSA、RL 算力、合成通用 Agent 环境，以及 Speciale 的四块竞赛金牌。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：起点是已经扩到 128K 的 DeepSeek-V3.1-Terminus。蓝色两步是继续预训练：先保持 dense 注意力、只训 indexer 做 warm-up（2.1B token），再打开 top-k（k = 2048）全参数训练（943.7B token），两段的数据分布都与 V3.1-Terminus 的 128K 扩展数据一致。橙色两步是后训练：先从同一个 base 训出数学、编程、通用逻辑推理、通用 Agent、Agent 编程、Agent 搜索六个领域的专家（加写作与通用问答），用专家生成的数据蒸馏；然后用 GRPO 把推理、Agent、人类对齐合并成一个 RL 阶段。底部是两个最终模型：正式版加了更严的 token 约束；Speciale 只用推理数据、减小长度惩罚，并引入 DeepSeekMath-V2 的数据与奖励方法。V3.2 与 V3.2-Exp 架构相同，相对 V3.1-Terminus 唯一的结构改动就是 DSA。

## 第 2 页：DSA 的 lightning indexer 与 top-k 选择

![DSA](02-dsa-indexer.png)

**讲解**：左图按论文图 2 的绿色部分画出一个 query 的计算步骤。lightning indexer 先给每个前文 token 打分 I_{t,s}，Top-k Selector 只保留分数最高的 k 个位置，主注意力只在这些位置对应的 latent KV 条目上计算（示意图从 20 个里选 6 个，实际每个 query 选 2048 个）。indexer 便宜在三点：头数少、用 ReLU、可以用 FP8。之所以放在 MLA 的 MQA 模式下实现，一是要从 V3.1-Terminus 继续训练，二是 kernel 层面每个 KV 条目必须被多个 query 共享才算得快；MQA 模式里每个 latent 向量正好被同一 token 的所有 query 头共享。

## 第 3 页：DSA 怎么训、省了多少

![DSA 训练与成本](03-dsa-training-and-cost.png)

**讲解**：indexer 的训练目标是把主注意力的分布蒸馏过来：主注意力分数对所有头求和，再沿序列维做 L1 归一化，得到 p_{t,:}，然后用 KL 散度对齐。warm-up 阶段在全部前文上对齐（式 3），sparse 阶段只在选中集合 S_t 上对齐（式 4）。indexer 的输入会 detach，所以主模型只受 LM loss 训练，indexer 只受 L^I 训练。右侧按论文图 3 重画：在 H800 上按 2 美元 / GPU·小时估算，128K 位置处 prefill 每百万 token 约 0.66 → 0.19 美元，decode 约 2.16 → 0.25 美元（图中读数，倍数为自己算）。核心注意力复杂度从 O(L²) 降到 O(Lk)；indexer 本身还是 O(L²)，但计算量比 MLA 小得多。能力上，V3.2-Exp 与 V3.1-Terminus 在标准基准和 ChatbotArena 上持平，AA-LCR 推理模式下还高 4 分。

## 第 4 页：把 GRPO 规模化

![Scaling GRPO](04-scaling-grpo.png)

**讲解**：上方回顾 GRPO：每个问题采一组回答，优势取 R_i − mean(R)，不需要 critic。下面四张卡是 V3.2 为放大 RL 算力加的稳定器。① 无偏 KL：样本来自 π_old，原 K3 估计没有校正，在 π_θ ≪ π_ref 时梯度权重会变得无界；乘上 π_θ/π_old 之后梯度无偏。KL 强度按领域调，数学可以弱化甚至去掉。② 离策略序列屏蔽：只屏蔽“优势为负、且与当前策略偏离超过 δ”的序列。π_old 直接取推理引擎返回的概率，所以 mini-batch 带来的偏差和训练 / 推理框架不一致带来的偏差都能覆盖。③ Keep Routing：训练时沿用采样时的 MoE 专家路由，从 V3-0324 起就在用。④ Keep Sampling Mask：把采样时 top-p / top-k 的截断 mask 也作用到 π_θ 上，让两个策略的动作空间一致，同时有助于保持语言一致性。

## 第 5 页：工具调用中的思考

![Thinking in Tool-Use](05-thinking-in-tool-use.png)

**讲解**：左图按论文图 4 重画。在同一条用户消息内（Turn 1.1–1.3），前几步的 Thinking 会一直留在上下文里；只有新的 user message 到来时（Turn 2.1），历史思考才被丢弃，工具调用和结果仍然保留。DeepSeek-R1 的做法是第二轮消息一到就丢思考，用在工具调用场景下，每调用一次工具就得重新推理一遍。需要注意，Roo Code、Terminus 这类框架用 user 消息模拟工具交互，思考会被反复丢掉，论文建议这时改用 non-thinking 模式（Terminal Bench 2.0：Claude Code 框架 thinking 46.4，Terminus 框架 non-thinking 39.3）。冷启动用 system prompt 把推理数据（表 6）和非推理 Agent 数据（表 7）拼起来：表 8 要求模型在 <think> 里调用 Python，最多执行 20 次。这样得到的轨迹不一定稳定，但偶尔能产出想要的形式，足够作为 RL 的起点。

## 第 6 页：大规模 Agent 任务合成

![Agent 任务合成](06-agentic-task-synthesis.png)

**讲解**：左上是表 1 的四类 RL 任务：搜索、代码、代码解释器用真实工具，通用 Agent 的环境和 prompt 都是合成的。右上是通用 Agent 的合成流程：给定任务类别和带 bash、搜索的沙箱，合成 Agent 依次造数据、造工具、造“任务 + 解函数 + 验证函数”。之后逐步加难，工具不够时扩充工具集。最后用 V3.2 做 RL，只保留 pass@100 > 0 的实例，得到 1,827 个环境、4,417 个任务。旅行规划是典型的难解易验任务：满足所有约束的方案难找，验证一个候选方案却很容易。表 5 说明这些任务确实难：V3.2-Exp 的 Pass@1 只有 12%，GPT-5-Thinking 也只有 62%。下排依次是搜索 Agent 的多 Agent 造题流程（只保留标准答案正确、所有候选都错的样本）、代码 Agent 的环境搭建（gold patch 后要求 F2P > 0 且 P2F = 0，覆盖 8 种语言），以及图 5 的迁移实验：只在合成通用 Agent 任务上做 RL，τ²-bench、MCP-Mark、MCP-Universe 都明显提升，只在代码和搜索上做 RL 的 V3.2-Exp 则没有提升。

## 第 7 页：结果

![结果](07-results.png)

**讲解**：左列是表 2 节选。V3.2 Thinking 在推理上与 GPT-5-High 相当，比 Gemini-3.0-Pro 略弱；Agent 方面，Terminal Bench 2.0（46.4）、BrowseComp（加上下文管理后 67.6）明显领先开源模型，τ²-bench、MCP-Universe 等离闭源前沿还有差距。中列是 Speciale：放宽长度约束后，HMMT Feb 2025 达到 99.2、Codeforces 2701，与 Gemini-3.0-Pro 相当，代价是输出 token 多得多（如 Codeforces 77k 对 22k）；不用工具也拿到 IMO、CMO、IOI、ICPC WF 四块金牌。右列是 §4.4 的搜索 Agent 上下文管理：上下文用量超过 80% 时触发，Discard-all（清空工具调用历史）以较少步数达到 67.6，与并行扩展（Parallel-fewest-step）相当。底部是论文自述的三条局限：世界知识广度、token 效率、复杂任务。

## 总结：3 个核心要点

1. **只改一处结构，长序列就便宜下来**：DSA 用轻量的 lightning indexer 打分，每个 query 只对 top-2048 个 KV 做注意力，并在 MLA 的 MQA 模式下实现。indexer 通过 KL 对齐主注意力，先 warm-up 再整体稀疏训练，能力与 V3.1-Terminus 持平，128K 处推理成本降到几分之一。
2. **后训练算力敢加，靠的是稳定器**：GRPO 加上无偏 KL、离策略序列屏蔽、Keep Routing、Keep Sampling Mask，RL 预算超过预训练成本的 10%。Speciale 进一步放宽长度约束，推理追平 Gemini-3.0-Pro。
3. **Agent 能力靠“思考 + 工具”的上下文规则和合成任务**：思考在工具调用之间保留，冷启动 prompt 把推理和工具调用拼到一起；1,827 个合成环境、4,417 个难解易验任务做 RL，效果能迁移到没见过的工具基准上。
