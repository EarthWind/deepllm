# DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning — 图解

## 论文信息

- 论文：[arXiv:2501.12948v1](https://arxiv.org/abs/2501.12948v1) · 本地 PDF：[DeepSeek-R1_Incentivizing_Reasoning_Capability_in_LLMs_via_Reinforcement_Learning_arXiv_v1.pdf](../DeepSeek-R1_Incentivizing_Reasoning_Capability_in_LLMs_via_Reinforcement_Learning_arXiv_v1.pdf)
- 配套导读：[DeepSeek-R1 原理导读](../30_DeepSeek_R1_2025_原理.md) · 故事版：[DeepSeek_R1_2025_storytelling.html](../DeepSeek_R1_2025_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：橙 = RL（GRPO、规则奖励、R1-Zero、推理 RL 与全场景 RL），蓝 = SFT / 数据 / 蒸馏（冷启动、拒绝采样 800k、Distill 模型），灰 = 起点、对照模型和被放弃的做法（PPO 的 critic、神经奖励模型、PRM、MCTS），黑 = 中性流程
- 数值取自 arXiv v1。标注“示意”的内容不是论文数据：第 2 页 8 个回答的对错、第 3 页的答案提取示例、第 4 页两条曲线的形状和回答长度柱高（只有起点 15.6、终点 71.0 / 86.7 和 o1-0912 参照线取自原文）。标注“自己算”的数字是按论文公式算的：第 2 页的 mean = 0.375、std ≈ 0.484、优势 +1.29 / −0.77，以及“全对或全错时 std = 0、该题不提供学习信号”
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：DeepSeek-R1 证明了推理能力可以主要靠强化学习激发出来：只给“答案对不对、格式对不对”两种规则奖励，模型自己学会了想得更久、回头检查。封面右侧是论文的三条线：R1-Zero 是纯 RL，R1 用冷启动和多阶段训练修可读性，Distill 把 R1 的推理迁移给小模型。底部四个数字依次是 R1-Zero 的 AIME 提升、R1 的 AIME 成绩、蒸馏样本量和蒸馏模型个数。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：三条路线都从同一个 DeepSeek-V3-Base 出发。路线 ① R1-Zero 不做任何 SFT，直接在 base 上跑数千步 GRPO，奖励只有准确性和格式两种，AIME 2024 pass@1 从 15.6% 升到 71.0%，但输出难读、语言混杂。路线 ② R1 分四个阶段：冷启动 SFT → 推理导向 RL → 拒绝采样出 800k 数据再 SFT → 全场景 RL；冷启动数据的来源之一就是整理过的 R1-Zero 输出（灰色虚线）。阶段 3 用阶段 2 的 checkpoint 采样，并且回到 V3-Base 重新训练。路线 ③ 直接拿这 800k 样本微调 Qwen 和 Llama 系列的 6 个开源模型，只做 SFT。

## 第 2 页：GRPO

![GRPO](02-grpo.png)

**讲解**：GRPO 对每道题从旧策略采 G 个回答，用规则算出每个回答的奖励，再在组内标准化得到优势（式 3）。答对的回答优势为正，概率被推高；答错的为负，概率被压低。基线就是组内平均分，不需要和策略同样大小的 critic，这是 GRPO 省训练成本的地方。式 1 是 PPO 式的裁剪目标：ρ_i 是新旧策略的概率比，clip 限制单步更新幅度，再减去 β 倍的 KL 惩罚；式 2 是 KL 的逐样本估计 π_ref/π_θ − log(π_ref/π_θ) − 1，它恒不小于 0。左侧示例里 8 个回答对 3 个，优势分别是 +1.29 和 −0.77（自己算）。如果 8 个回答全对或全错，std 为 0，这道题不提供学习信号（这一点论文没有写，是从式 3 推出来的）。论文没有给出 ε、β 的具体值。

## 第 3 页：奖励与模板

![奖励与模板](03-rewards-template.png)

**讲解**：左侧是论文表 1 的训练模板原文，它只规定结构：先在 `<think>` 里写推理过程，再在 `<answer>` 里给答案。论文刻意不在模板里要求反思、不推荐解题策略，以便观察 RL 过程中模型自己长出了什么。右侧是两种规则奖励：准确性奖励检查答案是否正确（数学题要求答案写在指定格式里以便比对，LeetCode 题用编译器和测试用例判定）；格式奖励检查思考是否放在 `<think>` 标签里。底部是 R1-Zero 不用神经奖励模型（结果奖励或过程奖励都不用）的三个原因：大规模 RL 中容易出现 reward hacking，重新训练奖励模型要额外资源，整个流程也会更复杂。

## 第 4 页：R1-Zero 的自我进化

![R1-Zero 的自我进化](04-r1-zero-evolution.png)

**讲解**：① 对应论文图 2：随着 RL 步数增加，AIME 2024 pass@1 从 15.6% 稳步升到 71.0%，多数投票（cons@64）达到 86.7%，超过 o1-0912 的 83.3%；每题采 16 次取平均。② 对应图 3：训练集上平均回答长度从几百 token 涨到几千 token，没有任何长度奖励，是模型自己学会“想更久”。③ 是表 3 的 aha moment：训练中途的某个版本在解题时写下 “Wait, wait. Wait. That's an aha moment I can flag here.”，然后回头重新检查。④ 是表 2：R1-Zero 在 MATH-500 上高于 o1-0912，在 LiveCodeBench 和 Codeforces 上仍落后 o1-mini。⑤ 是它的两个缺点，可读性差和语言混杂，这正是做 R1 的原因。注意：两条曲线的形状和柱高都是示意，只有起点、终点和参照线取自原文。

## 第 5 页：R1 的四个阶段

![R1 四阶段](05-four-stage-pipeline.png)

**讲解**：阶段 1 用数千条可读的长 CoT 数据微调 V3-Base，输出格式是“推理过程 + summary”，数据来自 few-shot 长 CoT 提示、直接提示模型写带反思和验证的答案、整理过的 R1-Zero 输出，再经人工后处理。阶段 2 做和 R1-Zero 一样的推理 RL，另加语言一致性奖励（CoT 中目标语言词的比例），直接与准确性奖励相加；消融显示这会让性能略降，但可读性更好。阶段 3 用阶段 2 的 checkpoint 做拒绝采样：约 600k 条推理数据（部分用 V3 作生成式奖励模型判定，滤掉语言混杂、长段落和代码块），加上复用 V3 SFT 数据的约 200k 条非推理数据，共约 800k，在 V3-Base 上训 2 个 epoch。阶段 4 是全场景 RL：推理数据用规则奖励，通用数据用奖励模型；有用性只看 summary，无害性看完整回答。

## 第 6 页：蒸馏

![蒸馏](06-distillation.png)

**讲解**：左侧是表 5 的 AIME 2024 pass@1。只用 800k 样本做 SFT，Distill-Qwen-1.5B 就有 28.9%，高于 GPT-4o（9.3%）和 Claude-3.5-Sonnet（16.0%）；Distill-Qwen-7B（55.5%）超过 QwQ-32B-Preview（50.0%）；14B 及以上的三个模型都超过 o1-mini（63.6%），最高是 Distill-Qwen-32B 的 72.6%。右侧是表 6 的关键对比：同一个 Qwen-32B 底座，自己做超过 10K 步的大规模 RL 只到 QwQ-32B-Preview 的水平（AIME 47.0%），蒸馏 R1 则达到 72.6%。论文由此得出两个结论：把强模型蒸馏给小模型，比在小模型上做大规模 RL 更有效；但要突破智能边界，仍需要更强的底座和更大规模的 RL。论文提到在蒸馏模型上再加 RL 还能明显提升，但这里只为证明蒸馏有效，RL 留给社区。

## 第 7 页：结果与失败尝试

![结果与失败尝试](07-results-and-failures.png)

**讲解**：左侧是表 4 节选。R1 在 AIME 2024（79.8% 对 79.2%）、MATH-500（97.3% 对 96.4%）上略高于 o1-1217，Codeforces（2029 对 2061）、GPQA Diamond（71.5% 对 75.7%）略低；AlpacaEval 2.0 和 ArenaHard 这类开放式生成任务也大幅高于 V3，说明大规模 RL 的收益不只在推理上。右侧是 §4.2 的两次失败尝试。PRM：难以定义细粒度的“一步”，难以判断中间步骤是否正确，引入神经 PRM 又会带来 reward hacking 和重训成本；它仍可用于 top-N 重排序和引导搜索。MCTS：token 级搜索空间指数级大，限制扩展又易陷局部最优；细粒度价值模型难训，没法像 AlphaGo 那样自我迭代提升。底部是 §5 列出的四条局限：通用能力（函数调用、多轮、角色扮演、JSON 输出）不如 V3，非中英文时会语言混杂，对提示敏感（few-shot 反而更差），软件工程任务上大规模 RL 用得少、比 V3 提升不大。

## 总结：3 个核心要点

1. **推理能力可以靠 RL 激发出来**：R1-Zero 不做 SFT，只用 GRPO 加两种规则奖励，AIME 从 15.6% 升到 71.0%，回答变长、出现反思，这些行为都不是人教的。GRPO 用组内平均代替 critic，奖励只看答案和格式，避开了神经奖励模型的 reward hacking。
2. **少量冷启动数据 + 多阶段训练，把能力变成能用的模型**：两轮 SFT 打底可读性，两轮 RL 推高能力，加语言一致性奖励修语言混杂。R1 在推理基准上与 o1-1217 相当。
3. **推理能力可以蒸馏给小模型**：同一份 800k 样本只做 SFT，6 个开源模型的推理能力大幅提升；在 32B 规模上，蒸馏 R1 远好于小模型自己做大规模 RL。PRM 和 MCTS 在这项工作中没有走通。
