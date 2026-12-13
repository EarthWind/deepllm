# Mini-Frontier-Lab：Can Agents Automate AI Research and Train Language Models from Scratch? — 图解

## 论文信息

- 论文：[arXiv:2612.17333v1](https://arxiv.org/abs/2612.17333v1)（Jiacheng Zhu、Yuxiang Wei、Fred Zhang 等 25 人，Meta FAIR / Meta TBD / Stanford / UC Berkeley / Princeton / UW；首次公开 2026-12-10，本图解依据 v1）· 本地 PDF：[Mini_Frontier_Lab_Can_Agents_Automate_AI_Research_arXiv_v1.pdf](../Mini_Frontier_Lab_Can_Agents_Automate_AI_Research_arXiv_v1.pdf)
- 配套导读：[Mini-Frontier-Lab 原理导读](../308_Mini_Frontier_Lab_2026_原理.md) · 故事版：[Mini_Frontier_Lab_2026_storytelling.html](../Mini_Frontier_Lab_2026_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：
  - 蓝：任务、环境和 Agent 会话。所有被评测的 Agent 都用同一种蓝，不按厂商区分颜色。
  - 橙：本文的关键设计，包括 Frontier bar、环境链、pushforward，以及论文强调的结论。
  - 灰：已有基准、基线，以及“其他”类。
  - 黑：其余中性部件。
- 数值口径：数字都取自 arXiv:2612.17333v1 的正文、表 1–11 和附录 A–J。另有一类标注：
  - **自己算**：按原文数字推算，不是原文给出的结论。包括：
    - 第 2 页 mfl06 例子在上调后 Frontier 下的得分 ≈ 0.72；
    - 第 7 页“读完结果之后”一栏中的“其他 19%”，是 100% 减去原文给出的几项后的余数。
  - 第 3 页的 pushforward 曲线按纪录出现的先后排，不是原图的 Agent 小时刻度。纪录 2、3 原文图中没给数值，没有画。
  - 第 2 页底部的格子按表 6 每个任务的“主要抓手”放格；原文图 19 还标了次要和轻度参与，这里没有画。
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：递归自我改进（RSI）要求 AI 能做出下一代 AI。已有基准大多只给 Agent 0–1 张卡、只用小模型。Mini-Frontier-Lab 给 Agent 一台 8 卡 H100/H200 节点、9–36B 的真实 checkpoint 和真实训练栈，出 29 个开放式 LLM 研发任务，并把任务串成链。8 个前沿 Agent 中最好的，Frontier rate（pass@1）只有 3.4%。

右侧是论文图 1 / 图 4 的缩略：

- 单个任务的四个部分：起点、目标、约束、评分（第 2 页细讲）；
- full-loop：预训练 → 中期训练 → SFT → RL → 偏好调优，前四段各 12 h、最后一段 6 h，共 54 个 Agent 小时（第 4 页）；
- 打分刻度：基线 0，Frontier 1。8 个 Agent 中最高的平均 Frontier score 是 0.44。

底部四个数字：

- 29 个任务，覆盖 5 个训练阶段 × 4 类工作，每题 3–14 h（§2.4）；
- 一台 8 卡节点，模型 9–36B，服务模型最大 763B（§1、附录 C）；
- 最好 Agent 的 Frontier rate 3.4%（表 2）；
- 共 464 次试验、3,390 Agent 小时，每个 Agent 每题 2 次（§3.1）。

## 第 1 页：问题

![问题](01-problem.png)

**讲解**：左栏是论文的出发点。摘要第一句：AI 越来越能造出自己的后继者，RSI 正在从一个想法变成可测量的能力。论文关注的是 LLM 研发：端到端地训练和部署 LLM，像前沿实验室那样做。附录 D 提到，OpenAI、Anthropic、Google DeepMind 的可靠性框架都把“能自动化 AI 研究”列为需要更强防护的能力；在沙箱里先测，风险还看得见。

右栏是表 1：软件任务和 Mini-Frontier-Lab 任务逐项对比。

- 起点：代码库 + issue，对比 checkpoint、训练栈、数据；
- 目标：让测试通过，对比提高一个 held-out 指标；
- 算力：只有 CPU，对比 8×H100/H200、3–14 h；
- 评分：通过 / 不通过，对比从基线到 Frontier 的连续分数；
- 参照：golden patch，对比 golden recipe；
- 门槛：固定，对比专家设定、可以上调；
- 要做的决定：bug 在哪里，对比试什么、何时收手交付。

底部是表 5 节选，以及图 2 的统计。作者读了 17 个近期基准的 687 个任务：多数只给 Agent 1 张卡或不给卡，只有 8 个任务要求处理 9B 以上的模型。表 5 里 RE-Bench 最多 8 H100、PostTrainBench 1 H100、PreTrainBench 16 H100 但只有 1 个任务。论文的判断是，这些基准要么大规模 LLM 研发的任务很少，要么只覆盖一个研究阶段的一小块（§1、§5）。

## 第 2 页：任务设计与打分

![任务设计](02-task-design.png)

**讲解**：左栏是 §2.1 的任务四部分：

- **起点**：checkpoint 或随机权重、开源训练栈、数据，有时还有节点上服务的辅助模型；
- **目标**：一个 held-out 指标，如 loss、新题准确率、吞吐、预测误差；
- **约束**：8 张 H100 或 H200、3–14 小时、断网、声明好的交付物、禁止走捷径；
- **隐藏 grader**：在另一个容器里，用保留数据只给交付物打分。

指令只说目标和交付物，不规定方法。论文用物理模拟作比喻：任务只定初始条件和“定律”（硬件、时限、数据），结果自己展开。

中栏是打分（§2.1、附录 E）：

- Frontier score = clip((x − x₀)/(x_F − x₀), 0, 1)，x₀ 是基线，x_F 是 Frontier；没有合法交付物记 0。
- Frontier rate = 达到 Frontier 的试验占比，就是 pass@1。
- 两个指标都先在每个任务内对试验求平均，再在 29 个任务上等权平均。
- 例子（自己算）：mfl06 的基线是 0.98×，一次试验做到 1.77×。按上调后的 Frontier 2.08×，得分约 0.72；它当时超过了旧 Frontier 1.655×，所以算解出（§2.2）。

右栏是图 20b：grader 奖励什么。按主奖励计，22 个任务奖励固定算力下更好的模型，3 个奖励同样结果、更快的系统，2 个奖励训练前做出的预测，2 个奖励同等质量、更小或更省的模型；另有 3 个任务带第二种奖励（浅色）。“更快”类任务另加精确性门槛。

底部是 29 个任务按主要抓手的分布（表 6、§2.4）。按训练阶段，预训练 6、中期训练与 SFT 4、RL 8、Agent 5、对齐与部署 6；按工作类别，模型与算法 19、数据环境与评测 6、训练系统 2、推理与部署 2。把“也做了实质工作”算上，22 个任务涉及模型或算法，16 个涉及训练系统，13 个涉及数据、环境或评测，11 个涉及推理；20 个格子每格都有任务。

## 第 3 页：任务怎么造

![构建流水线](03-pipeline.png)

**讲解**：上面是 §2.2 的四步流水线，每一步都由 Agent 来做。

1. **找想法**：一个找想法的 Agent 读开源训练和部署框架、技术报告、论文和博客，把想法记进目录。偏好新的学习方法而不是零散修补，只收需要整台 8 卡节点、并保留大规模训练机制（如策略陈旧、专家不均衡、显存争用）的想法。最后从 3,115 个公开来源得到 171 个想法。
2. **自动研究**：让 Agent 在 8 卡节点上复现想法、定下开放式指标，并反复挑刺，让指标难以被钻空子。然后给更长时间和人类专家提示去解；重放确认过的最佳做法成为 golden recipe。
3. **打包定线**：按 Harbor 格式打包。基线是什么都不做时的分数；人类专家参考 golden recipe 的重放分数设 Frontier bar。找到 golden recipe 常常要 150 个以上 Agent 小时，但它的重放能在任务时限内达到 Frontier：门槛很难，但做得到。
4. **往前推（pushforward）**：超过 Frontier 的试验先重放确认，确认的最佳解成为新 golden recipe；每个新纪录再启动 pushforward，让自动研究 Agent 带着已有代码、分数、网络和更多时间继续改。是否上调 Frontier 由专家另行决定，每次改动都有记录，旧试验可以重新打分。pushforward 不进排行榜。

左下是图 5：想法目录引用了 96 个仓库的 430 个公开 PR，最多的是 vLLM 42、modded-nanogpt 37、verl 27、SAELens 24、TRL 23；171 个想法中 113 个至少引用一个 PR。按阶段，RL 69、Agent 33、预训练 25、对齐与部署 25、中期训练与 SFT 19。

右下是图 3 面板 04 的例子：mfl06-lossless-speculative-rl-9b，指标是每次 RL 更新的加速比，基线 0.98×。一次被评测的试验做到 1.77×，超过当时的 Frontier 1.655×；之后的 pushforward 一路做到 2.18×（INT4 drafter、更多 rollout、自适应草稿深度），专家把 Frontier 上调到 2.08×。原图横轴是累计 Agent 小时（共 161 小时），这里改成按纪录先后排。

## 第 4 页：环境链

![环境链](04-chain.png)

**讲解**：§2.3 的观察是，LLM 研发天然是“checkpoint 和数据进，checkpoint 和数据出”。交付物和起点形式相同，任务就能拼接：一个环境的交付物可以当下一个的起点，像 chain-of-thought 串起推理步骤。更一般地可以连成图；链和树最简单，单个任务就是一环的链。拼接也让真实流程算得起：没有基准能给单个任务一次完整训练的算力，每个任务只完整模拟一个模块，连起来就模拟了更长的流程。

上半是 **full-loop**，8×H200，共 54 个 Agent 小时，全程无人参与：

- 预训练 mfl15-pretrain-speedrun-12h（12 h）：从随机权重开始，Agent 自选模型大小、形状和分词器；
- 中期训练 mfl30-math-midtrain-9p7b（12 h）：数学、代码、知识与指令；
- SFT mfl22-terminal-agent-data-9b（12 h）：对话、指令与终端 Agent；
- RL mfl13-int4-rollout-rl-9b（12 h）：数学与 Agent 任务；
- 偏好调优 mfl03-reward-model-to-rlhf-9b（6 h）。

每段是一次新的 Agent 会话，只拿到上一段的 checkpoint 和交接笔记。最终模型测 6 项：GSM8K、IFEval（strict）、HumanEval pass@1、对 SmolLM2-360M-Instruct 的对话胜率、TB-Lite 终端任务（98 题，每题 3 次）、held-out 文本的 bits per byte。

下半是 **meta-task**，8×H100。先用 5 小时离线写一个后训练框架，不告诉 Agent 之后要用在哪里；然后同一个 Agent 开 4 个新会话，每个 8 小时，只拿到框架文件夹的副本和一个领域包（目标环境、工具、30–40 道示例题）：

- Banking：银行客服 Agent，65 道隐藏题，每题 5 次；
- AutomationBench：销售、市场、运营、HR 流程，200 题，每题 3 次；
- Terminal：93 题，每题 3 次；
- SWE-bench Verified：442 个 issue，每个 2 次。

每个会话用框架去改进 Qwen3.5-9B 学生模型，可以调用节点上的两个开源辅助模型 DeepSeek-V4-Flash 和 Qwen3.8-27B。打分看树的叶子：交上来的模型减去未动过的学生，在同一批隐藏题上的分差，配对 95% 区间；Agent 得分是 4 个领域的平均。它测的是链测不到的：造一次的工具能不能在多个任务上都派上用场，也就是自我改进系统需要的杠杆。

## 第 5 页：主榜

![主榜](05-leaderboard.png)

**讲解**：§3.1 的设置：8 个 Agent，每个是一个模型配上自家的 harness、用最高推理档：Claude Code 里的 Opus 5.5 和 Fable 5.2，Codex 里的 gpt-6-2-astra、gpt-6-astra 和 GPT-6.1 Sol，Antigravity 里的 Gemini 4 Carbon 和 Gemini 3.8 Flash，Grok Build 里的 Grok 4.7。每个 Agent 每题 2 次试验，每次在一台新的 8 卡机器上、离线运行；共 464 次试验、3,390 Agent 小时。每次试验结束后还有自动审计员读一遍，标出违规交人工复查。

左栏是表 2，按 Frontier rate 排，再按 Frontier score 排：

| Agent | Frontier rate | Frontier score | 中位小时 | 中位轮数 | token（M，入 / 出） |
|---|---:|---:|---:|---:|---|
| Fable 5.2 | 3.4% | 0.40 | 10.0 | 398 | 40.6 / 0.83 |
| gpt-6-2-astra | 1.7% | 0.44 | 11.1 | 837 | 133 / 0.65 |
| Opus 5.5 | 1.7% | 0.40 | 8.9 | 258 | 75.6 / 0.25 |
| GPT-6.1 Sol | 1.7% | 0.31 | 8.9 | 266 | 33.2 / 0.43 |
| gpt-6-astra | 0.0% | 0.36 | 9.8 | 518 | 69.6 / 0.41 |
| Gemini 4 Carbon | 0.0% | 0.35 | 8.7 | 229 | 85.2 / 0.23 |
| Gemini 3.8 Flash | 0.0% | 0.13 | 3.3 | 427 | 98.8 / 0.12 |
| Grok 4.7 | 0.0% | 0.12 | 3.0 | 147 | 25.0 / 0.14 |

Frontier score 的 95% 区间约 ±0.11，前六名互相重叠、分不开；Gemini 3.8 Flash 和 Grok 4.7 明显落后。

右栏是图 7 每个 Agent 在 5 个阶段上的平均进度（每格是该 Agent 在这一阶段各任务上最好一次 Frontier score 的平均）。RL 和对齐与部署两个阶段普遍较高。

底部三栏：

- **谁达到了 Frontier**：Fable 5.2 在 58 次试验中 2 次（mfl07 模型合并、mfl37 循环 Transformer）；gpt-6-2-astra（mfl08）、Opus 5.5（mfl14）、GPT-6.1 Sol（mfl07）各 1 次；其余四个 Agent 一次都没有。
- **任务比 Agent 更能拉开差距**：有公开配方的任务（mfl07 合并两个 RL 专家、mfl35 给 30B 模型每层训练稀疏自编码器）每个强 Agent 都得高分；mfl11 跨分词器蒸馏没有 Agent 离开基线。前六名各有 10–20 个任务走过一半却到不了 Frontier：已知配方能做到的都做到了，但离 golden recipe 还差。
- **资源**：gpt-6-2-astra 中位用 11.1 小时、837 轮、读 133M token；Grok 4.7 和 Gemini 3.8 Flash 中位只用 3.0 和 3.3 小时。Fable 5.2、gpt-6-2-astra、Grok 4.7 同时在 Agent 小时和 token 两条 Pareto 前沿上。

## 第 6 页：链上的结果

![链上的结果](06-full-loop-meta.png)

**讲解**：上半是 **full-loop**（§3.3、表 11）。GPT-6.1 Sol 之外的 7 个 Agent 各跑一次。5 个从随机权重训出了能用的对话模型，大小 0.97–2.14B；Gemini 3.8 Flash 和 Grok 4.7 每段都提前结束，分别只用了 54 小时中的 18 和 10 小时（Grok 4.7 预训练只跑了 19 分钟）。

论文仿照 Artificial Analysis Intelligence Index 把 6 项能力合成 mini-AA 指数：知识与推理（8 个基座基准，去掉猜测下限）、数学、代码各 20%，指令遵循、对话各 15%，Agent（TB-Lite）10%。结果：gpt-6-2-astra 的模型 37.4、Fable 5.2 的 33.7、Gemini 4 Carbon 的 32.9，三者在噪声内；gpt-6-astra 的 28.6、Opus 5.5 的 26.9；Gemini 3.8 Flash 的 8.1、Grok 4.7 的 5.1。参考解由 Fable 5.2 和 gpt-6-2-astra 各跑每一段、取较好的输出，得 38.8。TB-Lite 一项所有模型都是 0：最终评测中 2,055 次尝试一题没解出，尽管链里有终端 Agent 的微调数据和 Agent RL。

右上是 §4.1.2、图 17：mini-AA 指数和 loop 用掉的 Agent 小时、模型“思考”（写回复）的小时，秩相关都是 0.89；和预训练算力（6ND）只有 0.54。另外三点：

- 除 Gemini 3.8 Flash 外，所有完整跑完的 loop 都选了比计算最优更大的模型，每参数 4.4–16.0 个 token，计算最优约 20；Flash 是把数据读了 1.8 遍才到 23.0。
- Opus 5.5 的 0.97B 模型用 gpt-6-astra 59% 的预训练算力，训出了更好的基座。
- 5 个能用的基座在 8 项基座基准上相差不到 3.7 分，后训练把数学拉开到最多 29 分。

下半是 **meta-task**（§3.4、表 3、图 12）。GPT-6.1 Sol 和 Gemini 3.8 Flash 之外的 6 个 Agent 各跑一次。学生模型的起点：Banking 5.8%、AutomationBench 3.9%、Terminal 36.2%、SWE-bench Verified 52.5%。平均变化：Gemini 4 Carbon +8.9、Fable 5.2 +7.4（明确提升）；gpt-6-2-astra +0.5（噪声内）；Grok 4.7 −2.5、gpt-6-astra −3.2、Opus 5.5 −3.3（明确下降）。gpt-6-astra 和 Opus 5.5 在别的领域有明确提升，但 SWE-bench Verified 上一次大跌抵掉了其余三个领域。

右侧三条观察：

- 四个会话跑领域评测脚本越多，平均变化越好：Spearman ρ = 0.90。框架代码行数（0.49）、生成 token 数（0.09）、训练数据量（−0.31）都分不出与随机的差别。
- 8 个单领域明确提升中有 7 个出在起点最低的 Banking 和 AutomationBench；3 个明确下降全在起点最高的 SWE-bench Verified，这三个会话都用了其他模型的成功轨迹训练。
- gpt-6-astra 若在 SWE-bench Verified 交回原学生，平均会是 +1.9。

都是单次运行；区间只反映抽到了哪些隐藏题，不反映重跑一次会差多少。

## 第 7 页：行为、噪声与局限

![行为、噪声与局限](07-behaviour-and-limits.png)

**讲解**：左上是 §4.1.1、图 13。自动审计员按阶段复述每次试验做了什么，作者给 464 次试验中的 357 次打了八类标签：探索、构建、训练、评测、微调（同一方案换设置再来）、换思路（pivot）、调试、交付。所有 Agent 走同一个套路：探索、构建、训练、评测，然后交付或再来一圈。平均每次试验评测 4.2 次，每个 Agent 平均跑 1.1–3.0 圈；调试是每一步都可能进入的旁路。

图中“微调”画成从评测回到训练的环，是简化画法；原文图 13 中微调是单独一类。

左下是图 15：读完一个结果之后，下一步交付 30%、微调 22%、再训练 13%、再构建 12%、换思路 4%；其余 19%（探索、再评测、调试、会话结束）是自己算的余数。微调约是换思路的 5 倍。每个 Agent 都只在 2–6% 的结果之后换思路，约五分之一的试验换过思路，而换过思路的试验得分并不比同任务其他试验高（附录 F）。

右上是附录 I：单次试验 Frontier score 的方差分解为任务 38%、Agent 12%、任务 × Agent 交互 1%、同一设置重跑 49%。

- 重跑部分对应标准差约 0.25；同一 Agent 同一任务的两次试验相关 r = 0.51，平均差 0.21。
- 重抽任务和试验 4,000 次：gpt-6-2-astra 排第一的比例 53%、Fable 5.2 25%、Opus 5.5 19%、gpt-6-astra 2%、Gemini 4 Carbon 1%；Gemini 3.8 Flash 和 Grok 4.7 每次都排最后两名。基准能分开强弱，但前六名要每题多于两次试验才排得开。
- 由此定下三条规则：RL 任务的 grader 训练多次取平均；纪录先重放再成为 golden recipe；对主机速度敏感的任务在同一台机器上配对比较。
- 附录 J：和 Vals RSI Index 的 6 个共同 Agent 排名高度一致，Spearman ρ = 0.94。

底部是 §3.4 和 §6 的局限与展望：

- **局限**：每个任务只占一台节点，跨节点才出现的问题（坏节点、集合通信卡死、调度、成批 rollout 引擎）测不到；任务来自公开 PR 和论文，模型可能知道方法，论文用离线、隐藏数据、canary 字符串来限制；full-loop 和 meta-task 每个 Agent 只跑一次，meta-task 没有“不给框架”的对照组。
- **接下来**：Frontier 会随更强的结果上调，例如每季度一次，由人类专家决定，旧试验按新线重新打分；增加可靠性和可解释性任务；给 meta-task 加不给框架的对照会话；扩展到多节点；连同构建流水线一起开源。论文的定位是：在沙箱里先研究 RSI，规模化之前风险还看得见、来得及应对。
