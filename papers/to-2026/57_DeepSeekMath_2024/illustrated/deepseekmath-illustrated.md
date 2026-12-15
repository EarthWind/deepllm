# DeepSeekMath：Pushing the Limits of Mathematical Reasoning in Open Language Models — 图解

## 论文信息

- 论文：[arXiv:2402.03300v3](https://arxiv.org/abs/2402.03300)（Zhihong Shao、Peiyi Wang、Qihao Zhu、Runxin Xu、Junxiao Song、Xiao Bi、Haowei Zhang、Mingchuan Zhang、Y.K. Li、Y. Wu、Daya Guo；DeepSeek-AI / 清华大学 / 北京大学；首次公开 2024-02-05，本图解依据 v3，2024-04-27）· 本地 PDF：[DeepSeekMath_Pushing_the_Limits_of_Mathematical_Reasoning_arXiv_v3.pdf](../DeepSeekMath_Pushing_the_Limits_of_Mathematical_Reasoning_arXiv_v3.pdf)
- 配套导读：[DeepSeekMath 原理导读](../57_DeepSeekMath_2024_原理.md) · 故事版：[DeepSeekMath_2024_storytelling.html](../DeepSeekMath_2024_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：
  - 蓝：数据与预训练，包括 DeepSeekMath Corpus、代码底座、Base 模型，以及第 3 页本文采用的“代码 → 数学”设置。
  - 橙：GRPO 与强化学习，包括组内优势、RL 模型、GRPO 的梯度系数。
  - 灰：基线与对照，包括其他数学语料、PPO 的价值模型、RFT / Online RFT 等其他方法，以及 RL 之前的 Instruct 模型。
  - 黑：其余中性部件（SFT 阶段、流程框）。
- 数值口径：公式、超参数和实验数字都取自 arXiv:2402.03300v3（§1–§6、表 1–10、附录 A.1）。另有两类标注：
  - **读图近似**：论文图 5、6、7 只给曲线、没给数值表，页面上的数值是从 PDF 渲染图上读出的近似值，只用来表现趋势：
    - 图 5：各方法约 8800 步时的 GSM8K / MATH（第 6 页）；
    - 图 6：迭代 RL 各轮的峰值（第 6 页）；
    - 图 7：Maj@K 与 Pass@K 曲线（第 7 页）。其中 MATH 的 RL Maj@64 ≈ 60.9 与摘要的“64 路自洽 60.9%”一致。
  - **自己算**：按原文数字推算，不是原文给出的结论。包括：
    - 500B 配比中各来源约消费的 token 数，以及 120B 语料约被读 2.3 遍（第 1 页）；
    - 第 5 页 G = 4 的优势计算例子（奖励值是示意，优势由论文公式算出）。
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：DeepSeekMath 分三步走：先从 Common Crawl 迭代挖出 120B token 的数学网页，在代码模型 DeepSeek-Coder-Base-v1.5 7B 上继续训练 500B token；再用 776K 条 CoT / PoT / 工具式样本做 SFT；最后用 GRPO 做强化学习。GRPO 是去掉价值模型的 PPO，基线改为同题一组回答的平均奖励。MATH 上 RL 模型的 CoT Top-1 是 51.7%，开源模型第一次不靠工具、不投票越过 50%。

右侧是三个阶段与对应的 MATH 分数：Base 36.2（少样本 CoT），Instruct 46.8，RL 51.7（都是 CoT Top-1，不用工具、不投票）。

底部四个数字：

- 120B：35.5M 个数学网页，fastText 迭代 4 轮（§2.1）；
- 64.2 / 36.2：Base 的 GSM8K / MATH，超过 Minerva 540B 的 58.8 / 33.6（表 2）；
- 51.7%：RL 的 MATH Top-1；同一模型 64 路自洽投票为 60.9%（摘要）；
- 0 个价值模型：GRPO 用同题 G 个回答的平均奖励当基线（§4.1.1）。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：三列对应三个阶段。

- **① 继续预训练**（§2.3）：起点是 DeepSeek-Coder-Base-v1.5 7B 学习率衰减前的检查点（表 4 中带 † 的那一行）。500B token 的配比：DeepSeekMath Corpus 56%、GitHub 代码 20%、arXiv 10%、中英通用文本 10%、AlgebraicStack 4%。峰值学习率 4.2e-4，batch 10M token，其余沿用 §2.2.1 的设置。按配比算，120B 的语料被读了约 280B token，约 2.3 遍（自己算）。
- **② 数学 SFT**（§3）：776K 条中英文样本，三种格式：CoT（自然语言推导）、PoT（写程序，执行结果即答案）、工具集成推理（推理与代码交替）。英文部分是 GSM8K / MATH 题配工具式解答、MathInstruct 子集、Lila-OOD 训练集；中文部分是 K-12 题，76 个子主题。训练 500 步，batch 256，恒定学习率 5e-5，样本拼接到 4K。
- **③ GRPO**（§4.2）：只用 SFT 数据里 GSM8K / MATH 类的 CoT 题，约 144K 道；其他题刻意不用，留来看域外效果。每题采 64 个回答；奖励模型基于 Base 7B 训练（学习率 2e-5）；策略学习率 1e-6，KL 系数 0.04，最大长度 1024，batch 1024，每次探索后只更新 1 次。

底部是 MATH 上的五个数字。它们分属不同模型和协议：36.2（Base，少样本 CoT）、46.8（Instruct，CoT Top-1）、51.7（RL，CoT Top-1）、58.8（RL，工具集成 Top-1）、60.9（RL，64 路自洽投票）。同协议下 GRPO 带来的是 46.8 → 51.7（+4.9），不是 36.2 → 51.7。

## 第 2 页：数据——迭代挖掘 120B 数学网页

![数据流水线](02-data-pipeline.png)

**讲解**：左栏是论文图 2 的四步循环（§2.1）：

1. **训练 fastText**：第 1 轮从 OpenWebMath 随机取 50 万页当正例，从 Common Crawl 随机取 50 万页当负例。向量维度 256，学习率 0.1，word n-gram 最长 3，最小词频 3，训练 3 轮。
2. **召回**：Common Crawl 先做 URL 去重和近似去重，剩 40B 个 HTML 页面。按分类器分数排序，只留头部。保留多少用预训练实验来定（比较了 top 40B / 80B / 120B / 160B token），第 1 轮留 top 40B token。
3. **找数学域名**：同一 base URL 的网页算一个域名；第 1 轮收录比例超过 10% 的域名判为数学相关，例如 mathoverflow.net。
4. **人工标 URL 路径**：在这些域名里人工标出数学内容的路径（如 mathoverflow.net/questions），路径下还没被收录的网页加入种子，再训下一轮分类器。

4 轮后得到 35.5M 个网页、120B token。第 4 轮时约 98% 的数据已经在第 3 轮收录，于是停止。这说明的是“这套发现机制饱和了”，不是“网上所有数学网页都找到了”。

右栏是去污染：对照英文 GSM8K、MATH 与中文 CMATH、AGIEval。训练文本中任何一个 10-gram 与评测文本的子串完全相同，就删掉这段文本；评测文本短于 10-gram 但至少有 3-gram 时，用精确匹配过滤。它只能抓原文复制，改写、翻译、换数字抓不到。

底部是表 1：同一个 DeepSeek-LLM 1.3B 在每种语料上各训 150B token，少样本 CoT 评测。DeepSeekMath Corpus 在 GSM8K、MATH、CMATH 上都最好（23.8 / 13.6 / 41.5）。较小的语料要重复多遍才能训满 150B，论文图 3 显示它们的曲线较早进入平台期。MathPile（85% 以上是 arXiv）在中文 CMATH 上从 12.3 掉到 1.2。

## 第 3 页：代码先行有用，arXiv 没用

![代码与 arXiv](03-code-and-arxiv.png)

**讲解**：§5.1 的控制实验用 DeepSeek-LLM 1.3B。这里的 DeepSeekMath Corpus 指第 2 轮采集得到的 89B token 版本。

左栏是表 6、表 7，数学阶段都是 150B token：

- **代码 400B → 数学 150B**（DeepSeekMath 的实际做法）：不用工具的 GSM8K / MATH 最好（21.9 / 15.3），用 Python 的 GSM8K / MATH（17.4 / 9.4）也明显好于“通用 400B → 数学 150B”（14.3 / 6.7）。
- 两阶段的代价是**遗忘代码**：代码阶段结束时 HumanEval / MBPP 为 25.0 / 40.0，数学阶段后掉到 12.2 / 17.0。
- **代码 + 数学混训**：代码能力保住了（29.3 / 39.4），工具数学最好（19.7 / 13.5），但不用工具的数学变差（17.6 / 12.1）。论文猜测 1.3B 容量不够同时吸收两类数据。

右栏是表 8、表 9：直接用两份现成 arXiv 语料做数学训练。MathPile 8.9B token、85% 以上是 arXiv 论文；ArXiv-RedPajama 28.0B token，是全部 arXiv LaTeX 去掉导言、注释、宏和参考文献。DeepSeek-Coder-Base-v1.5 7B 各训 40B token 后，GSM8K、MATH 都没有提升，miniF2F-test 从 21.7 掉到 16.4 / 11.9。1.3B 模型（各训 150B token）结果类似。作者也列了三条保留：没测定理非形式化等任务，没测与其他数据混合，没测更大模型。最终 500B 配比里仍放了 10% arXiv。

## 第 4 页：从 PPO 到 GRPO

![PPO 到 GRPO](04-ppo-to-grpo.png)

**讲解**：按论文图 4 重画。

**PPO**（式 1、2）：每题采 1 个回答 o。参考模型的 KL 惩罚按 token 加进奖励：r_t = r_φ(q, o_≤t) − β log(π_θ/π_ref)。GAE 再结合价值函数 V_ψ 算出优势 A_t。问题有两个：价值模型通常和策略一样大，多一份显存和计算；奖励模型往往只给最后一个 token 打分，要训出每个 token 都准的价值函数很难。

**GRPO**（式 3、4）：每题采 G 个回答，奖励模型给出 r_1…r_G，组内计算 (r_i − mean)/std 得到优势，不需要价值模型。论文给的理由：组内相对比较与奖励模型的训练方式一致，奖励模型本来就是在同题回答的比较上训出来的。KL 不再进奖励，直接加在损失里，这样不会干扰优势计算。KL 用的是无偏估计 π_ref/π_θ − log(π_ref/π_θ) − 1，它始终非负。

底部是 GRPO 目标：先在每个回答内按 token 平均，再在 G 个回答之间平均；裁剪项与 PPO 相同。DeepSeekMath-RL 取 G = 64、β = 0.04。

## 第 5 页：组相对优势——结果监督与过程监督

![组相对优势](05-group-advantage.png)

**讲解**：用小例子手算（奖励值是示意，优势由论文公式算出）。

- **结果监督**（§4.1.2）：奖励模型只在每个回答结尾打一个分。4 个回答的奖励 0.2 / 0.9 / 0.4 / 0.9，组均值 0.60，标准差 0.31（总体标准差，与配套代码 `deepseekmath_grpo_minimal.py` 一致；论文没写用哪种）。每个回答所有 token 的优势都等于 (r_i − mean)/std：−1.30、+0.97、−0.65、+0.97。高于组平均的整条加概率，低于的整条减概率。缺点是前面推对、最后算错时，所有 token 一起被罚。
- **过程监督**（§4.1.3，沿用 Math-Shepherd）：过程奖励模型在每一步结尾打分。先用本组所有步骤分数 R 的均值和标准差做归一化；token t 的优势是 t 之后所有步骤归一化分之和。例子里 o₁ 第 3 步只得 0.1，第 3 步的 token 罚得最重（−2.22）。前两步做对，自身的正分抵掉一部分，但优势是对后续所有步骤求和，所以前缀仍然为负（−2.05、−1.54）。o₂ 三步都对，越靠前的 token 优势越大。

底部是迭代 GRPO（§4.1.4，算法 1）：用当前策略采样，构造新的奖励模型训练集，继续训练奖励模型（混入 10% 历史数据回放），把参考模型换成当前策略，再用新奖励模型继续 GRPO。论文做了 2 轮迭代。由于每次探索后策略只更新 1 次，π_θold = π_θ，所以 clip 实际上不起作用（附录 A.1.5 的分析即基于这一点）。

## 第 6 页：统一范式

![统一范式](06-unified-paradigm.png)

**讲解**：§5.2.1 把各种后训练方法的梯度写成同一个形式（式 5）：∇J = E_(q,o)∼数据源[(1/|o|) Σ_t GC(q, o, t, 奖励) · ∇log π_θ(o_t | q, o_<t)]。差别只在三个旋钮：

- **数据源**：离线（SFT 数据、SFT 模型的采样）还是在线（当前策略的采样）；
- **奖励函数**：规则（答案对不对）还是模型（奖励模型打分）；
- **梯度系数 GC**：SFT 恒为 1；RFT 与 Online RFT 答对为 1、答错为 0；DPO 为 σ(β 对数比之差)，对 o⁺ 加、对 o⁻ 减；PPO 为 GAE 优势 A_t；GRPO 为 Â_{i,t} + β(π_ref/π_θ − 1)（式 21）。

右栏是图 5（DeepSeekMath-Instruct 1.3B，读图近似）：

- **在线 > 离线**：Online RFT 前期与 RFT 相当，后期拉开差距。后期策略与 SFT 模型差别变大，实时采样的优势才显现。
- **可正可负的系数 > 只奖励对的**：GRPO 超过 Online RFT。Online RFT 不惩罚错误回答，对所有正确回答一视同仁；GRPO 按奖励大小区别加减。
- **按步骤的系数 > 整条一个系数**：GRPO + PS 超过 GRPO + OS。

底部是图 6（DeepSeekMath-Instruct 7B 的迭代 RL，读图近似的峰值）：GSM8K 82.9 → 约 87.0 / 88.2 / 89.0，MATH 46.8 → 约 49.9 / 52.2 / 51.7。论文结论是迭代 RL 明显有效，第 1 次迭代提升最大。

## 第 7 页：结果，以及 RL 改变了什么

![结果](07-results-and-why.png)

**讲解**：左栏是表 5 中 Instruct → RL 的 Top-1：

- CoT：GSM8K 82.9 → 88.2，MATH 46.8 → 51.7（域内）；MGSM-zh 73.2 → 79.6，CMATH 84.6 → 88.8（域外）。
- 工具集成：GSM8K 83.7 → 86.7，MATH 57.4 → 58.8，MGSM-zh 72.0 → 78.4，CMATH 84.3 → 87.6。

RL 只用了 GSM8K / MATH 类的 CoT 题，却在全部指标上提升。论文称 DeepSeekMath-RL 7B 超过 7B–70B 的所有开源模型和大多数闭源模型，但在 MATH 上仍低于 GPT-4（52.9）和 Gemini Ultra（53.2）。

右栏是图 7（温度 0.7，读图近似）：RL 后 Maj@K 整体上移，Pass@K 几乎不变。MATH 上 Maj@64 约 59.8 → 60.9，Pass@64 约 87.3 → 86.8；GSM8K 上 RL 的 Pass@K 在 K ≥ 8 时反而略低。

底部左是论文的解释（§5.2.2）：RL 让输出分布更稳，把已经在 Top-K 里的正确答案推到前面，而不是增强了根本能力。论文还引用了“SFT 模型在推理任务上对齐不足”的观察。底部右是作者给的下一步（§5.2.3）：数据源要用 SFT 之外的题、配合树搜索等更强的采样；算法要对噪声奖励鲁棒（PRM800K 约 20% 的标注有误）；奖励模型要能泛化到域外、表达不确定性，并高效构建过程奖励模型。

## 总结：3 个核心要点

1. **数据工程是能力的大头**：fastText 分类器加上“域名 → URL 路径”的人工补漏迭代 4 轮，从 Common Crawl 得到 120B token 数学网页。1.3B 控制实验中它全面胜过 MathPile、OpenWebMath、Proof-Pile-2；Base 7B 在 GSM8K / MATH 上超过 Minerva 540B。
2. **代码底座有用，arXiv 没用**：先学代码再学数学，无工具和有工具的数学都更好，但会遗忘代码，所以最终配比保留 20% 代码；单独用 arXiv 做数学训练，在所测基准上没有收益。
3. **GRPO = 去掉价值模型的 PPO**：同题采 G 个回答，用组内标准化的奖励当优势，KL 直接放进损失。它让 MATH 从 46.8 升到 51.7，域外也同步提升；但 Maj@K 升、Pass@K 不升，说明这一版 RL 主要是把已有的正确解推到前面。
