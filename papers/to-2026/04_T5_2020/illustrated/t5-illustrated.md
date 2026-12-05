# Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer — 图解

## 论文信息

- 论文：[arXiv:1910.10683](https://arxiv.org/abs/1910.10683) · [JMLR 21 (2020)](https://www.jmlr.org/papers/v21/20-074.html) · 本地 PDF（arXiv v4，即 JMLR 版）：[Exploring_the_Limits_of_Transfer_Learning_with_a_Unified_Text-to-Text_Transformer.pdf](../Exploring_the_Limits_of_Transfer_Learning_with_a_Unified_Text-to-Text_Transformer.pdf) · [Google 官方实现](https://github.com/google-research/text-to-text-transfer-transformer)
- 配套导读：[T5 原理导读](../04_T5_2020_原理.md) · 故事版：[T5_2020_storytelling.html](../T5_2020_storytelling.html)
- 风格：paper-figure（16:9，3200×1800），与 [BERT 图解](../../01_BERT_2018/illustrated/bert-illustrated.md)、[RoBERTa 图解](../../33_RoBERTa_2019/illustrated/roberta-illustrated.md)一致
- 页数：10（封面 + 9 页）
- 颜色：蓝 = 受控基线（标准 Encoder–Decoder、先预训练再微调、34B token 预算）；橙 = 论文得出的选择，也是最终 T5 的配置（text-to-text、span corruption、C4、多任务预训练、规模）；灰 = 比较过但没选的方案，或此前最好成绩
- 数值取自原文 Table 1–15 与正文；第 03 页的掩码矩阵、第 04 页的例句沿用论文 Figure 2–3 的示意，不是实验数据
- 原文 Table 10 中 Adapter d = 2048 一行与 d = 128 一行数值完全相同，疑为排版错误，第 06 页未列
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：T5 先把所有 NLP 任务改写成“文本进、文本出”，然后固定一个基线、每次只改一个因素，把迁移学习的五个维度各比了一遍，最后把结论合起来放大到 110 亿参数。右侧是这五个维度：架构选标准 Encoder–Decoder，预训练目标选 span corruption（平均长度 3，破坏 15%），数据选干净、够大、不重复的 C4，迁移方式选多任务预训练后再全参数微调，规模上同时加大模型和训练 token。底部四个数字：24 项任务中 18 项刷新纪录（翻译 3 项未赢），GLUE 测试平均 90.3，SuperGLUE 88.9（人类 89.8），SQuAD 验证集 EM 91.26。

## 第 1 页：Text-to-text 统一格式

![Text-to-text](01-text-to-text.png)

**讲解**：左侧是论文 Figure 1 与 §2.4 的五个例子：翻译、CoLA、MNLI、STS-B、摘要都在输入前加一个任务前缀，答案直接写成字符串。前缀措辞本身算超参数，论文发现换个说法影响不大。统一之后，模型、损失（最大似然 + teacher forcing）、超参数、解码和评测方式对所有任务都相同，这才让后面的大规模比较成为可能。右侧是几类不那么“像文本”的任务：分类输出标签词，输出不在标签集里就算错；STS-B 的 1–5 分四舍五入到 0.2，变成 21 类；Winograd 类任务把歧义代词用星号标出，让模型输出它指代的名词短语；WSC 只用正例训练，再补约 1000 条 DPR；微调时把 GLUE、SuperGLUE 各自拼成一个任务（只有 §3.7 的最终模型逐任务微调）。

## 第 2 页：受控基线

![受控基线](02-baseline.png)

**讲解**：基线的 Encoder 和 Decoder 各 12 块，每个栈相当于一个 BERT_BASE（768 维、FFN 3072、12 头），合计约 2.2 亿参数。与原版 Transformer 只差三处：LayerNorm 不加偏置、放在子层输入端（pre-norm）、用相对位置偏置（每个头一套标量，32 个桶对数加宽到偏移 128，各层共享）。训练配置：预训练 2^19 步、每批约 2^16 token，共约 34B token，远少于 BERT 的约 137B 和 RoBERTa 的约 2.2T，这是为了让上百组实验算得起；AdaFactor，学习率 1/√max(n, 10^4)；微调 2^18 步，恒定 0.001；SentencePiece 32K 词表，用英、德、法、罗 10:1:1:1 的语料训练。右侧 Table 1：10 次独立训练的均值与标准差，以及不预训练的对照。预训练让 SQuAD 从 50.31 升到 80.88，只有数据很多的 EnFr 几乎不受益。

## 第 3 页：架构对比

![架构对比](03-architectures.png)

**讲解**：左上是 Figure 3 的三种注意力掩码：全可见（Encoder）、因果（Decoder / 语言模型）、带前缀的因果（Prefix LM）。左下是参与比较的五种结构，按参数量 P 与计算量 M 对齐：12+12 层 Encoder–Decoder 有 2P 参数，但计算量与 12 层 LM 相同，因为编码器只处理输入、解码器只处理输出。右侧 Table 2：Encoder–Decoder 加去噪目标在 7 项上都最好；编解码共享参数只掉一点（GLUE 82.81 vs 83.28），层数减半则明显变差；共享参数的 Enc-Dec 胜过 Prefix LM，说明显式的 cross-attention 有用；纯因果 LM 最差。在图中三项指标上，去噪目标几乎总胜过语言模型目标（仅 LM 结构的 SuperGLUE 例外）。

## 第 4 页：预训练目标

![预训练目标](04-objectives.png)

**讲解**：上方是 Figure 2 的基线目标：随机丢掉 15% 的 token，连续被丢的合成一段换成唯一的 sentinel（<X>、<Y>），目标只写被丢的片段并以 <Z> 结束。下方是 Figure 5 的四步探索，数字为 GLUE / SuperGLUE：① 大方向上，BERT 式去噪（82.96）明显好于 Prefix LM（80.69）和打乱顺序再还原（73.17）；② 换破坏方式，MASS 式、片段换 sentinel、直接删除差别都小，后两种目标更短；删除法 GLUE 更高主要靠 CoLA，SuperGLUE 反而低；③ 破坏比例 10%–25% 影响有限，50% 时 GLUE、SQuAD 下降，沿用 15%；④ 刻意按片段破坏，平均长度 3 在多数非翻译任务上略好，序列也更短，最终 T5 采用。论文的结论是：去噪目标之间差别不大，应按计算成本挑短目标。

## 第 5 页：C4 与数据实验

![C4 与数据](05-c4-data.png)

**讲解**：左侧是 C4 的清洗规则（§2.2）：以 2019 年 4 月的 Common Crawl 为起点，按行去掉不以句末标点结尾、少于 5 个词、含 Javascript 或政策声明的行；按页丢掉少于 3 句、含脏词、含 lorem ipsum 或花括号的页面；删引用标记；三句片段去重；langdetect 判为英文概率 ≥ 0.99。结果约 750GB。中间 Table 8：不过滤的 C4（6.1TB）每项都比 C4 差；领域对口的小语料能在个别任务上更好，例如 Wikipedia + TBC 让 MultiRC EM 从 25.78 升到 50.93，RealNews-like 让 ReCoRD EM 从 68.16 升到 73.72；但这类语料往往很小，WebText-like 从 12 个月的 Common Crawl 里筛完只有 17GB。右侧 Table 9：只取 C4 前 N 个 token 反复训练，重复 64 次影响不大，到 1,024 次和 4,096 次明显变差，训练 loss 也明显更低，作者推测是在记忆数据。

## 第 6 页：训练策略

![训练策略](06-training-strategy.png)

**讲解**：左侧 Table 10：只更新部分参数的方法都不如全参数微调。Adapter 的内部维度要和任务数据量匹配，SQuAD 用 d = 32 就接近基线，EnFr 用 d = 32 只有 17.88 BLEU；逐层解冻各项略低，但微调更快。中间 Table 11：在 text-to-text 下多任务学习就是按比例混合数据集。三种比例策略都不如“预训练 + 微调”：均等混合最差；按样本数比例时多数任务存在一个 K 的甜点区；温度法 T = 2 在多数任务上最好。右侧 Table 12：先在多任务混合上预训练、再逐任务微调（83.11）与基线（83.28）相当，还能在预训练全程监控下游表现，最终 T5 采用；留一法只略差，说明没有严重的任务干扰；去掉无监督任务后，除翻译外全面变差。

## 第 7 页：4 倍算力怎么花

![扩展规模](07-scaling.png)

**讲解**：Table 13 以基线为起点，比较七种配置。4 倍步数和 4 倍批量差不多；加大模型比只多训更好，2× 模型训 2× 步数（GLUE 86.18）与 4× 模型（85.91，SuperGLUE 78.04）差别不大，说明“更大”和“更久”可以互补；4 个独立模型的集成在 CNNDM、EnDe、EnRo 上胜过其他一切，但在 SuperGLUE 上没有明显提升。代价也不同：大模型让微调和推理更贵，小模型多训的成本可以分摊到许多下游任务。底部 Table 15：把基线训到与 T5 相同的约 1T token（Baseline-1T）仍不如 T5-Base，后者 7 项全部更高，说明除了规模，研究得出的那些“非规模”选择也贡献了性能。

## 第 8 页：最终配方与五种规模

![最终配方](08-final-recipe.png)

**讲解**：左侧是从基线到最终 T5 的六处改动：目标换成平均长度 3 的 span corruption；训练量从约 34B token 加到 10^6 步 × 2^11 条 × 512 ≈ 1T token（约 32 倍），C4 足够大，不必重复数据；改为多任务混合预训练再逐任务微调；GLUE、SuperGLUE 的子任务单独微调，批量降到 8 条；WMT 与 CNN/DM 用 beam 4、长度惩罚 0.6；结果报告在测试集上（SQuAD 仍用验证集）。右上是五种规模：Small 6000 万、Base 2.2 亿、Large 7.7 亿、3B 约 28 亿、11B 约 110 亿；3B 和 11B 只加大 FFN 维度、头数和 d_kv，因为 TPU 最擅长大矩阵乘法。右下是多任务预训练时给无标注数据设的“人为数据集大小”，模型越大，无标注数据占比越高。

## 第 9 页：关键结果

![关键结果](09-key-results.png)

**讲解**：Table 14 报告了五种规模在全部任务上的测试成绩，24 项中有 18 项超过当时最好。左侧是 T5-11B 与此前最好的对比：GLUE 90.3（此前 89.4）、SuperGLUE 88.9（此前 84.6，人类 89.8）、SQuAD EM 91.26（此前 90.1）、CNN/DM ROUGE-2 21.55（此前 20.30）；三个 WMT 翻译任务都没赢，论文归因于只用英文预训练，而对手用了回译、跨语言预训练，En-De 的最好结果还用了更大的训练集。中间是同一配方下五种规模的变化，规模每升一档三项都上涨，SuperGLUE 从 63.3 涨到 88.9。右侧逐项注释：GLUE 上 MNLI、RTE、WNLI 领先最多，且是单模型对多模型集成；SuperGLUE 的 MultiRC、ReCoRD 超过人类，COPA、WSC 仍低于人类的 100%；SQuAD 已远超人类 EM，作者质疑继续提升的意义；CNN/DM 只在 ROUGE-2 上显著领先。

## 总结：3 个核心要点

1. **统一格式本身就是方法**：把所有任务写成文本到文本，模型、损失、解码和评测就都相同，迁移学习的各种做法才能在同一个坐标系里比较；分类、回归、指代消解都能用这种方式表达。
2. **受控比较得出的选择大多“朴素”**：标准 Encoder–Decoder、去噪目标、干净且足够大的语料、全参数微调。去噪目标之间差别不大，所以按算力挑目标更短的 span corruption；领域内语料有用，但小语料反复训练会伤性能。
3. **规模是最大的一项，但不是全部**：多给算力时加大模型最划算，11B 模型拿下 18 项纪录；同时 Table 15 表明，在相同的 1T token 下，研究得出的改动仍让 T5-Base 全面超过只加训练量的基线。
