# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding — 图解

## 论文信息

- 论文：[arXiv:1810.04805](https://arxiv.org/abs/1810.04805) · [ACL Anthology](https://aclanthology.org/N19-1423/) · 本地 PDF（arXiv v2）：[BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf](../BERT_Pre-training_of_Deep_Bidirectional_Transformers.pdf)
- 配套导读：[BERT 原理导读](../01_BERT_2018_原理.md) · 故事版：[BERT_2018_storytelling.html](../BERT_2018_storytelling.html)
- 风格：paper-figure（16:9，3200×1800），与 [Transformer 图解](../../00_Transformer_2017/illustrated/transformer-illustrated.md)、[ELMo 图解](../../32_ELMo_2018/illustrated/elmo-illustrated.md)一致
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 预训练得到的双向 Encoder 及其表示；橙 = 训练信号与微调时新增的部分（MLM 目标、NSP、输出层 W / S / E）；灰 = GPT、ELMo 与此前系统
- 数值取自原文 Table 1–8、正文与附录 A；第 03 页左栏的“绕回答案”示意与第 00 页的注意力可见矩阵是按论文文字画的示意图，不是实验数据
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：BERT 随机遮住 15% 的词，让多层 Transformer Encoder 同时利用左右两侧上下文把它们猜回来（MLM），并判断两段话是否相邻（NSP）；预训练后只加一个输出层整体微调。右侧用附录 A.1 的例句对比注意力可见范围：GPT 的因果 mask 让 [MASK] 只能看左边，BERT 的每个位置在每一层都能看全句。底部四个数字是摘要里的主要成绩。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：对应论文 Figure 1。左边是预训练：两段文本 A、B 拼成一条序列，[MASK] 位置的输出预测原词，[CLS] 的输出 C 做 NSP 二分类，标签全由语料自动生成。右边是微调：以 SQuAD 为例，问题作 A、段落作 B，只新增起点向量 S 和终点向量 E，BERT 由预训练参数初始化，所有参数一起更新；四类下游任务都只换输出层。底部是两种规模（BASE：12 层、768 维、12 头、1.1 亿参数，与 GPT 同规模；LARGE：24 层、1024 维、16 头、3.4 亿参数）和两种成本：预训练 4 天，微调在单块 Cloud TPU 上至多 1 小时。

## 第 2 页：输入表示与模型结构

![输入表示](02-input-representation.png)

**讲解**：左边重画 Figure 2：每个位置的输入是三个 embedding 之和——WordPiece 词片（3 万词表，playing 拆成 play + ##ing）、句子 A/B 的 segment embedding、学习得到的位置 embedding（最长 512）。[CLS] 永远在第一位，[SEP] 分隔两段。右边是 Encoder：几乎就是原版 Transformer 编码器，FFN 宽 4H、用 GELU，自注意力只遮 padding、不遮右侧；输出 C 作整句表示、$T_i$ 作每个 token 的表示。底部三条说明：[CLS]/[SEP]/段落 embedding 在预训练时就学（GPT 微调时才引入），“句子”可以是任意一段连续文本，MLM 在分词后按词片遮盖。

## 第 3 页：Masked LM

![Masked LM](03-masked-lm.png)

**讲解**：左栏解释为什么普通语言模型不能直接双向：如果要预测的词还留在输入里，第 1 层的邻居看过它、第 2 层再看邻居，答案就“绕”回来了（论文原话是 each word to indirectly "see itself"）。中栏是解决办法：随机选 15% 的位置，其中 80% 换成 [MASK]、10% 换成随机词、10% 不变，标签都是原词，损失只算这些位置。为什么不全换成 [MASK]：微调时没有这个符号。右栏是附录 Table 8：微调对比例很不敏感（MNLI 相差不超过 0.8），但只用 [MASK] 时冻结特征的 NER 降到 94.0，只用随机词也明显更差。底部是代价：每批只有 15% 的词提供信号，收敛比从左到右 LM 稍慢，但准确率几乎立刻反超；训 100 万步比 50 万步 MNLI 再高约 1.0。

## 第 4 页：NSP 与预训练配方

![NSP 与预训练配方](04-nsp-and-recipe.png)

**讲解**：左栏是附录 A.1 的 NSP 原例：50% 的 B 是 A 的真实下一段（IsNext），50% 随机取（NotNext），用 C 接线性层分类，最终准确率 97%–98%。中栏是语料：BooksCorpus 8 亿词 + 英文维基 25 亿词，强调用文档级语料而不是打乱句子的 Billion Word Benchmark，才能取到相邻段落和长序列。右栏是附录 A.2 的超参数：批 256 × 512 token、100 万步（约 40 个 epoch）、Adam lr 1e-4、warmup 1 万步后线性衰减、dropout 0.1、GELU；为省算力，前 90% 的步用长度 128，后 10% 用 512 学位置 embedding。底部列出附录 A.4 中 BERT 与 GPT 在语料、特殊符号、批大小、微调学习率上的四处差异，第 6 页的消融说明主要收益来自双向和预训练任务本身。

## 第 5 页：微调

![微调](05-fine-tuning.png)

**讲解**：上排对应 Figure 4 的四类任务：(a) 句对分类和 (b) 单句分类都用 C 接一个 $K\times H$ 的分类层；(c) 抽取式问答只新增 S、E 两个向量；(d) 序列标注对每个词的第一个词片打标签。左下是问答头的计算：起点概率 $P_i=\mathrm{softmax}(S\cdot T_i)$，片段得分 $S\cdot T_i+E\cdot T_j$（$j\ge i$）；SQuAD 2.0 把无答案视为起止都在 [CLS]，比较最佳片段与 $s_{null}+\tau$；SWAG 把四个候选各拼一条序列，对 C 的得分做 softmax。右下是附录 A.3 推荐的微调网格（批 16/32、lr 5e-5/3e-5/2e-5、2–4 轮），以及各任务实际用的设置。

## 第 6 页：消融

![消融](06-ablations.png)

**讲解**：左栏是 Table 5：去掉 NSP，QNLI 掉 3.5；再改成从左到右 LM（相当于 GPT 但用 BERT 的数据和微调方式），MRPC 掉 9.2、SQuAD 掉 10.7；给单向模型补一个 BiLSTM，SQuAD 回升到 84.9，但仍远不如双向，GLUE 反而更差。中栏是 Table 6：从 3 层到 24 层，MNLI、MRPC、SST-2 单调上升，连只有 3600 条训练样本的 MRPC 也是；MLM 困惑度从 5.84 降到 3.23。右栏是 Table 7：在 CoNLL-2003 NER 上冻结 BERT_BASE 抽特征，拼接最后四层得 96.1，只比整体微调的 96.4 低 0.3。底部是论文不采用 ELMo 式“两个单向拼接”的三条理由。

## 第 7 页：关键结果

![关键结果](07-key-results.png)

**讲解**：左图是 GLUE 测试集（Table 1），每行独立刻度：BERT_LARGE 在八个任务上全部第一，平均 82.1，比 GPT 高 7.0；训练数据越少差距越大，CoLA +15.1、RTE +8.4。官方榜（含 WNLI）上 LARGE 80.5，GPT 72.8。右侧三图：SQuAD v1.1 测试 F1 单模型 91.8、集成 93.2（均先在 TriviaQA 上微调，不用它只低 0.1–0.4），超过人类的 91.2；SQuAD v2.0 单模型 83.1，比此前最好高 5.1；SWAG 86.3，比 GPT 高 8.3、超过专家水平 85.0。

## 总结：3 个核心要点

1. **MLM 让深层双向成为可能**：把要预测的词先从输入里遮住，模型就可以在每一层同时看左右两边而不会“看见答案”；80/10/10 的替换缓解了预训练与微调的不一致。
2. **一个预训练模型，一个输出层，覆盖几乎所有理解任务**：句对、单句、抽取式问答、序列标注都用同一个接口，只新增极少参数并整体微调，取代了大量任务专用结构。
3. **收益主要来自双向，并随规模持续增长**：在相同数据和设置下，从左到右的版本在 MRPC、SQuAD 上大幅落后；模型越大越好，小数据任务也受益。与 GPT 的单向生成路线相比，BERT 走的是 Encoder-only 的理解路线。
