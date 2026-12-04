# RoBERTa: A Robustly Optimized BERT Pretraining Approach — 图解

## 论文信息

- 论文：[arXiv:1907.11692](https://arxiv.org/abs/1907.11692) · 本地 PDF（arXiv v1）：[RoBERTa_A_Robustly_Optimized_BERT_Pretraining_Approach.pdf](../RoBERTa_A_Robustly_Optimized_BERT_Pretraining_Approach.pdf) · [fairseq 官方实现](https://github.com/facebookresearch/fairseq/tree/main/examples/roberta)
- 配套导读：[RoBERTa 原理导读](../33_RoBERTa_2019_原理.md) · 故事版：[RoBERTa_2019_storytelling.html](../RoBERTa_2019_storytelling.html)
- 风格：paper-figure（16:9，3200×1800），与 [Transformer 图解](../../00_Transformer_2017/illustrated/transformer-illustrated.md)、[BERT 图解](../../01_BERT_2018/illustrated/bert-illustrated.md)一致
- 页数：8（封面 + 7 页）
- 颜色：蓝 = RoBERTa 从 BERT 原样保留的部分（Encoder 结构、MLM 目标）；橙 = RoBERTa 改动的预训练配方（动态掩码、去 NSP、大批量、字节级 BPE、更多数据、更长训练）；灰 = 原版 BERT、XLNet 与其他基线
- 数值取自原文 Table 1–10、正文与附录；第 02 页的 epoch 色条和三次读取例句、第 03 页的序列长度条是按论文文字画的示意图，不是实验数据
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：RoBERTa 是一篇 BERT 复现研究：结构和 MLM 目标都不换，逐项测量训练选择，结论是 BERT 明显训练不足。右侧把 BERT_LARGE 与 RoBERTa 的配方逐行对照：结构和主目标两行是蓝色（完全相同），其余七行是橙色（掩码时机、NSP、输入构造、批量与步数、词表、语料、Adam β₂）。参数量从约 3.4 亿到 3.55 亿，多出来的基本是更大词表的 embedding。底部四个数字：GLUE 官方榜平均 88.5（当时最高）、GLUE 开发集 9 项全部最好、SQuAD 2.0 开发 F1 89.4、RACE 测试 83.2。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：顶部是做复现的理由（摘要与引言）：训练贵、数据私有且大小不一、超参数影响大，导致 BERT 之后的新方法很难公平比较。下面是论文的三段式结构：§4 在 BERT_BASE、16GB 书 + 维基上一次只换一个选择（掩码时机、输入格式与 NSP、批量、文本编码）；§5 把四项改进合成 RoBERTa 配方，并补上两个此前被低估的因素——数据量和训练遍数；最后放大到 BERT_LARGE，按 16GB/100K → 160GB/100K → 300K → 500K 逐行累加（Table 4）。底部是公平性的做法：FAIRSEQ 重新实现、只用满长 512 的序列、开发集结果取 5 个种子中位数、每种设置单独调学习率与 warmup。

## 第 2 页：静态掩码 vs 动态掩码

![动态掩码](02-dynamic-masking.png)

**讲解**：原版 BERT 在预处理时生成掩码，为避免每个 epoch 都一样，把数据复制 10 份、每份一种掩码，40 个 epoch 下来每种掩码被同一序列看到 4 次（上方灰色色条）。RoBERTa 改为每次把序列送进模型时现场生成掩码（橙色色条，每个 epoch 都不同）。选位置和 80/10/10 的替换规则都不变，只改“何时决定”。右侧 Table 1：静态复现与原版 BERT 基本一致，说明复现可信；动态相比静态 SQuAD 2.0 +0.4、SST-2 +0.4、MNLI −0.3，持平或略好。收益不大，但不必复制数据，且训练越久越不会反复看到同一种遮法，因此后续实验全部用动态掩码。

## 第 3 页：输入格式与 NSP

![输入格式与 NSP](03-input-format-nsp.png)

**讲解**：左侧画出四种输入构造：SEGMENT-PAIR + NSP（BERT 原版，两段可含多句）、SENTENCE-PAIR + NSP（两段各一句，远短于 512，所以调大批量对齐 token 数）、FULL-SENTENCES（连续整句塞满 512，可跨文档，文档间插分隔符，无 NSP）、DOC-SENTENCES（不跨文档，结尾变短时动态调大批量，无 NSP）。右侧 Table 2：单句输入比段对低 0.8–2.5 分，作者认为学不到长距离依赖；去掉 NSP 之后持平或略好，与 BERT 原文结论相反，作者推测原文去 NSP 时仍保留了段对输入。DOC-SENTENCES 最好，但批量会变，为方便比较后续使用 FULL-SENTENCES。

## 第 4 页：大批量与 byte-level BPE

![大批量与 BPE](04-large-batch-bpe.png)

**讲解**：左侧三块矩形面积相同：256 × 1M、2K × 125K、8K × 31K 看过的序列数一样，计算量也一样，只是切法不同，每种都单独调学习率（1e-4、7e-4、1e-3）。Table 3：2K 批量把 MLM 困惑度从 3.99 降到 3.68、MNLI 从 84.7 升到 85.2；8K 的困惑度仍优于 256。大批量也更容易数据并行，单机可用梯度累积。右侧是文本编码：BERT 用 30K 的字符级 BPE，需先做启发式预分词；RoBERTa 沿用 GPT-2 的字节级 BPE，50K 词表，不需要任何预处理，任何文本都能编码而不出现 [UNK]。代价是 BASE 多约 1500 万、LARGE 多约 2000 万参数，早期实验中部分任务还略差，作者认为通用编码的好处更大。底部是配套的优化器调整：Adam β₂ 改为 0.98 以稳定大批量训练，并调 ε。

## 第 5 页：更多数据、训得更久

![数据与训练时长](05-data-and-steps.png)

**讲解**：左侧是五个英文语料：BookCorpus + 英文维基 16GB（BERT 原始语料），作者新收集的 CC-News 76GB，OpenWebText 38GB，Stories 31GB，合计约 161GB。右侧是 Table 4 的三个指标，四根柱子逐行累加：只用 16GB、100K 步时，SQuAD 2.0 已达 87.3，比 BERT_LARGE 的 81.8 高 5.5，说明同样的数据换配方就够了；加到 160GB 后三项全涨；再训到 300K、500K 步继续涨，并在多数任务上超过用 126GB 数据的 XLNet_LARGE。论文注明：数据量和多样性的影响在这里混在一起，没有拆开；最长训练的模型也看不出过拟合。100K 步约等于 1024 张 V100 训练一天。

## 第 6 页：最终配方与微调

![配方与微调](06-recipe-and-finetuning.png)

**讲解**：左侧是附录 Table 9 的预训练超参数：LARGE 为 24 层、1024 维、16 头，BASE 为 12 层、768 维、12 头；两者都用 8K 批量、500K 步、Adam β₂ = 0.98、ε = 1e-6，峰值学习率分别是 4e-4 和 6e-4，warmup 3 万和 2.4 万步。橙色标出与 BERT 原配方不同的项。中间是 Table 10 的微调超参数和 GLUE 的做法：单任务微调、小网格搜索、10 轮按开发集早停；RTE、STS、MRPC 从 MNLI 微调后的模型起步；测试集每任务集成 5–7 个模型。右侧是各基准的专门处理：QNLI 测试提交改成成对排序；WNLI 用 SuperGLUE 格式和 margin ranking 损失；SQuAD 2.0 加一个“能否回答”二分类头联合训练；RACE 把每个选项和问题、文章拼成一条序列，用 [CLS] 打分。

## 第 7 页：关键结果

![关键结果](07-key-results.png)

**讲解**：左上是 GLUE 开发集（Table 5）：RoBERTa 在 8 项上都高于 BERT_LARGE 和 XLNet_LARGE，另报 WNLI 91.3，共 9 项最好；差距最大的是小数据任务 RTE（+2.8）和 CoLA（+4.4）。左下是官方榜测试集：平均 88.5，略高于 XLNet 的 88.4，在 MNLI、QNLI、RTE、STS 4 项上第一，而且只用单任务微调。右侧 Table 6–7：SQuAD 2.0 开发 F1 89.4，比 XLNet 高 0.6；测试 F1 89.8，在不用外部数据的提交中第一；SQuAD 1.1 开发 F1 94.6，与 XLNet 持平；RACE 测试 83.2，初中 86.5、高中 81.3，两档都是当时最好。

## 总结：3 个核心要点

1. **先把基线训足，再谈新方法**：同一个 BERT 结构和 MLM 目标，只改训练配方，就能追平或超过 XLNet 等后续方法。这让人怀疑，此前的一部分“新方法收益”其实来自更多的数据和更久的训练。
2. **有效改动都在训练流程里**：动态掩码、去掉 NSP 并用连续整句填满 512、在同等算力下用更大的批量、字节级 BPE，再加上 10 倍数据和更长训练。每一项都在 §4 中单独测过。
3. **数据量与训练时长需要单独报告**：只改数据或步数，分数就会明显变化，所以比较不同方法时必须控制住它们；论文为此专门收集了与私有语料规模相当的 CC-News。
