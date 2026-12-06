# BART: Denoising Sequence-to-Sequence Pre-training — 图解

## 论文信息

- 论文：[arXiv:1910.13461](https://arxiv.org/abs/1910.13461) · 本地 PDF（arXiv v1）：[BART_Denoising_Sequence-to-Sequence_Pre-training.pdf](../BART_Denoising_Sequence-to-Sequence_Pre-training.pdf) · [ACL 2020 版](https://aclanthology.org/2020.acl-main.703/) · [fairseq 官方实现](https://github.com/facebookresearch/fairseq/tree/main/examples/bart)
- 配套导读：[BART 原理导读](../34_BART_2019_原理.md) · 故事版：[BART_2019_storytelling.html](../BART_2019_storytelling.html)
- 风格：paper-figure（16:9，3200×1800），与 [Transformer 图解](../../00_Transformer_2017/illustrated/transformer-illustrated.md)、[RoBERTa 图解](../../33_RoBERTa_2019/illustrated/roberta-illustrated.md)一致
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 双向 Encoder 一侧（读取损坏或完整输入）；橙 = BART 新增的部分（噪声函数、从左到右重建原文的自回归 Decoder）；灰 = BERT、GPT、RoBERTa 与其他基线
- 数值取自原文 Table 1–7 与正文；A B C . D E . 的 token 示例沿用论文 Figure 1–3 的写法，第 03 页的训练样本是按论文文字构造的示意，不是实验数据
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：BART 用任意噪声破坏文档，让双向 Encoder 读损坏版本、自回归 Decoder 逐词写回原文。右侧是一条完整的数据流：原文两句 A B C . D E . 先打乱句子、再把 span 压成一个 [M]，得到长度和顺序都变了的 C(x)；Encoder 读 C(x)，Decoder 以“原文右移一位”为输入、以原文为标签，损失是原文每个位置的负对数似然。底部四个数字：XSum ROUGE-1 比此前最好高 6.3、CNN/DM ROUGE-1 44.16、SQuAD 1.1 F1 94.6（与 RoBERTa 持平）、WMT16 Ro→En 比回译基线高 1.16 BLEU（论文写作 1.1）。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：上排按论文 Figure 1 对照三种结构。BERT 只有双向 Encoder，被遮的词彼此独立预测，不便生成；GPT 只有自回归 Decoder，能生成，但每个词只看左边；BART 把两者接成 seq2seq，损坏输入和原文的位置不必一一对应，所以噪声可以改变长度。左下是预训练目标：C(x) 只进 Encoder，Decoder 喂的是干净原文的前缀，原文每个位置都算 loss；如果噪声抹掉全部信息，BART 就退化成语言模型。右下是 §2.1 的架构要点：base 6+6 层 768 维，large 12+12 层 1024 维；GeLU、N(0, 0.02) 初始化；比 BERT 多了 cross-attention、少了词预测前的 FFN，总参数多约 10%。

## 第 2 页：五种噪声函数

![五种噪声](02-noising-functions.png)

**讲解**：同一篇 A B C . D E . 用五种方式弄坏（示例沿用 Figure 2）。Token Masking 留下占位符，模型只需猜缺了什么；Token Deletion 不留占位符，还要判断哪里缺词；Text Infilling 把 B C 压成一个 [M]，并在 D、E 之间插入一个长度为 0 的 [M]，模型要猜缺了几个词；Sentence Permutation 只打乱句子；Document Rotation 只换开头。右侧数字是 base 模型单独用这种噪声时的 SQuAD F1 和 XSum 困惑度（Table 1）：后两种单独使用明显落后，Infilling 两项都是五种里最好。BART-large 最终只用 Text Infilling（遮 30%）+ 打乱全部句子。

## 第 3 页：Text Infilling 与训练张量

![Text Infilling](03-text-infilling.png)

**讲解**：左上是 span 长度分布 Poisson(λ=3)：均值 3，k = 0 约占 5%，对应“插入一个 [M]、其实什么都不缺”。左下把 BART 和相近的“遮 span”目标对比：BERT 一词一个 [MASK]、SpanBERT 几个词就几个 [MASK]（论文 §2.2 原话）、MASS 只生成被遮的 span、同月发表的 T5 用不同 sentinel 且只输出被遮片段；BART 每段只留一个 [M]，Decoder 重建整篇原文。右侧是一条训练样本的三条序列：先打乱句子、再 infilling 得到 Encoder 输入；Decoder 输入是干净原文右移一位；Labels 是干净原文。底部列出三处常见实现错误。

## 第 4 页：受控对比

![目标比较](04-objective-comparison.png)

**讲解**：Table 1 全部用 base 规模、书 + 维基数据、1M 步，同代码同微调流程。上半是作者在 BART 框架里复现的已有目标（GPT 式语言模型、XLNet 式 Permuted LM、BERT 式 MLM、UniLM 式 Multitask MLM、MASS 式 Masked Seq2seq），下半是 BART 的五种噪声和组合。格子颜色按列内排名，橙框是该列最好。右侧是 §4.3 归纳的六条趋势：目标好坏因任务而异；遮词、删词是关键；从左到右预训练帮助生成；双向 Encoder 对 SQuAD 关键；目标之外的结构细节也重要；ELI5 是例外，纯语言模型最好。

## 第 5 页：微调

![微调](05-fine-tuning.png)

**讲解**：上排三种接法：序列分类把同一份完整输入同时喂给 Encoder 和 Decoder，用 Decoder 末尾词的隐状态分类（Figure 3a）；SQuAD 用 Decoder 顶层每个词的表示判断答案起止；生成任务直接当 seq2seq，和预训练接口一致。左下是翻译（Figure 3b、§5.4）：在 BART 前面加一个随机初始化的 6 层新 Encoder，替换 BART 的词嵌入，可以用独立词表；第一步只训新 Encoder、位置编码和 BART Encoder 第一层自注意力的输入投影，第二步全部参数训少量迭代。Table 6：只做第一步 36.29 BLEU，反而低于 36.80 基线；两步都做 37.96。右下是生成任务的微调和解码设置。

## 第 6 页：Large 配方与理解任务

![Large 配方](06-large-recipe-understanding.png)

**讲解**：左侧是 §5.1 的 large 配方，批量、步数、数据都与 RoBERTa 一致，噪声用 30% Text Infilling + 打乱全部句子，最后 10% 步关闭 dropout。右侧是 Table 2 中 BART 减 RoBERTa 的差值：10 项里 BART 高 4 项、RoBERTa 高 5 项、1 项持平，多数差距在 0.5 分以内，但 CoLA 低 5.2、STS-B 低 1.2。结论是加了自回归 Decoder 之后，理解任务大体与 RoBERTa 相当。

## 第 7 页：关键结果

![关键结果](07-key-results.png)

**讲解**：左侧是 Table 3 摘要结果。CNN/DM 摘要和原句很像，Lead-3 就有 40.42；BART 44.16 / 21.28 / 40.90，比此前最好高 1–2 分。XSum 高度抽象，Lead-3 只有 16.30；BART 45.14 / 22.27 / 37.25，比 BERTSUMEXTABS 三项都高约 6 分。右侧：ConvAI2 F1 20.72、困惑度从 17.51 降到 11.85（Table 4）；ELI5 R-L 24.3，比此前最好高 1.2（Table 5）。左下是 §6 的定性分析：输出流畅、抽象，但有一例写出原文不支持的“发表在 Science 上”。

## 总结：3 个核心要点

1. **结构简单，关键在目标的定义**：标准 Transformer seq2seq，加一个“损坏文档 → 完整原文”的去噪目标。输入和输出不必对齐，噪声可以删词、压缩 span、打乱句子，也就把 BERT 的 MLM 和 GPT 的语言模型都包含在内。
2. **局部缺失是主信号，Text Infilling 最稳**：受控实验里，只打乱句子或旋转文档单独都很差；Text Infilling 在理解和生成任务上都稳定靠前，再加句子打乱在 CNN/DM 上还有提升。
3. **生成任务受益最大，理解任务基本不亏**：预训练和摘要、对话共用“依据输入从左到右生成”的接口，XSum 提升约 6 ROUGE；GLUE 和 SQuAD 上与同等资源的 RoBERTa 大体相当。
