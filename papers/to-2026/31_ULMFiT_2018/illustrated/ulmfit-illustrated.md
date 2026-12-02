# Universal Language Model Fine-tuning for Text Classification — 图解

## 论文信息

- 论文：[arXiv:1801.06146](https://arxiv.org/abs/1801.06146) · [ACL Anthology](https://aclanthology.org/P18-1031/) · 本地 PDF：[Universal_Language_Model_Fine-tuning_for_Text_Classification.pdf](../Universal_Language_Model_Fine-tuning_for_Text_Classification.pdf)
- 配套导读：[ULMFiT 原理导读](../31_ULMFiT_2018_原理.md) · 故事版：[ULMFiT_2018_storytelling.html](../ULMFiT_2018_storytelling.html)
- 风格：paper-figure（16:9，3200×1800），与 [Transformer 图解](../../00_Transformer_2017/illustrated/transformer-illustrated.md)、[GPT-1 图解](../../02_GPT_2018/illustrated/gpt1-illustrated.md)一致
- 页数：7（封面 + 6 页）
- 实验数值取自原文 Table 1–7 与正文；第 03 页 STLR 曲线按 Eq. 3 精确计算（T=1000）；第 05 页中栏曲线是按 Figure 4 趋势重绘的示意，不是精确数值
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：ULMFiT 先在 WikiText-103 上训练一个 3 层 AWD-LSTM 语言模型，再在目标任务文本上继续训练这个语言模型，最后换上分类头微调。三种微调技巧（判别式学习率、STLR、渐进解冻）让整个过程不发生灾难性遗忘。同一套结构和超参在 6 个文本分类数据集上都低于此前最佳。右侧按论文 Figure 1 画出三个阶段：(a)(b) 两个阶段接词表 softmax，(c) 换成分类头；(c) 中的数字是解冻顺序：先训练新分类头，之后每个 epoch 多解冻一层。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：三个阶段分别应对三种分布变化。① 通用 LM 预训练学 $p_{wiki}(x)$，在 28,595 篇 Wikipedia 文章、约 1.03 亿词上进行，最贵，但只做一次。② 目标任务 LM 微调学 $p_{target}(x)$，用目标任务的文本（不需要标签）继续预测下一个词，适应领域用词和文体。③ 分类器微调学 $p_{target}(y\mid x)$，此时才用上标签。三个阶段的主干始终是同一个 AWD-LSTM，只有分类头是新参数。底部是论文对“Universal”的 4 条定义：跨任务通用、一套结构和流程、无需特征工程、无需额外领域数据或标签。

## 第 2 页：通用预训练与 AWD-LSTM

![通用预训练](02-awd-lstm-pretraining.png)

**讲解**：左栏是论文选语言建模当源任务的理由：它能学到长程依赖、层级结构和情感；数据在多数领域和语言里几乎无限；而且容易适配目标数据。中栏是 AWD-LSTM 的配置：嵌入 400 维，3 层，每层 1150 个隐藏单元，没有注意力和残差，靠多处 dropout 正则化（输出 0.4、层间 0.3、输入 0.4、嵌入 0.05、隐→隐权重 DropConnect 0.5）。训练用 BPTT 长度 70、Adam(β₁=0.7, β₂=0.99)、batch 64。右栏是两组消融：去掉预训练后 TREC-6 误差从 5.69 升到 10.67（Table 4）；换成无 dropout 的普通 LM，三个数据集都变差（Table 5）。底部三张卡片：预处理时为大写、字符拉长和重复加特殊 token；前向、反向两个 LM 各走一遍流程后取平均；预训练只需做一次。

## 第 3 页：LM 微调——判别式学习率与 STLR

![判别式微调与 STLR](03-discr-and-stlr.png)

**讲解**：左栏是判别式微调（Eq. 2）：把参数按层分组，每组一个学习率 $\eta^l$。经验做法是先只微调最后一层，选出 $\eta^L$，再逐层除以 2.6。直觉是底层更通用，应该少改；顶层更专用，可以多改。中栏是 STLR（Eq. 3）：前 10% 的迭代把学习率从 $\eta_{max}/32$ 线性升到 $\eta_{max}$，剩下 90% 再线性降回去。默认 cut_frac=0.1、ratio=32、$\eta_{max}=0.01$。短而陡的上升让模型快速进入适合任务的参数区域，长而缓的下降负责精修。右栏是 Table 6：在 TREC-6 上，普通 Full 微调反而比不微调 LM 更差（6.54 对 6.38），加上 discr 和 stlr 之后三个数据集都最好。

## 第 4 页：分类器微调——Concat Pooling、渐进解冻、BPT3C

![分类器微调](04-classifier-finetuning.png)

**讲解**：左栏是分类头：文档的关键信号可能出现在任何位置，所以把最后时刻的隐藏状态 $h_T$、所有时刻的 max-pool 和 mean-pool 拼起来（Eq. 4），送进两个“BN → Dropout → Linear”块，中间层 50 维、ReLU，输出层 softmax。这两个块是整个模型里唯一从零学的参数。中栏是渐进解冻：第 1 个 epoch 只训练最后一层（新的分类头），之后每个 epoch 多解冻一层，已解冻的层继续参与训练，全部解冻后训练到收敛。与 chain-thaw 不同，它不是每次只训一层。右栏是 BPT3C：把长文档切成长度 b 的批，每批用上一批的最终隐藏状态初始化，同时记录隐藏状态供池化，梯度只回传到对预测有贡献的批。底部是 Table 7：CV 里常用的只调最后一层（Last）在 TREC-6 上误差达 16.09，严重欠拟合；只有完整的 ULMFiT 在三个数据集上都表现好。

## 第 5 页：样本效率与稳定性

![样本效率与稳定性](05-sample-efficiency.png)

**讲解**：左栏对应 Figure 3：只用 100 条标注样本时，IMDb 上 ULMFiT 的效果相当于从零训练用 10 倍数据，AG 上相当于 20 倍；如果再允许用任务的无标注文本做 LM 微调（IMDb 50k 条、AG 100k 条），则分别相当于 100 倍和 50 倍。中栏按 Figure 4 的趋势画出分类器微调时的验证误差：Full 在 IMDb 上第 1 个 epoch 后就到最低点，之后因过拟合和遗忘而上升；ULMFiT 到很晚的 epoch 仍持平或继续下降。右栏是双向集成：前向、反向两个分类器取平均，IMDb 测试误差从 5.30 降到 4.58，各数据集普遍提升约 0.5–0.7。底部是论文 Section 6 的讨论：最受益的场景是非英语语言、尚无成熟架构的新任务，以及标注少但有无标注文本的任务。

## 第 6 页：关键结果

![关键结果](06-key-results.png)

**讲解**：左图把每个数据集的“此前最佳”（空心圆）和 ULMFiT（实心圆）放在同一行，各行独立刻度。IMDb 5.9→4.6，TREC-6 3.9→3.6，AG 6.57→5.01，DBpedia 0.84→0.80，Yelp-bi 2.64→2.16，Yelp-full 30.58→29.98。右图是相对误差下降：AG 23.7%、IMDb 22.0%、Yelp-bi 18.2%，也就是摘要里说的“多数数据集误差下降 18–24%”；TREC-6 测试集只有 500 条，论文明确说这里的提升不显著。IMDb 上对比 CoVe（8.2），误差下降 43.9%；对比同样做 LM 微调的 Dai & Le（7.64），差距来自通用语料预训练和新的微调技巧。

## 总结：3 个核心要点

1. **语言模型是 NLP 的 ImageNet**：在通用语料上训练语言模型，再在目标文本上继续训练，就能得到可迁移的表示。去掉预训练后，小数据集 TREC-6 的误差几乎翻倍。
2. **怎么微调和预训练同样重要**：判别式学习率、STLR 和渐进解冻分别从“各层改多少”“什么时候改多快”“先改哪层”三个角度控制更新，单独使用都有帮助，组合起来才在所有数据集上都稳定。
3. **迁移整个模型，不只迁移特征**：与 CoVe、ELMo 这类把预训练表示当特征的做法不同，ULMFiT 微调整个网络，只新增一个小分类头。几个月后，GPT-1 和 BERT 把这套“预训练 LM + 整体微调”的范式换到了 Transformer 上。
