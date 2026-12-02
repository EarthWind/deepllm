# Deep contextualized word representations — 图解

## 论文信息

- 论文：[arXiv:1802.05365](https://arxiv.org/abs/1802.05365) · [ACL Anthology](https://aclanthology.org/N18-1202/) · 本地 PDF：[Deep_Contextualized_Word_Representations.pdf](../Deep_Contextualized_Word_Representations.pdf)
- 配套导读：[ELMo 原理导读](../32_ELMo_2018_原理.md) · 故事版：[ELMo_2018_storytelling.html](../ELMo_2018_storytelling.html)
- 风格：paper-figure（16:9，3200×1800），与 [Transformer 图解](../../00_Transformer_2017/illustrated/transformer-illustrated.md)、[ULMFiT 图解](../../31_ULMFiT_2018/illustrated/ulmfit-illustrated.md)一致
- 页数：7（封面 + 6 页）
- 颜色：蓝 = 预训练并冻结的 biLM 表示；橙 = 随下游任务训练的部分（层权重 s、缩放 γ、任务模型）；灰 = 静态词向量、基线与 CoVe。正向 / 反向 LSTM 用箭头方向和实线 / 虚线区分，不另用颜色
- 实验数值取自原文 Table 1–7 与正文；字符 CNN 的卷积核分布取自官方代码 [allenai/bilm-tf](https://github.com/allenai/bilm-tf) 的 `bin/train_elmo.py`；第 03 页 λ=0.001 的三根柱子是示意值，第 04 页 Figure 2 只按论文文字描述画趋势，不是精确数值
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：ELMo 先在 1B Word Benchmark 上预训练一个两层双向语言模型，冻结后为每个词算出 3 层随上下文变化的表示，每个任务只学几个标量把这 3 层混合起来，拼进原有模型。右侧用论文 Table 4 的两个例句对比：静态词向量对两个 play 查到同一行向量，ELMo 则因整句不同而给出两个不同的向量。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：四步从左到右。① 字符 CNN 把一个词的字符序列变成 512 维的上下文无关表示 $x_k$，任何词都能编码。② 两层 LSTM 语言模型分正向（看左文预测下一个词）和反向（看右文预测上一个词）两路，字符层和 Softmax 两个方向共享。③ 对每个位置导出全部内部层：原本 2L+1 = 5 个向量，每层正反向拼接后成为 3 个 1024 维的层。④ 任务学 $s$ 和 $\gamma$ 把三层加权求和，得到 $\text{ELMo}_k$，与原词向量拼成 $[x_k; \text{ELMo}_k]$ 送进原有任务模型。底部是三个时间尺度：大规模预训练只做一次；可选地在任务文本上再训 1 个 epoch 做领域适配；下游训练时 biLM 冻结。

## 第 2 页：biLM 预训练

![biLM 预训练](02-bilm-pretraining.png)

**讲解**：左栏是字符 CNN：每个字符 16 维，宽度 1 到 7 的卷积核共 2048 个，越宽的核越多（宽 7 的有 1024 个），之后 max-pool、两层 Highway、投影到 512 维。中栏是两层双向 LSTM：每层 4096 个单元、投影到 512 维，第二层输出加上第一层输出（残差）；训练目标是两个方向对数似然之和。右栏是训练情况：在约 3000 万句上训练 10 个 epoch，正反向平均困惑度 39.7（维度减半前的单向 CNN-BIG-LSTM 为 30.0）；附录 Table 7 显示在任务文本上微调 1 个 epoch 能大幅降低困惑度，如 SNLI 从 72.1 降到 16.8，但对下游的帮助因任务而异。底部列出与前作 TagLM 的三处不同。

## 第 3 页：Scalar Mix

![Scalar Mix](03-scalar-mix.png)

**讲解**：左栏是公式 (1) 的计算过程：三层表示各乘一个 softmax 归一化的权重 $s_j$，相加后再乘 $\gamma$。每处插入只学 4 个数，biLM 本身不动。中栏是两个旋钮：损失里的 $\lambda\lVert w\rVert^2$ 把权重往平均拉，$\lambda=1$ 时近似简单平均，$\lambda=0.001$ 时权重可以明显偏向某层；$\gamma$ 负责对齐数值尺度，附录 A.2 指出去掉它后只用顶层时 SNLI 远低于基线、SRL 训练完全失败。右栏是 Table 2：SQuAD 上从基线到只用顶层 +3.9，改为各层平均再 +0.3，学习权重再 +0.2。底部是附录里各任务的实际设置：数据小的 NER 用 $\lambda=0.1$ 几乎固定权重，其他任务多用 0 或 0.001。

## 第 4 页：接入任务模型

![接入任务模型](04-task-integration.png)

**讲解**：左栏是一个典型任务模型：冻结的 biLM 通过一组 $s,\gamma$ 产生输入端的 ELMo，与 GloVe 等原词向量拼接后进入任务 biRNN；可选地在 biRNN 输出处用另一组 $s',\gamma'$ 再拼一份。中栏是 Table 3：SQuAD 和 SNLI 在输入和输出都加最好，SRL 只在输入加最好，只在输出加时 SRL 跌到 80.9。论文的解释是前两者在 biRNN 之后有注意力层，能直接利用 biLM 表示；SRL 更依赖任务自己学到的上下文。右栏是 Figure 2 描述的趋势：输入端偏好 biLSTM 第一层，指代消解和 SQuAD 最明显；输出端三层较均衡。底部列出六个任务各自的基线结构和最佳插入位置。

## 第 5 页：各层学到了什么，少数据时更有用

![各层与样本效率](05-layers-and-efficiency.png)

**讲解**：左栏是 Table 4：GloVe 里 play 的近邻词性混杂、几乎都是体育义项；biLM 按整句找到的近邻句子则把“比赛中的表现”和“一出戏”分开了。中栏是单层探测（Table 5–6）：词义消歧用 1-近邻，biLM 第二层 69.0 好于第一层 67.4；词性标注只加线性分类器，第一层 97.3 好于第二层 96.8。CoVe 两项都落后，词义消歧甚至不如“总选 WordNet 第一义项”的 65.9。右栏是样本效率：SRL 基线要 486 个 epoch 才到最好成绩，加 ELMo 后第 10 个 epoch 就超过；ELMo 用 1% 训练数据约等于基线用 10%。

## 第 6 页：关键结果

![关键结果](06-key-results.png)

**讲解**：左图每行一个任务，空心圆是论文自己的基线，实心圆是加 ELMo 后的结果，虚线是此前最佳单模型：SQuAD 81.1→85.8，SNLI 88.0→88.7，SRL 81.4→84.6，Coref 67.2→70.4，NER 90.15→92.22，SST-5 51.4→54.7，全部超过此前最佳。右图是相对误差下降：SQuAD 24.9%、NER 21%、SRL 17.2% 最大，SNLI 只有 5.8%。底部提醒：六个基线结构完全不同，ELMo 都只是拼进去；SQuAD 上它带来 +4.7，同类模型加 CoVe 只有 +1.8。

## 总结：3 个核心要点

1. **词向量变成整句的函数**：ELMo 不再查表，而是用预训练双向语言模型对当前句子计算每个词的表示，同一个词在不同句子里有不同向量，输入只需字符，没有输入 OOV。
2. **不同层存不同信息，让任务自己选**：低层偏句法、高层偏词义；Scalar Mix 只用几个标量就让每个任务按需组合各层，比只用顶层稳定更好，$\gamma$ 对训练稳定至关重要。
3. **特征式迁移，即插即用**：biLM 冻结，ELMo 向量拼进已有模型即可，六个结构各异的任务全部刷新最好成绩，小数据时收益更大。与同期 ULMFiT、稍后 GPT 的整体微调路线不同，它迁移的是特征而不是整个网络。
