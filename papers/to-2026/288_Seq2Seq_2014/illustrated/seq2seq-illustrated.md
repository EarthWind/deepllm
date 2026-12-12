# Seq2Seq：Sequence to Sequence Learning with Neural Networks — 图解

## 论文信息

- 论文：[arXiv:1409.3215v3](https://arxiv.org/abs/1409.3215v3)（Ilya Sutskever、Oriol Vinyals、Quoc V. Le，Google，NIPS 2014；首次公开 2014-09-10，本图解依据 2014-12-14 的 v3）· 本地 PDF：[Sequence_to_Sequence_Learning_with_Neural_Networks_arXiv_v3.pdf](../Sequence_to_Sequence_Learning_with_Neural_Networks_arXiv_v3.pdf)
- 配套导读：[Seq2Seq 原理导读](../288_Seq2Seq_2014_原理.md) · 故事版：[Seq2Seq_2014_storytelling.html](../Seq2Seq_2014_storytelling.html)
- 风格：paper-figure（白底，16:9，约 1672×941）
- 页数：8（封面 + 7 页）
- 出图方式：由生图模型生成（Codex CLI 内置 imagegen），不是代码绘制。每页的提示词在 `prompts/`，原理导读与故事版用到的 6 张深色配图（`../../images/seq2seq-*.png`）的提示词在 `prompts/doc-figures/`。所有文字和数字都在提示词里逐字给定，生成后逐页人工核对过拼写和数值；条形图的长度也核对过与数值成比例（同一面板内线性）。要修改某一页，改对应提示词后重新生成即可
- 颜色：
  - 蓝：编码器侧，包括源词、编码器 LSTM 和单个倒序 LSTM 的结果。
  - 橙：本文的关键部件，包括句向量 v、源句倒序和最好的结果。
  - 紫：解码器侧，包括目标词和解码器 LSTM。
  - 灰：基线与其他系统，包括短语 SMT、普通 RNN、WMT ’14 最好结果。
- 数值口径：数字都取自 arXiv:1409.3215v3（§3.1 数据、§3.3 倒序、§3.4 训练细节、§3.5 并行、表 1、表 2）。另有三类标注：
  - **示意**：为讲清机制画的内容，包括各页的 “ABC → WXYZ” 流程（照论文图 1）、第 2 页的英法对齐连线、第 3 页的 LSTM 门结构、第 4 页 T = 5 的弧线、第 5 页的 beam search 树，以及第 6 页的两幅图（只表达论文图 2、图 3 的结论，点位和曲线形状不是原图数据）。
  - **自己算**：按论文数据推出来的，不是论文原文结论，包括 384M = 160M + 80M + 80M + 64M 的拆分、8000 = 4 层 × (h, c) × 1000（第 3 页），以及时间距离：原顺序最短 = 平均 = 6，倒序最短 2、平均 6（第 4 页，T = 5）。
  - 其余数字是论文原文给出的。

## 封面

![封面](00-cover.png)

**一句话**：普通 DNN 只能处理定长的输入和输出，翻译却是变长序列到变长序列。本文用一个 4 层 LSTM 把源句读成一个 8000 个数的向量 v，再用另一个 4 层 LSTM 以 v 为条件逐词生成译文，生成 <EOS> 就停。右侧按论文图 1 示意：源句 “A B C” 倒序读成 C、B、A、<EOS>，最终状态 v（橙）交给解码器（紫），依次写出 W、X、Y、Z、<EOS>。

底部四个数字：

- **34.81 vs 33.30**：5 个倒序 LSTM 集成直接翻译，对比短语 SMT 基线（表 1）；
- **36.5**：给 SMT 的 1000-best 重排序（表 2），WMT ’14 最好成绩是 37.0；
- **25.9 → 30.6**：单个 LSTM 倒序前后的 BLEU（§3.3）；
- **384M**：模型参数量（§3.4）。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：编码器和解码器都画成 4 行 × 若干时间步的网格，对应“4 层深 LSTM”：每一层把自己的输出交给上一层，同一层沿时间向右传。

- 左框是编码器（蓝），底部读入倒序后的 C、B、A、<EOS>；框底的小条示意 A B C 被翻成 C B A。
- 中间橙色的 v 是编码器读完后各层的最终状态。
- 右框是解码器（紫），从 v 出发，顶部依次输出 W、X、Y、Z、<EOS>。

底部三张卡是论文 §2 说的实际模型与“一个 RNN 读写”的三处不同：两个不同的 LSTM、4 层深、源句倒序（目标句不倒）。最下面是式 (1)：p(y₁…y_T′ | x₁…x_T) = ∏ₜ p(yₜ | v, y₁…yₜ₋₁)。输出长度 T′ 可以和 T 不同，每句以 <EOS> 结尾，所以模型给所有长度的输出定义了一个分布。

## 第 2 页：为什么序列难

![为什么序列难](02-why-sequences-are-hard.png)

**讲解**：三栏是论文 §1–§2 的推理链。

① **定长输入 → 定长输出**：DNN 很强，但输入和输出必须是定长向量。原文：“DNNs can only be applied to problems whose inputs and targets can be sensibly encoded with vectors of fixed dimensionality.”

② **长度不同，顺序也会变**：英文 5 个词可能对应法文 7 个词，对应关系还会交叉（连线为示意）。

③ **普通 RNN 与 Seq2Seq**：普通 RNN 每读一个输入就吐一个输出，要求输入输出一一对齐。Seq2Seq 先把整句读完（蓝），压成 v（橙），再生成（紫），输入输出的长度和顺序都可以不同。难点在训练：输入开头的词要隔很久才影响输出，形成长程依赖，所以论文选了擅长长时滞问题的 LSTM。

## 第 3 页：LSTM 与深度

![LSTM 与深度](03-lstm-and-depth.png)

**讲解**：

- **左：LSTM 单元**（示意）。橙线是记忆单元 c，遗忘门、输入门决定保留多少旧记忆、写入多少新内容，输出门决定对外暴露多少。c 的更新是加法，梯度不容易消失。论文只说用的是 Graves（2013）的 LSTM 形式。
- **中：4 层堆叠**。每层读完整句后都留下一对 (h, c)，全部交给解码器：v = 4 层 × (h, c) × 1000 = 8000（自己算的拆分；论文原文是 “8000 real numbers to represent a sentence”）。§3.4：每加一层，困惑度降近 10%。
- **右：384M 参数的构成**（自己算的拆分）。源、目标词向量 160M + 80M，softmax 80M，两个 LSTM 合计 64M（论文原文：“64M are pure recurrent connections (32M for the encoder LSTM and 32M for the decoder LSTM)”）。参数的大头在词表上。

## 第 4 页：源句倒序

![源句倒序](04-source-reversal.png)

**讲解**：把源句、<EOS>、目标句排成一条序列（论文图 1 的视角），弧线连接互为译文的 aᵢ 和 αᵢ（T = 5，假设单调对齐，示意）。

- **原顺序**：每对词都隔 6 步，最短 = 平均 = 6（一般是 T+1）。
- **倒序（目标句不倒）**：a1 紧挨 α1，距离依次是 2、4、6、8、10；最短 2，平均仍是 6。

论文的说法：“the average distance between corresponding words … is unchanged”，但 “the problem's minimal time lag is greatly reduced”，反向传播更容易在源句和目标句之间“建立联系”。效果（§3.3）：单个 LSTM 的测试困惑度 5.8 → 4.7，BLEU 25.9 → 30.6。作者也承认 “we do not have a complete explanation”。

## 第 5 页：解码与重排序

![解码与重排序](05-decoding-and-rescoring.png)

**讲解**：

- **beam search**（§3.2，示意）：从左到右，每步把每条部分假设用所有词扩展，只留概率最高的 B 条（紫色），其余丢弃（灰色）。某条假设一接上 <EOS> 就移出 beam，放进完成集合。
- **beam 大小**（表 1，5 个倒序 LSTM 集成）：B = 1 是 33.00，B = 2 是 34.50，B = 12 是 34.81。论文原文：“a beam of size 2 provides most of the benefits of beam search”。
- **重排序**（§3.2、表 2）：对基线 SMT 的 1000 个候选，用 LSTM 算对数概率，与 SMT 分数取平均，挑分最高的。5 个倒序 LSTM 集成重排序得到 36.5。

## 第 6 页：句向量与长句

![句向量与长句](06-representations-and-long-sentences.png)

**讲解**：左右两幅都是示意，只表达论文图 2、图 3 的结论，点位和曲线形状不是原图数据。

- **左（论文图 2）**：把编码器读完短语后的状态做 PCA 投影。“John admires Mary” 与 “Mary admires John” 落在不同位置，说明句向量对词序敏感；主动句 “I gave her a card in the garden” 与被动句 “She was given a card by me in the garden” 落在一起，说明它对主动 / 被动语态不敏感。
- **右（论文图 3 左）**：按句长排序的 BLEU。论文原文：“There is no degradation on sentences with less than 35 words, there is only a minor degradation on the longest sentences.” 全程高于基线 33.3。

## 第 7 页：结果与训练

![结果与训练](07-results-and-training.png)

**讲解**：

- **表 1 直接翻译**：单个正序 LSTM 26.17，单个倒序 LSTM 30.59，5 个倒序 LSTM 集成 34.81，超过 SMT 基线 33.30（虚线）。论文称这是纯神经翻译第一次在大规模任务上以明显差距超过短语系统基线；单模型还没超过。
- **表 2 与 SMT 结合**：单个倒序 LSTM 重排序 35.85，5 个集成重排序 36.5，WMT ’14 最好结果 37.0。
- 两幅条形图的纵轴都从 0 以上截断，只用于比较同一面板内的高低。
- **训练配方**（§3.1、§3.4、§3.5）：12M 句对；无 momentum 的 SGD，学习率 0.7（5 个 epoch 后每半个 epoch 减半，共 7.5 个 epoch）；梯度范数超过 5 时缩放；8 块 GPU 训练约 10 天。
