# Neural Machine Translation by Jointly Learning to Align and Translate — 图解

## 论文信息

- 论文：[arXiv:1409.0473v7](https://arxiv.org/abs/1409.0473v7)（Dzmitry Bahdanau、KyungHyun Cho、Yoshua Bengio，ICLR 2015；首次公开 2014-09-01，本图解依据 2016-05-19 的 v7）· 本地 PDF：[Neural_Machine_Translation_by_Jointly_Learning_to_Align_and_Translate_arXiv_v7.pdf](../Neural_Machine_Translation_by_Jointly_Learning_to_Align_and_Translate_arXiv_v7.pdf)
- 配套导读：[Bahdanau Attention 原理导读](../287_Bahdanau_Attention_2014_原理.md) · 故事版：[Bahdanau_Attention_2014_storytelling.html](../Bahdanau_Attention_2014_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 编码器侧（双向 RNN、annotation h_j），橙 = 注意力 / 对齐（e_ij、α_ij、c_i，以及 RNNsearch 的结果），灰 = 基线（RNN Encoder–Decoder 即 RNNencdec、Moses），黑 = 解码器状态与输出层
- 数值口径：数字都取自 arXiv:1409.0473v7（表 1 BLEU、表 2 训练统计、§4 数据与设置、附录 A 模型尺寸、附录 B 初始化与训练）。另有三类标注：
  - “图中读数”：第 2 页的四条曲线，是从论文图 2 目测的近似值，约每 5 个词取一点，不是论文给出的数据
  - “示意”：为讲清机制自己造的数值，包括封面的 α 权重、第 3 页的“关注重心”色条、第 4 页的 e_ij、第 6 页的两张热图和 Graves 对比草图
  - “自己算”：按论文数据或公式推出来的，不是论文原文结论，包括 annotation 2n = 2000 维（第 3 页），第 4 页的 α（对示意分数做 softmax）、对齐模型参数量约 300 万、U_a h_j 预计算后只需 T_x 次、句长 40 时 1600 次打分、v_a 全零导致初始 α 均匀，第 7 页的 252 小时约 10.5 天
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：之前的神经机器翻译模型把整句源语言压成一个定长向量 c，再从 c 解码出译文；句子一长，这个向量装不下。本文让编码器给每个源词留一个 annotation h_j，解码器每生成一个目标词，都先给所有 h_j 打分、做 softmax 得到权重 α_ij，再加权求和出这一步专用的上下文向量 c_i。右侧用论文图 3(a) 的句子示意生成 “zone” 这一步：连线越粗，权重越大（权重是示意值）。底部四个数字：全部测试句上 RNNsearch-50 对 RNNencdec-50 是 26.75 对 17.82 BLEU；只看不含未知词的句子，训练更久的 RNNsearch-50* 是 36.15，略高于 Moses 的 35.63；两种语言的词表各 30,000 词；论文发表在 ICLR 2015。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：左边是基线 RNN Encoder–Decoder（Cho 等 2014a、Sutskever 等 2014）：编码器按式 1 逐词更新 h_t，读完整句后把最后的状态当作 c，解码器每一步都用这同一个 c（式 2–3）。右边按论文图 1 重画 RNNsearch：编码器换成双向 RNN，每个位置的前向、后向状态拼成 annotation h_j；解码第 i 个词时，用上一步的解码器状态 s_{i−1} 给每个 h_j 打分，权重 α_{i,j} 汇到 ⊕ 得到 c_i，再和 s_{i−1}、y_{i−1} 一起算出 s_i 和 y_i（式 4）。底部列出三处改动：上下文从“整句一个”变成“每个目标词一个”；编码器保留整排 annotation，而不是只交出最后一个状态；对齐由一个前馈网络算出，和翻译一起训练，梯度可以直接传回对齐模型。§4 说明两种模型用同样的数据和训练流程，附录 A.2.2 也指出，把 c_i 固定为 →h_{T_x} 就退化回 RNN Encoder–Decoder。

## 第 2 页：定长向量瓶颈

![定长向量瓶颈](02-fixed-vector-bottleneck.png)

**讲解**：左边是问题。RNNencdec 的编码器和解码器各有 1000 个隐藏单元，不论源句是 10 个词还是 50 个词，都要压进同样大的 c。Cho 等（2014b）已经观察到基本编码器–解码器的性能随句长增加而迅速下降，本文据此猜想定长向量就是瓶颈。右边重画论文图 2，四条曲线是从原图目测的读数：短句（10 词以内）四个模型差别不大；20 词以后两条 RNNencdec 曲线一路下滑，到 60 词附近 RNNencdec-30 只剩 2 左右；RNNsearch-30 在超过训练句长上限（30）后也明显下降，但从图上看始终高于 RNNencdec-50；RNNsearch-50 在 50 词以上仍保持在 26–27.5 左右，论文原话是“即使句长 50 或更长，性能也没有下降”（§5.1）。图 2 用的是全测试集，包括含未知词的句子。表 1 也印证这一点：RNNsearch-30 的 21.50 已高于 RNNencdec-50 的 17.82。§5.2.2 举了测试集里的 Disney 长句：RNNencdec-50 生成约 30 个词后开始偏离原意，还漏了右引号；RNNsearch-50 整句译对。

## 第 3 页：编码器——双向 RNN 与 annotation

![双向 RNN 与 annotation](03-birnn-annotations.png)

**讲解**：以第 3 个词为例。前向 RNN 从 x_1 读到 x_{T_x}，→h_3 读过 x_1…x_3；后向 RNN 从右往左读，←h_3 读过 x_3…x_5。把两者拼起来，h_3 = [→h_3; ←h_3] 就同时包含前后文。论文给出的理由有两条（§3.2）：希望每个词的 annotation 既总结前面的词，也总结后面的词；而 RNN 倾向于更好地表示最近的输入，所以 h_j 会聚焦在 x_j 附近，这正是对齐需要的“位置感”（图上方的色条是示意）。右上是附录 A.2.1 的门控隐藏单元：更新门 z、重置门 r、候选状态 h̃，后向 RNN 同样计算。维度上，词嵌入 m = 620，每个方向 n = 1000 个隐藏单元，所以 annotation 是 2n = 2000 维（自己算）；前后向共用词嵌入矩阵 E，但权重矩阵各一套；循环权重 U 初始化为随机正交矩阵（附录 B.1）。解码器的初始状态 s_0 = tanh(W_s ←h_1) 用的是后向 RNN 读完整句后的状态（附录 A.2.2）。

## 第 4 页：对齐模型

![对齐模型](04-alignment-model.png)

**讲解**：第 ① 步对每个源位置 j 算一个标量：e_ij = v_a^T tanh(W_a s_{i−1} + U_a h_j)，这是一个单隐藏层的前馈网络（附录 A.1.2）。注意用的是 s_{i−1}，也就是生成 y_i 之前的状态；s_i 本身要用 c_i 来算，所以这里还拿不到。第 ② 步对 j = 1…T_x 做 softmax 得到 α_ij（式 6），图中的 e_ij 是示意值，α 是对它们做 softmax 算出来的。第 ③ 步 c_i = Σ_j α_ij h_j（式 5），论文把它解释为对齐分布下 annotation 的期望；整个过程可微，对齐不像传统机器翻译那样是隐变量，翻译误差的梯度可以直接传回对齐模型。维度上 W_a ∈ R^{n′×n}、U_a ∈ R^{n′×2n}、v_a ∈ R^{n′}，n = n′ = 1000，合计约 300 万个参数（自己算，不含偏置）。代价是每对句子要算 T_x × T_y 次打分，所以论文只用了单隐藏层；U_a h_j 和 i 无关，可以整句预先算好，只需 T_x 次（自己算）。初始化时 W_a、U_a 的元素取自均值 0、方差 0.001² 的高斯分布，v_a 全零（附录 B.1），因此训练开始时所有 e_ij 都是 0、α 是均匀分布（自己推）。

## 第 5 页：解码一步

![解码一步](05-decoder-step.png)

**讲解**：解码一步有三个输入：上一步状态 s_{i−1}（1000 维）、上一个词的嵌入 E y_{i−1}（620 维）、上下文 c_i（2000 维，由第 4 页的对齐模型从 s_{i−1} 和全部 h_j 算出）。它们同时喂给两个部分。① 状态更新用门控隐藏单元：z_i、r_i 是更新门和重置门，s̃_i 是候选状态，s_i = (1 − z_i) ∘ s_{i−1} + z_i ∘ s̃_i；每个式子都多了 C·c_i 一项（附录 A.2.2）。② 输出层是 deep output：t̃_i = U_o s_{i−1} + V_o E y_{i−1} + C_o c_i 是 2l = 1000 维，相邻两维取最大值（maxout）得到 l = 500 维的 t_i，再乘 W_o、过 softmax，得到 30,000 个目标词上的概率。右侧总结一步之内的顺序、初始状态 s_0 = tanh(W_s ←h_1)，以及“把 c_i 固定为 →h_{T_x} 就退化回 RNNencdec”。有一处小出入：正文式 4 写的是 g(y_{i−1}, s_i, c_i)，附录 A.2.2 的 t̃_i 用的是 s_{i−1}，本图照附录画。训练好后用 beam search 找近似概率最大的译文（§4.2）。

## 第 6 页：软对齐

![软对齐](06-soft-alignment.png)

**讲解**：把每个目标词的 α_ij 排成一行，就得到一张对齐矩阵。两张热图仿论文图 3(a) 和图 3(d) 的布局，数值是示意，不是论文的真实权重；论文原图用灰度（黑 = 0，白 = 1），这里改成白到橙。(a) 中英法语序大体单调，权重集中在对角线上；但英语的 European Economic Area 在法语里是 zone économique européenne，模型先让 zone 对上 Area，跳过 European 和 Economic，然后一次往回看一个词，补完整个短语（§5.2.1）。(d) 中 the man 译成 l' homme：只看 the 定不下应该译成 le、la、les 还是 l'，必须看到后面的 man；软对齐让 l' 同时参考 the 和 man，任何硬对齐（the→l'、man→homme）都帮不上这个忙。软对齐还能自然处理长度不同的短语，不必把词对到 [NULL] 上。右侧对比 Graves（2013）的手写合成：那里用高斯混合核计算权重，位置只能单调前移；翻译常常需要（长距离）调序，论文举的例子是英译德，所以单调限制在翻译里是很大的问题（§6.1）。灵活的代价是每个目标词都要给源句的每个词算权重。

## 第 7 页：结果

![结果](07-results.png)

**讲解**：左上是表 1 的 BLEU。所有设置下 RNNsearch 都高于 RNNencdec：-30 模型 21.50 对 13.93，-50 模型 26.75 对 17.82；RNNsearch-30 甚至超过 RNNencdec-50。只看源句和参考译文都不含未知词的句子（No UNK，且禁止模型生成 [UNK]），训练更久的 RNNsearch-50* 达到 36.15，RNNsearch-50 为 34.16，与 Moses 的 35.63 相当；而 Moses 另外用了 4.18 亿词的单语语料。在全部句子上 Moses 仍以 33.30 领先；两列对比说明未知词是 RNNsearch 的主要短板（这是我们的推断）。右上是表 2 节选：前四个模型都训练了 108–113 小时，RNNsearch 的更新次数和 epoch 更少，BLEU 却更高；RNNsearch-50* 训练到 252 小时（约 10.5 天，自己算）、5.0 个 epoch。左下是训练设置：WMT ’14 英法平行语料 8.5 亿词，按 Axelrod 等的方法选到 3.48 亿词；词表各 30,000；minibatch SGD + Adadelta（ε = 10⁻⁶，ρ = 0.95），每批 80 句；梯度 L2 范数超过 1 时缩放；每 20 次更新取 1600 个句对按长度排序、切成 20 个 minibatch；每个模型约训练 5 天，解码用 beam search。右下是局限：未知词（论文在结论里把罕见词列为下一步工作）、T_x × T_y 的计算量（翻译句子多为 15–40 词，问题不大，但可能限制在别的任务上的应用）、只在英→法一个语言对上评测。

## 总结：3 个核心要点

1. **问题在定长向量**：RNN Encoder–Decoder 把整句压成一个 c，句子一长效果就迅速下降（图 2）；RNNsearch 不再压缩，而是给每个源词保留一个 annotation，解码时按需读取。
2. **注意力 = 打分 + softmax + 加权求和**：e_ij = v_a^T tanh(W_a s_{i−1} + U_a h_j)，α_ij = softmax_j(e_ij)，c_i = Σ_j α_ij h_j。整个过程可微，对齐和翻译一起训练，代价是 T_x × T_y 次打分。
3. **效果与可解释性**：同样数据下 BLEU 大幅超过 RNNencdec，在不含未知词的句子上与 Moses 相当；α_ij 画出来就是一张软对齐矩阵，能看到非单调的调序和 the man → l' homme 这样的多对一参考。
