# word2vec（Efficient Estimation of Word Representations in Vector Space + Distributed Representations of Words and Phrases）— 图解

## 论文信息

- 论文 1：[arXiv:1301.3781v3](https://arxiv.org/abs/1301.3781v3)（Mikolov, Chen, Corrado, Dean，2013-01）· 本地 PDF：[Efficient_Estimation_of_Word_Representations_in_Vector_Space_arXiv_v3.pdf](../Efficient_Estimation_of_Word_Representations_in_Vector_Space_arXiv_v3.pdf)
- 论文 2：[arXiv:1310.4546v1](https://arxiv.org/abs/1310.4546v1)（Mikolov, Sutskever, Chen, Corrado, Dean，NIPS 2013）· 本地 PDF：[Distributed_Representations_of_Words_and_Phrases_arXiv_v1.pdf](../Distributed_Representations_of_Words_and_Phrases_arXiv_v1.pdf)
- 配套导读：[word2vec 原理导读](../286_Word2Vec_2013_原理.md) · 故事版：[Word2Vec_2013_storytelling.html](../Word2Vec_2013_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 两个 log-linear 架构（CBOW / Skip-gram）与输入词向量，橙 = 输出层加速与训练技巧（层次 softmax、负采样、降采样、短语），灰 = 之前的语言模型（NNLM、RNNLM）、完整 softmax、早期公开词向量
- 图中“1301”指第一篇，“1310”指第二篇。数值取自 1301.3781v3 与 1310.4546v1；标注“示意”的是为了讲清机制自己造的例子（第 3 页的词频与 Huffman 树、第 4 页的噪声词与词频、第 5 页的短语合并过程、第 6 页国家—首都的坐标）；标注“自己算”的是按论文数据或公式推出来的，不是论文原文结论（第 2 页动态窗口的采样概率、第 3 页的平均路径长、第 5 页 f ≤ t 时不丢弃、第 7 页的核·天）
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：神经网络语言模型的开销主要在非线性隐藏层和 V 维 softmax。word2vec 把隐藏层整个去掉，只剩“查词向量 + 线性分类器”，输出层再换成层次 softmax 或负采样，于是能在几十亿到上千亿词上训练。右侧的草图是这么做的结果：king→queen 和 man→woman 是同一段位移，France→Paris 和 Italy→Rome 也是。底部四个数字依次是两种架构、输出层每个样本的点积次数（从 V 降到 k + 1）、单机优化实现每天能处理的词数，以及 1301 表 6 里的最好总准确率。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：左边是 Bengio 2003 的前馈 NNLM：前 N 个词查表得到投影层，再经过一个 tanh 隐藏层，最后是 V 维 softmax。1301 把每个训练样本的代价写成 Q，总代价 O = E × T × Q。NNLM 的 Q = N×D + N×D×H + H×V，输出层用层次 softmax 换成约 H×log₂V 后，大头就落在 N×D×H 上；RNNLM 的大头则在 H×H。word2vec 的做法是把这一层整个删掉：CBOW 把上下文向量取平均后直接预测中心词，Skip-gram 用中心词逐个预测窗口里的词，两者的 Q 都不含 H。剩下的瓶颈只有 V 维 softmax，1301 用层次 softmax 处理，1310 又补了负采样和高频词降采样。

## 第 2 页：CBOW 与 Skip-gram

![CBOW 与 Skip-gram](02-cbow-vs-skipgram.png)

**讲解**：上方按论文图 1 重画。CBOW 的各个上下文位置共用一张输入矩阵，向量直接求平均，所以词序不影响投影；论文的最佳设置是前 4 个加后 4 个词。Skip-gram 反过来，拿中心词的向量去分别预测窗口里的每个词，目标是 1310 式 1。它每个中心词要做 2R 次分类，比 CBOW 慢（1301 表 5：3 天对 1 天），但语义类比好得多。左下是 Skip-gram 的动态窗口：每个中心词先抽 R ∈ {1, …, C}，再取前后各 R 个词，所以距离 d 的词被选中的概率是 (C − d + 1)/C，近的词等于权重更大（概率是按论文描述自己算的）。右下是两种架构共同的瓶颈：1310 式 2 的 softmax 分母要对整个词表求和，W 通常是 10⁵–10⁷。

## 第 3 页：层次 softmax

![层次 softmax](03-hierarchical-softmax.png)

**讲解**：左边用 7 个词、示意词频建出一棵 Huffman 树（自己算），橙色是到目标词 cat 的路径。层次 softmax 把“在 W 个词里选一个”拆成从根到叶子的一串左右二选一：路径上每个内部节点 n 有一个向量 v′ₙ，往指定的孩子走记 +1，往另一边走记 −1，p(w | w_I) 就是这些 σ(±v′ₙ·v_wI) 的连乘（1310 式 3）。因为 σ(x) + σ(−x) = 1，所有叶子的概率加起来自动是 1。代价正比于路径长，平均不超过 log W；Huffman 树让高频词的路径更短，1301 说百万词表时比平衡二叉树约快 2 倍。它的参数也和普通 softmax 不同：每个词只有一个输入向量，输出侧是 W − 1 个内部节点向量。效果上，1310 表 1 里 HS 在不降采样时只有 47%，加上 10⁻⁵ 降采样升到 55%。

## 第 4 页：负采样

![负采样](04-negative-sampling.png)

**讲解**：左边是一个训练样本：输入词 France，真实上下文词 Paris，再从噪声分布里抽 k = 5 个词（图中的噪声词是示意）。每一行都是一次独立的 sigmoid 打分，真词要 σ(v′·v) → 1，噪声词要 σ(−v′·v) → 1，所以每个样本只碰 k + 1 个输出向量，而不是整个词表。右上是 1310 式 4，它直接替换 Skip-gram 目标里的每一项 log p(w_O | w_I)；k 的经验值是小数据 5–20、大数据 2–5。右中是噪声分布：一元词频取 3/4 次方再归一化，高频词的采样概率被压低、低频词被抬高（柱状图的词频是示意，数值自己算），论文说它在所有任务上都明显好于原始一元分布和均匀分布。底部是三种输出层的区别：NCE 需要噪声样本和噪声概率，近似最大化 softmax 的对数概率；负采样只要样本，也不再追求近似概率，只管把向量学好。1310 表 1 里 NEG-5 用 38 分钟得到 59%，高于 HS 的 47% 和 NCE-5 的 53%。

## 第 5 页：高频词降采样与短语

![降采样与短语](05-subsampling-and-phrases.png)

**讲解**：左边是 1310 式 5：每个词以 1 − √(t / f) 的概率被丢掉，t 通常取 10⁻⁵。词频是 10⁻⁴ 的词丢 68%，10⁻² 的丢 97%，the、a、in 这类词几乎全丢；f ≤ t 时公式不大于 0，等于全部保留（自己推）。能丢的理由是：France 和 the 一起出现几乎没有信息量，高频词的向量看过几百万次之后也不怎么变了。效果是训练快 2–10 倍，低频词的向量反而更准：表 1 里 NEG-5 从 38 分钟降到 14 分钟，HS 的准确率从 47% 升到 55%。右边是短语：用 1310 式 6 的 score 给二元组打分，超过阈值就并成一个 token，δ 防止罕见词拼出大量短语；跑 2–4 遍、阈值逐遍降低，就能长出 new_york_times 这样的长短语（合并过程是示意）。短语类比测试有 3218 题，表 3 里降采样让 HS 从 19% 升到 47%；最好成绩 72% 用了 330 亿词、HS、1000 维和整句上下文，数据降到 60 亿词时为 66%。

## 第 6 页：向量算术

![向量算术](06-vector-arithmetic.png)

**讲解**：左边是 1301 的类比测试怎么做：算 X = vec(biggest) − vec(big) + vec(small)，在全部词向量里找余弦最近的词，排除三个输入词，必须正好是 smallest，同义词也算错。测试集有 5 类语义 8869 题、9 类句法 10675 题。中间仿 1310 图 2 的布局画了国家和首都：每一对的位移几乎平行，而训练时从没告诉模型“首都”是什么（坐标是示意，不是真实投影）。右边是 1310 表 5 的加法组合：Russian + river 的最近邻里有 Volga River，German + airlines 得到 Lufthansa。论文的解释是，词向量近似它上下文分布的对数，两个向量相加相当于两个上下文分布相乘，也就是“与”。底部是 1301 表 8 的真实输出，有对有错：big : bigger 推出 small : larger，copper : Cu 推出 uranium : plutonium，都不对；按精确匹配算，这张表只有约 60% 正确。

## 第 7 页：结果

![结果](07-results.png)

**讲解**：左列是 1301 表 3：同样 640 维、同样 3.2 亿词的 LDC 语料，CBOW 句法最好（64%），Skip-gram 语义远超其他架构（55% 对 CBOW 的 24%），RNNLM 的词向量直接连着非线性隐藏层，表现最差。中列是 1301 表 6：在 DistBelief 上用 60 亿词训练，CBOW 和 Skip-gram（1000 维）的总准确率是 63.7% 和 65.6%，NNLM（100 维）是 50.8%；按天数 × CPU 核数折算，NNLM 约 2520 核·天，word2vec 约 280–313 核·天（自己算），NNLM 1000 维则“训练时间太长，没能跑完”。右列是 1310 表 1：空心点是不降采样，橙色实心点是加 10⁻⁵ 降采样，所有方法都更快，准确率也不降。底部四个数字：比当时公开的词向量高出一大截（Collobert-Weston 11.0% 对 Skip-gram 53.3%，1301 表 4）；Skip-gram 与 RNNLM 组合在 MSR 句子补全上达到 58.9%，超过此前最好的 55.4%；短语类比 72%；维度和数据要一起加（1301 表 2，CBOW 从 23.2% 到 50.4%）。

## 总结：3 个核心要点

1. **简单模型 + 更多数据，胜过复杂模型 + 少量数据**：去掉非线性隐藏层后，每个样本的代价只剩查表和输出层，能在几十亿到上千亿词上训练；同样的算力下，词向量质量明显超过 NNLM 和 RNNLM。
2. **输出层是第二个瓶颈，三招解决**：层次 softmax 用 Huffman 树把代价降到约 log₂V；负采样只把真词和 k 个噪声词分开，噪声分布取 U(w)^{3/4}；高频词降采样既提速又让低频词更准。
3. **线性结构是副产品，也是最有影响的发现**：关系表现为可平移的位移，组合表现为相加，类比题可以用 vec(b) − vec(a) + vec(c) 来答；短语当成一个 token 训练后，这套性质也能用到 New York Times 这样的多词实体上。
