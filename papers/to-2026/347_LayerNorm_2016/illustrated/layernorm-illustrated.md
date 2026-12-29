# LayerNorm 八张图解

**给定一个 5，怎样知道它偏高还是偏低？先圈出参与比较的那一组数。**

Jimmy Lei Ba、Jamie Ryan Kiros、Geoffrey E. Hinton，2016 年 7 月。[原文 v1](https://arxiv.org/abs/1607.06450v1) · [本地 PDF](../Layer_Normalization_arXiv_v1.pdf) · [原理导读](../347_LayerNorm_2016_原理.md) · [互动故事](../LayerNorm_2016_storytelling.html) · [数值练习](../../code/layernorm_minimal.py) · [图册总览](preview.png)

00–02 只用纸笔就能算。03–04 沿前向和反向各走一遍。05–06 回到论文报告的实验，07 延伸到 Transformer。编号为本图册顺序，原文图表另标。点击每张图下的矢量图链接可放大查看。

## 00　同一格为什么有两个答案

![同一张两行四列的表，5 同时位于一行和一列](00-cover.png)

把一层中四个神经元的读数记在纸上。一句话占一行，同一个神经元在不同句子上的读数排成一列。看第一行第三格的 5。与它同列的数是 7，按列比较它偏低。它所在行的均值只有 4，按行比较又偏高。

这两次判断都成立。训练态 BatchNorm 在这张表里沿列取参照，LayerNorm 沿行取参照。下面先暂时关掉可学习的缩放和平移。

[矢量图](src/00-cover.svg) · [原文式 2–3](../Layer_Normalization_arXiv_v1.pdf#page=2)

## 01　只换第二行

![同批样本的第三维从 7 换成 3 后，BN 变号而 LN 保持不变](01-axes.png)

遮住第二行，先算第一行的 LN。再把纸移开，把第二行四项都改小 4。原先由 5 和 7 组成的第三列变成 5 和 3。列均值从 6 降到 4，列标准差仍是 1。那个 5 从低于均值一格，变成高于均值一格。

第一行独自就能算出的 +0.447 没变。这里忽略稳定项。常规 BN 推理时会使用累积统计量，届时再换同伴，通常就看不到这次变号了。

[矢量图](src/01-axes.svg) · [原文第 2–3 节](../Layer_Normalization_arXiv_v1.pdf#page=2)

## 02　第二个特征怎么又变正了

![四个输入逐步经过减均值、除标准差和逐特征仿射](02-forward.png)

第一行减去 4，留下 −3、−1、1、3。平方和为 20，除以 4，再开平方，得到约 2.236。第二个特征此时是 −1 除以 2.236，约为 −0.447。

再看下一步。它有自己的增益 2 和偏置 1，结果约为 +0.106。若调试时发现最终输出均值不为零，先在乘增益之前取一次中间值。这样能把统计量问题和参数问题分开。

[矢量图](src/02-forward.svg) · [原文式 15–16](../Layer_Normalization_arXiv_v1.pdf#page=13)

## 03　顺着记忆往右看

![LSTM 的历史与输入各自归一化，记忆保留原值向前传递](03-rnn.png)

把手指放到记忆更新后的位置。沿读出方向走，会先经过 LN，再经过双曲正切和输出门。沿时间方向走，带去下一步的是刚更新的记忆。用归一化后的临时值覆盖原记忆，就改变了下一步可以取回的内容。

左边两路投影也有讲究。阅读理解和手写生成先让历史、输入各自算好统计量再相加。DRAW 在这两处都没加 LN，只改读出。论文中的循环网络并不共享一张接线图。

[矢量图](src/03-rnn.svg) · [原文式 20–28](../Layer_Normalization_arXiv_v1.pdf#page=13) · [式 29–31](../Layer_Normalization_arXiv_v1.pdf#page=14)

## 04　盯着第三格，推一下第四格

![平移和缩放方向的几何关系与第三个输出的四个偏导](04-geometry.png)

单独抬高最后一项 7，第三格的原始值仍然是 5，但均值、分母都变大了。第三个标准化读数随之下降。图中的负柱表示这一方向的局部变化率，柱高对应偏导数。

把四个偏导加起来，结果接近 0。整行一起加同一个量，四项影响恰好抵消。再把输入整体放大一倍，在忽略稳定项、方差非零时结果也不变。梯度柱是从示例推算的，原文表 1 列出的是不变性。

[矢量图](src/04-geometry.svg) · [原文表 1](../Layer_Normalization_arXiv_v1.pdf#page=4) · [导数与差分验证](../../code/layernorm_minimal.py)

## 05　先认清检索方向，再看训练预算

![图找文、文找图和句子语义相关度三项观察](05-results.png)

同一对图文可以出两道题。给图找描述，第一名命中率从 46.6% 到 48.5%。给描述找图，从 37.8% 到 38.9%。前面那组多了 1.9 个百分点。用时为基线的 60% 说的是到达各自最佳验证表现所花的时间。

句向量表里，先用手盖住带匕首号的一行。剩下作者两次各训练 100 万步的记录，SICK 均方误差从 0.298 到 0.277。再移开手，0.270 对应约 170 万步。

[矢量图](src/05-results.svg) · [原文表 2](../Layer_Normalization_arXiv_v1.pdf#page=6) · [表 3](../Layer_Normalization_arXiv_v1.pdf#page=8)

## 06　曲线先到，终点可能很近

![阅读理解、DRAW、在线手写、全连接分类和卷积的实验范围](06-limits.png)

先看横轴，再看纵轴。DRAW 在早期走得快，200 轮后两种方法的测试负对数似然变分上界只隔了 0.27 nats。手写生成每行平均约 700 步，LN 较早达到相近的似然水平。

左上角的 CNN 是新闻语料名。页底讨论的卷积网络才是另一种模型。作者在初步卷积实验中看到 BN 占优，提出中心和边缘的特征可能不适合共用统计量。这个解释还有待进一步验证。

[矢量图](src/06-limits.svg) · [原文图 2](../Layer_Normalization_arXiv_v1.pdf#page=7) · [图 4–5](../Layer_Normalization_arXiv_v1.pdf#page=9) · [图 6 和第 6.7 节](../Layer_Normalization_arXiv_v1.pdf#page=10)

## 07　先圈一行，再沿残差走一遍

![每个 token 单独统计，以及 Post-LN 和 Pre-LN 的加法路径](07-transformer.png)

常见 Transformer 输入有批量、位置、特征三维。固定一个样本和一个位置，沿最后一维圈出一行。把句子末尾换个词，对这一行直接做 LN 的统计范围依然只有它自己。上游注意力是否让两个位置交流是另一个问题。

现在用手挡住子层，假设它输出零。Post-LN 仍要把输入归一化，Pre-LN 的残差加法原样返回输入。这个小测试可以检查模块连线。两种顺序来自后续工作，2016 年论文没有做这组比较。

[矢量图](src/07-transformer.svg) · [Transformer 原文](https://arxiv.org/abs/1706.03762) · [第 98 篇 Pre-LN 分析](../../98_Pre_LN_2020/98_Pre_LN_2020_原理.md)

## 重新生成

在仓库根目录执行。第一条只生成矢量源文件。第二条使用 Chrome 或 Chromium 渲染 3200×1800 PNG，并用 Pillow 拼出图册总览。原版字体为 Noto Sans CJK SC。在第二条末尾加 --wechat 可调用本机 wechat-article 技能的 make_cover.py 生成横版和方版封面。

~~~bash
python3 -B papers/to-2026/347_LayerNorm_2016/illustrated/src/figures.py --svg-only
python3 -B papers/to-2026/347_LayerNorm_2016/illustrated/src/figures.py --preview
~~~

[绘图脚本](src/figures.py) · [H-JEPA 系列组件](src/lib.py) · [数值练习](../../code/layernorm_minimal.py)
