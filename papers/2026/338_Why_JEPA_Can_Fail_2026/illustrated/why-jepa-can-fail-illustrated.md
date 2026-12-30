# Why JEPA and LeJEPA Can Fail at Every Global Optimum 八张图解

**一块屏幕，一张底图，一个号码。你打算猜下一帧的号码，模型却在猜下一帧的底图。**

Tianhao Chen，PearsEVO，2026 年 12 月。[论文 v1](https://arxiv.org/abs/2612.26987v1) · [本地 PDF](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf) · [原理导读](../338_Why_JEPA_Can_Fail_2026_原理.md) · [互动故事](../Why_JEPA_Can_Fail_2026_storytelling.html) · [数值练习](../../code/why_jepa_can_fail_minimal.py) · [全图总览](preview.png)

图册编号从 00 开始。00–03 讨论同一个百分类反例，04–05 看近最优时能读出什么，06–07 改动训练目标和信息条件。所有曲线按公式生成，原文图号与页码另标。

## 00　四条横线，始终只考一道题

![完整输入和号码标量达到99%，两种训练目标的任意最优编码仅达1%](00-cover.png)

上面两条横线一样长。知道整张画面可以答对 99%，把画面压缩成一个数，只要记住当前号码，同样可以答对 99%。这排除了“一个数太少”的解释。

下面两条横线短得几乎看不见。它们来自两个不同的训练目标，分别对各自的所有全局最优编码成立。分类器可以用任意规则。图里的数字来自构造分布的精确计算，不能用来估计视频模型的平均表现。

[矢量图](src/00-cover.svg) · [原文图 1、定理 1](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=4)

## 01　两次独立抽签

![背景和号码各自选择保留或重抽，重抽仍有机会得到原号码](01-refresh.png)

屏幕当前显示 37。下一帧继续猜 37，成功率为什么会比号码的保留率高一点？重抽时，37 也在抽签箱里。直接保留的概率是 98/99，重抽又抽到它的概率是 1/9900，合计正好 99%。

背景从一万种图案里选，它的保留率比号码高约 0.51 个百分点。底图换不换与号码换不换独立。如果只知道底图，号码仍然有一百种等可能的答案。

[矢量图](src/01-refresh.svg) · [原文第 2 节](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=2)

## 02　白化目标把方差留给谁

![按行、列和交互分解方差，三种非负成本一起构成超额](02-white.png)

把编码器摊成一张表，每行固定背景，每列固定号码。沿着一行走一遍，测读数变化，再对各行平均。这就是图中的 h。只要有一行的读数随号码改变，h 就大于零。

右边每一项都要付出代价，第一项还是严格正的系数乘以 h。只记背景可以把三项全降到零。于是每个最优解都只能把同一行抄成同一个数。跨行仍然可以有差别，单位方差要求也能满足。

[矢量图](src/02-white.svg) · [原文引理 1、式 5–7](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=4)

## 03　每行挑一个代表，分布变了怎么办

![按行复制代表值，右侧给出对齐收益与正则代价的系数](03-sigreg.png)

双视图 LeJEPA 的这个目标还给输出分布打分。将一行抄平，原先很少出现的值可能突然占满整行。必须检查正则会因此增加多少。

每行独立抽一次，抽完固定。对所有抽法取平均。按论文的 17 个频率、批量 128 和指定权重复算，蓝条比橙条长，净收益系数约为 0.000832。只要原表的 h 大于零，就至少有一张替换表比它好。作者另用一张正负平衡的表排除全常数解。

[矢量图](src/03-sigreg.svg) · [原文式 9](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=5) · [附录 A](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=19)

## 04　990,001 是怎样数出来的

![两行三列的小表展示同值分组，百分类准确率从1%到99%](04-grid.png)

左边六个格子里有四个不同读数。看到甲，你无法分清当前是号码 0 还是 1。挑一个猜，总能猜对其中一格。乙、丙、丁也各能猜对一格，合计四格。比每行只答对一格多出两格，得到 q 等于 2。

右边换回原表。多答对的当前状态数可以从 0 取到 990,000。难点在于给不同分组微调读数，让训练损失恰好相同，并为每张表重新配好预测器。这个结论描述哪些答案可能出现，没有告诉我们哪一个更常见。

[矢量图](src/04-grid.svg) · [原文定理 2](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=6) · [附录 B](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=20)

## 05　贴得很近的两个刻度

![左侧损失平滑增长，右侧精确读数在零点跳变，有噪声时平滑上升](05-readout.png)

改为正负两个符号。先从左往右看，任务信号越强，额外损失按平方增加。再从右往左看绿色线，只要两种读数还没有完全合在一起，精确读者就能认出当前符号，猜下一符号可以答对 80%。到了零点，只剩 50%。

橙线加入标准差为 0.04 的高斯噪声。信号幅度同为 0.04 时，准确率约为 70.48%。这里读者额外知道背景，现实中若看不到背景，这条线只能当上界。故事版可自行调整信号与噪声。

[矢量图](src/05-readout.svg) · [原文图 2](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=7) · [滑块实验](../Why_JEPA_Can_Fail_2026_storytelling.html)

## 06　怎样让合并状态付出代价

![合并两个预测均值的最低代价，以及背景线索相关性对选择的影响](06-repair.png)

左边指定一道外部考题。三个状态的最佳预报分别是 0、2、5。如果编码把前两个状态合并，最划算的共同答案是 1，额外均方误差仍有三分之二。把允许的误差压到这个值以下，三者就必须分开。

右边换一种办法。先给读者一条关于背景的线索，扣掉它已经能解释的成绩。在线索足够可靠时，模型保留号码带来的额外收益更大。临界值只适用于图中的四状态参数。

[矢量图](src/06-repair.svg) · [原文定理 6–7](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=10)

## 07　手里有按钮，还得知道按哪一个

![交换动作游戏与投影前后不同的信息，底部标明SADL例子的范围](07-scope.png)

目标是让号码变成 00。按下 37 会交换 00 和 37。看见当前号码的人知道要按哪一个，只见底图的人拿到同样的按钮，仍要盲猜。动作条件预测和实际执行时可用的信息需要分别检查。

右图的两个骨干，一个留着号码，一个丢了号码。只取第一坐标做投影，两者就一模一样。回到自己的实验，先在投影前后各测一次，再看噪声会让成绩掉多少。论文还给出了一个两层都只传背景的 SADL 特例，条件写在原文第 15–16 页。

[矢量图](src/07-scope.svg) · [原文定理 9–10](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=14) · [命题 8](../Why_JEPA_and_LeJEPA_Can_Fail_at_Every_Global_Optimum_arXiv_v1.pdf#page=25)

## 重新绘制

从仓库根目录执行。第一条生成 SVG，第二条调用 Chrome 或 Chromium 渲染 3200×1800 PNG 并用 Pillow 拼接总览。原版使用 Noto Sans CJK SC。第二条加 --wechat 可调用本机 wechat-article 技能的 make_cover.py 生成两种封面。

~~~bash
python3 -B papers/2026/338_Why_JEPA_Can_Fail_2026/illustrated/src/figures.py --svg-only
python3 -B papers/2026/338_Why_JEPA_Can_Fail_2026/illustrated/src/figures.py --preview
~~~

[绘图源码](src/figures.py) · [H-JEPA 系列绘图组件](src/lib.py) · [数值与曲线计算](../../code/why_jepa_can_fail_minimal.py)
