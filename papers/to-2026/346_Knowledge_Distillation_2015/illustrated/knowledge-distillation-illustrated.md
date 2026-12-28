# 知识蒸馏八张图解

**一个 2 有点像 3，另一个 2 更像 7。正确答案相同，教师留下的第二选择却不同。**

Geoffrey Hinton、Oriol Vinyals、Jeff Dean，*Distilling the Knowledge in a Neural Network*。[论文 v1](https://arxiv.org/abs/1503.02531v1) · [本地 PDF](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf) · [原理导读](../346_Knowledge_Distillation_2015_原理.md) · [交互故事版](../Knowledge_Distillation_2015_storytelling.html) · [数值实验](../../code/knowledge_distillation_minimal.py) · [八图总览](preview.png)

00–03 用同一个三分类算例讲方法，04–06 读原论文的实验，07 用两条训练样本做一次独立验证。图册编号与论文中的公式、表格编号分开使用。

## 00　遮住蓝色以后，还剩多少信息

![两个手写的2，第一名都一样，第二选择却互换](00-cover.png)

先遮住两排蓝色长条，只看绿色与橙色。上面的 2 弧线饱满，老师把 3 排在第二位。下面的 2 有平直的起笔，7 的分数更高。这个区别在独热标签里看不到。

本册以蓝、绿、橙表示三种候选数字的概率，类别顺序固定为 2、3、7。笔迹由代码绘制，分数专为讲解构造。底部四组数字分别取自原文 §3、表 1 和 §5.5。

[矢量源图](src/00-cover.svg) · [论文第 2 页的手写数字例子](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=2)

## 01　把温度从 1 调到 8

![温度为1、2、8时各类别的概率条形图](01-temperature.png)

原始分数固定为 (4, 2, −4)。从左往右，第一名一直是 2。橙条从几乎看不见，增长到占总概率约六分之一。与此同时，绿色和橙色的概率比从约 403 倍缩小到约 2.12 倍。

**概率比在缩水，为什么还要升温？** 当两项都非常小时，即便它们相差许多倍，对训练的作用也可能很弱。调高温度能让尾部候选分到更多质量。继续升温，三项又会越来越接近。下一张图看看学生如何利用这种变化。

打开[故事版](../Knowledge_Distillation_2015_storytelling.html)的第二幅图下方，可以拖动温度滑块。勾选“换成平头的 2”，留意哪些条形会交换位置。把温度从 8 拖到 20，还能观察到中间那一项的概率开始回落。

[矢量源图](src/01-temperature.svg) · [论文式 1](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=2)

## 02　从学生分数框出发，沿着两条线走

![教师软目标和真实标签分别监督学生的两种温度分布](02-training.png)

上方的蓝线让学生使用和教师相同的温度。右表中，教师在温度 2 下将 26.54% 的概率给了 3。学生若只给 3 很小的概率，即使第一名正确，也会受到这条分支的纠正。

下方的绿线让学生回到常温，根据真实标签训练。两条路共用同一份学生原始分数，只有换算概率时的温度不同。迁移样本没有真实标签时，仍可以计算上面的软目标损失。

[矢量源图](src/02-training.svg) · [论文第 3 页](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=3)

## 03　答对了以后，梯度往哪走

![对照师生分布和不同温度下类别3的梯度](03-gradient.png)

教师和学生对正确答案的概率都为 72.14%。学生却把 3 和 7 的位置交换了。只看软目标分支，3 的梯度约为 (0.01321 − 0.26539) / 2 = −0.12609。做梯度下降时，要把这项分数提高。7 的分数朝反方向调。

乘回温度平方以后，梯度从约 −0.12609 变成 −0.50435。最右列是高温下的极限，温度 2 离这个极限很远。读原文式 4 时，还要看上一行的条件，每个样本分别减去自己的类别均值。给一整排分数加上相同的常数，不应凭空制造新的学习信号。

[矢量源图](src/03-gradient.svg) · [论文式 2–4](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=3)

## 04　把 3 藏起来，再数两次错题

![完整迁移集的小模型错误数对比，和拿掉3后调偏置的对照](04-mnist.png)

左图先给出正常训练的结果。教师错 67 张，普通小模型错 146 张，蒸馏后错 74 张。小模型原本和老师差 79 张，追上了其中的 72 张。

右图换了一次训练。迁移集中没有真值为 3 的图片，但输出层里 3 的位置一直存在。教师见过 3，也会给它打分。请分别计算三笔账。

| 问题 | 计算 | 答案 |
| --- | --- | --- |
| 原样认对多少张 3 | 1010 − 133 | 877 张 |
| 偏置提高后又认对多少张 3 | 133 − 14 | 净增 119 张 |
| 为什么全部错误只少了 97 张 | 119 − (95 − 73) | 其他类别多错了 22 张 |

98.6% 对应调高偏置后的 996/1010。偏置按测试集整体表现挑选，这个数字描述事后校准的结果。换一批数据要重新验证。

[矢量源图](src/04-mnist.svg) · [论文第 4 页](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=4)

## 05　一张图里有两次语音实验

![十模型集成与单模型的语音识别结果，以及百分之三训练集实验](05-speech.png)

左边先从 61.1 和 60.8 里分别扣掉基线 58.9。拿学生追上的 1.9 除以集成取得的 2.2，得到约 86.4%。词错误率 WER 越低越好，蒸馏学生和集成在论文显示精度下相同。

右边沿着最后两行横向读。用 3% 的数据，硬标签模型训练帧准确率高 1.9 个百分点，测试帧准确率却低 12.5 个百分点。教师看过全量数据，它对其他候选发音状态的判断给学生带来了额外约束。

[矢量源图](src/05-speech.svg) · [论文表 1](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=5) · [论文表 5](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=8)

## 06　一位懂桥的专才，怎样给汽车打分

![桥梁专才把汽车和树合成其他，整体准确率从25.0%到26.1%](06-specialists.png)

专才只在意两种桥之间的差别。为了与它比较，通才覆盖的全局分布需要先合并类别。汽车占 0.20，树占 0.10，专才眼里的“其他”就占 0.30。这个动作发生在计算 KL 散度之前。

试着把汽车改成 0.25、树改成 0.05。桥梁专才看到的三项概率保持不变，通才却能看出区别。多位专长不同的模型就这样共同约束一份全局答案。

右边整体提高 1.1 个百分点，相对增幅为 4.4%。原文最后说明，61 位专才仍然属于集成系统，尚未证明能把这份收益带回单个大模型。

[矢量源图](src/06-specialists.svg) · [论文式 5](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=6) · [表 3–4](../Distilling_the_Knowledge_in_a_Neural_Network_arXiv_v1.pdf#page=7)

## 07　两次都排第二，中点能拿第一吗

![同样的两个训练端点，类别3在中点的概率从0.74%变成78.70%](07-transfer.png)

沿横轴看，模型只在 −1 和 +1 处拿到练习。左边老师只报第一名，右边老师把每项分数换成软分布。两边均让学生用直线给每个类别打分。图里显示分数经过 softmax 后的概率，因此曲线可以弯曲。

看右边绿色曲线。3 对 2 的分数差在两端是 −2 和 +6，中点平均为 +2。3 对 7 的分数差恰好相反，中点也为 +2。两次亚军在中点同时领先另外两类。这组结果来自随文程序训练的合成模型。

还有一个反例。将程序中教师的 bend 从 0 改为 4，两端评分完全不变，中点对 3 的概率从 78.70% 变到 6.34%。学生读到的题一样，就没有信息区分这两位老师。原理导读第 12 节给出推导。

[矢量源图](src/07-transfer.svg) · [标准库实验](../../code/knowledge_distillation_minimal.py)

## 如何重新生成

沿用 [H-JEPA 图册](../../../2026/324_H_JEPA_2026/illustrated/h-jepa-illustrated.md)的白底、标题层级、蓝绿橙配色和 16∶9 画布。手写笔迹、箭头和曲线均由 [figures.py](src/figures.py) 与 [lib.py](src/lib.py) 输出为 SVG。浏览器以双倍像素渲染 3200 × 1800 PNG。程序直接调用数值实验的 softmax、损失、表格和训练结果。

在仓库根目录执行。第一条只需 Python 3，第二条只写矢量文件，第三条还需要 Chrome 或 Chromium、Pillow 和中文字体。

~~~bash
python3 -B papers/to-2026/code/knowledge_distillation_minimal.py
python3 -B papers/to-2026/346_Knowledge_Distillation_2015/illustrated/src/figures.py --svg-only
python3 -B papers/to-2026/346_Knowledge_Distillation_2015/illustrated/src/figures.py --preview
~~~

本地安装 paper-craft-skills 的 wechat-article 后，可以重建两种公众号封面与图文。公众号使用静态图，温度滑块仅在故事版运行。

~~~bash
D=papers/to-2026/346_Knowledge_Distillation_2015
python3 -B "$D/illustrated/src/figures.py" --preview --wechat
python3 ~/.codex/skills/wechat-article/scripts/to_wechat.py \
  "$D/Knowledge_Distillation_2015_storytelling.html" "$D/wechat/wechat.html" \
  --digest "学生没看过一张手写的 3，却认出了 1010 张中的 877 张。老师每次批改别的数字，都把第二名也写了下来。" \
  --cover wechat-cover.png --cover wechat-cover-1x1.png \
  --note "配图由代码重绘，手算和合成实验已单独标明。"
~~~
