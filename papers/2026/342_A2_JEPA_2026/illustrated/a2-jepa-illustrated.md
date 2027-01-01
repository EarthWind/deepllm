# A²-JEPA 八张图解

**拉开抽屉的录像看了三千遍，给机器人一张合上的目标图，它会往哪边用力？**

Jin Li、Yijun Shen 等，2026 年 12 月。[论文 v1](https://arxiv.org/abs/2612.28528v1) · [本地 PDF](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf) · [原理导读](../342_A2_JEPA_2026_原理.md) · [互动故事](../A2_JEPA_2026_storytelling.html) · [数值练习](../../code/a2_jepa_minimal.py) · [全图总览](preview.png)

00–02 看数据怎样流过训练系统，03–04 用两个手算例子解释为什么需要这两步，05–07 查实验和例外。插图均由程序绘制。抽屉为示意，公式曲线按解析解生成，论文实测数值在各图下方列出出处。

## 00　同一个起点，两种相反的目标

![半开抽屉往外拉和向内推，四组换目标成功率](00-cover.png)

先看中间蓝色的抽屉。专家在这个位置通常继续往外拉。如果目标也要求拉开，沿着过去的动作走就可能成功。把目标图换成合上的抽屉，模型才需要认真比较向外拉和往里推的后果。

右下方四条横线分两对读。上面两条都用原始专家数据，加逆动力学几乎没有收益。下面两条用扰动后采到的数据，再加同样的训练任务，多了 26.5 个百分点。图中的百分数是七项任务的均值。

[矢量图](src/00-cover.svg) · [原文图 1](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=1) · [表 2](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=8)

## 01　记下真正让抽屉动起来的那个数

![一个原指令产生两种裁剪后的执行值，五步动作对齐一对图像](01-excitation.png)

专家想发 0.8。给这一维指令加 0.3，得到 1.1，模拟器上限是 1，最终执行 1.0。另一次减去 0.3，执行值是 0.5。专家在下一步会看执行后的真实状态，再决定怎样纠正。

训练时把第 0 帧和第 5 帧配成一对。中间经过五个原始动作，从 a0 到 a4。第 5 帧是这次观察的终点，也是下次观察的起点。拿 a5 解释刚才的位移，就错开了一步。

[矢量图](src/01-excitation.svg) · [原文式 4](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=6) · [表 1](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=7)

## 02　前后两帧，可以出两道题

![一个编码器同时接受前向预测、分布正则和逆动力学训练](02-training.png)

上排把动作当作已知条件，猜下一帧在表示空间里落在哪里。下排把两帧都给出来，反推中间的动作。一个负责向前推演，一个检查画面里还留下多少动作痕迹。

沿绿线查看输入。第二张图必须来自环境。如果把上排预测结果直接送进下排，预测器已经读过动作，有机会把答案一路传下来。到了测试时，绿色分支整个拿掉，模型只需当前观察和目标图就能开始规划。

[矢量图](src/02-training.svg) · [原文图 2、式 1–2](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=5) · [式 5](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=6)

## 03　绿线和橙线，专家能分清吗

![只做加一时两条直线都正确，动作改为负一时出现相反排名](03-ranking.png)

沿右侧虚线看，两个模型都认为动作 +1 会到终点 1。即便采一万遍同样的样本，仍然只检查到这个交点。把动作改成 −1，绿线落在 −1，橙线却到了 3。

目标是 −1。按橙线的预测，推回去的代价是 16，继续拉开的代价只有 4。规划器认真比较后，反而会把抽屉拉开。打开[互动页](../A2_JEPA_2026_storytelling.html)，先保持橙线不动，只调大方差，看看训练误差如何显露这个错误。

[矢量图](src/03-ranking.svg) · [原文命题 3.1](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=5) · [证明](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=12)

## 04　两份同分答卷，怎样再考一次

![线性高斯例子中舍弃动作响应的逆向损失差曲线](04-inference.png)

这次比较两个编码器。一个保留动作带来的即时变化，另一个把这个位置让给同样容易预测的旧信息。右侧表格里，前向误差同为 1.5，单帧编码的分布也相同。

加一道反推动作的题，保留响应的编码器就少付 0.5 的误差。左图把动作方差逐渐调小。走到最左端，给定历史就知道专家会做什么，两种答卷又打成平手。绿线来自特定数学构造，不能用它估计真实机器人的成功率。

[矢量图](src/04-inference.svg) · [原文命题 3.2](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=6) · [例 6.1](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=14)

## 05　从平均数往上看两行

![主表七项任务的换目标成功率与四组对照](05-results.png)

推窗和门锁最能说明问题。推窗只扰动动作，成功率从 22.4% 降到 18.3%。在同一批扰动数据上训练逆动力学头，才升到 78.9%。门锁也呈现类似变化。

再看抽屉。单用激励已经达到 85.2%，加逆动力学后为 87.9%。若只测这一项，很容易得出辅助损失可有可无的判断。主表的换目标同时包含只移动机械手和让物体反向运动两类测试。

[矢量图](src/05-results.svg) · [原文表 2](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=8)

## 06　箭头一样长，方向却差了九十度

![两个等长正交向量与推窗、门锁的线性探针及冻结迁移结果](06-diagnostics.png)

让模拟器从同一起点执行两串动作，两张终点图像的编码相减，得到绿色箭头。让模型自己预测这两个终点，再相减，得到橙色箭头。只看长度会给满分，再看夹角就知道出了问题。

右侧把训练好的编码器固定下来，检查能否读出手的位置、执行过的动作，再配一个新预测器。推窗的手部位置读出分数从 0.02 到 0.98，换新预测器后仍有规划收益，说明有些变化留在了编码器里。

[矢量图](src/06-diagnostics.svg) · [原文图 3](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=9) · [图 5](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=11)

## 07　画面一帧没换，抽屉成功率从 89.2% 掉到 21.8%

![固定轨迹更换标签的结果与其他世界模型对照](07-controls.png)

左表只比较都有 IDM 的两行。使用真正执行的动作，抽屉得到 89.2%。将动作列换成专家原本打算做的事，得到 21.8%。两组看到过同样的场景，改变的是用哪条动作解释这段变化。

右表换成直接读取仿真状态的模型，动作激励依然有帮助。也有反例，PLDM 在推物块上单独使用激励后掉了 5.6 个百分点。左表是单独的标签对照，不能拿里面的 89.2% 替换主表的 87.9%。

[矢量图](src/07-controls.svg) · [原文图 6](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=11) · [图 7](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=12) · [表 3](../A2_JEPA_From_Continuation_to_Consequences_arXiv_v1.pdf#page=9)

## 重新绘制

从仓库根目录执行。第一条只写 SVG。第二条用 Chrome 或 Chromium 渲染 3200×1800 PNG，并调用 Pillow 拼接预览。建议安装 Noto Sans CJK SC 以保持原排版。第二条追加 --wechat 可通过本机 wechat-article 技能的 make_cover.py 输出横版和方形封面。

~~~bash
python3 -B papers/2026/342_A2_JEPA_2026/illustrated/src/figures.py --svg-only
python3 -B papers/2026/342_A2_JEPA_2026/illustrated/src/figures.py --preview
~~~

[绘图源码](src/figures.py) · [H-JEPA 系列绘图组件](src/lib.py) · [数值与曲线计算](../../code/a2_jepa_minimal.py)
