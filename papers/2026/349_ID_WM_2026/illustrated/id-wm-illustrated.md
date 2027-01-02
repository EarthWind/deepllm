# ID-WM 图解｜穿过一扇门的两种计算

[原理导读](../349_ID_WM_2026_原理.md) · [交互故事版](../ID_WM_2026_storytelling.html) · [图册总览](preview.png) · [数值实验](../../code/id_wm_minimal.py) · [作者视频](https://id-wm.github.io/)

这八张图按同一个问题展开。给定目标以后，哪些量由模型预测，哪些量还要靠搜索求解？图号 00–07 属于本图册，图下链接指向论文原页，点击矢量图可放大查看标注。路线和一维算例是教学示意，实验数据来自 arXiv v1，百分数与原文小数等值。

## 00　门口为什么值得绕过去

![分层路线与三种预算下的成功率](00-cover.png)

先看橙色虚线。它沿最短的几何方向走，却穿过了实墙。再看蓝色路线，起步时看上去走偏了，两颗空心点却让小球从门洞穿了过去。上层负责提出类似这样的中间状态，下层要把每一段变成可以执行的控制。

右下条形图切换到了推 T 块任务。单层重规划从 15 轮加到 45 轮，成功率只从 21% 到 28%。ID-WM 用 15 轮达到 77%。要解释差距，需要看两者在每轮里究竟搜索什么。

[矢量图](src/00-cover.svg) · [图 1](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=2) · [表 8](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=21)

## 01　把时间轴对齐

![上下层时间轴与动作、噪声的区别](01-hierarchy.png)

沿左侧虚线往下看。上层从起点到第一个圆点只跳一次，下层要预测五次。每一步又覆盖五个环境步，所以第一站对应第 25 步。一轮安排五站，覆盖 125 个环境步。上层状态连线没有写出每个时刻怎么控制小球，蓝色圆点之间仍有整段动作需要补齐。

右侧两个搜索框都可以用交叉熵方法。把上面的噪声向量直接当成下面的执行动作，会绕过下层的全部工作。

[矢量图](src/01-hierarchy.svg) · [图 2](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=4) · [表 10、11](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=22)

## 02　训练时加噪，规划时挑噪声

![条件扩散从加噪学习到确定性采样](02-diffusion.png)

在离线轨迹中取一对相隔指定时间的状态，给靠后的状态加噪，用靠前的状态作条件。规划时手里只有起点，给出一份初始噪声就能启动反向过程。在确定性设置下，保留相同起点和噪声就能重做同一份提议。

右侧三条分支是可能的候选，并无固定语义。换一个起点，第一份噪声完全可能让小球离开门口。可重复打分和可跨场景复用的动作语义是两种要求。

[矢量图](src/02-diffusion.svg) · [式 1–3](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=4) · [图 4](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=7)

## 03　两条代价线的交点

![终点误差与噪声越界量相加](03-search.png)

A 到达目标，第二个输入却比阈值多了 1。两个输入平均，越界量为 0.5。B 离目标差 1，两次输入都在阈值内。蓝线的斜率由越界量给出，绿线只剩一份固定的终点误差。交点处两条路线都要付出 1。

试着把终点移到 3.5。两条路线离它一样远，此时任何正权重都会让 B 排在前面。故事版提供滑块，可以在不改动候选的前提下验证这个结论。

[矢量图](src/03-search.svg) · [式 5](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=5) · [式 6](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=6)

## 04　从实测位置接着走

![下层前向训练与逆动力学求解](04-control.png)

上半部从左往右读。训练时已知动作，损失放在下一状态。下半部先看中间一行，动作 1、0、1 刚好把位置从 0 带到 2。这个例子把动作求解拆成了多次后果预测和一次筛选。

右栏假设环境里有打滑。选中方案原本能到 2，实际只到 1.7，下一段到 4 就得走 2.3。更新的是下层起点，已选好的下一站在这一步保持不变。

[矢量图](src/04-control.svg) · [式 4](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=5) · [算法 2](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=19)

## 05　先分清两种百分数

![六组成功率、覆盖率与相对提升](05-results.png)

读左表时固定一列。同为未增强随机目标，GCBC 与 SL-WM 都有 21% 的试验成功，T 块的平均覆盖率却相差 4 个百分点。前者要求整项通过，后者只看物体重叠。一个方法即使经常推得差不多，也可能始终停错位置。

底部只对六项成功率等权取平均。将 ID-WM 的 96% 除以相应基线均值再减一，可以复算摘要的两个增幅。图中省略标准差，完整数据见原理导读第 8 节。

[矢量图](src/05-results.svg) · [表 1](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=8)

## 06　读热图要同时看横轴和纵轴

![跨步消融热图和近似等时对照](06-horizon.png)

从右上角的 6 沿总跨度近似不变的方向，依次找出 48、76、86 和橙框中的 96。五个格子的跨度只差一个模型步，成功率却差得很远。再横读最后一行，子目标数增加到 25 时只剩 38%。延长计划也会加重搜索负担。

右侧实验去掉了数据增强。时间来自单张 L40S 上的单目标测量，包含多步规划，不能据此推算实时控制频率。左右两栏只适合各自内部比较。

[矢量图](src/06-horizon.svg) · [表 4](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=20) · [表 6–8](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=21)

## 07　断开的最后一列

![三个固定目标间隔和独立随机抽样的成功率](07-vision.png)

在 25 步和 50 步之间，蓝线和橙线的高低顺序交换了。读到 75 步时，ID-WM 还有一半试验成功。横轴这里指验证轨迹中两帧的间隔，不保证机器人必须走这么多步。

最后一列刻意没有连线。起点与终点各自随机抽取，缺少原轨迹提供的已知间隔。即使 26% 在这一列最高，约四分之三的试验仍然失败。右下的路径效率读数另取自状态版迷宫，只计算成功轨迹。

[矢量图](src/07-vision.svg) · [表 3](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=10) · [表 5](../ID_WM_Hierarchical_World_Models_with_Implicit_Dynamics_arXiv_v1.pdf#page=21)

## 重绘

版式沿用 [H-JEPA 图册](../../324_H_JEPA_2026/illustrated/h-jepa-illustrated.md)。[绘图脚本](src/figures.py) 读取数值演示里的数据，调用[图形组件](src/lib.py) 输出 1600 × 900 的 SVG 和 3200 × 1800 的 PNG。在仓库根目录按需要选一条命令。

~~~bash
python3 -B papers/2026/349_ID_WM_2026/illustrated/src/figures.py --svg-only
python3 -B papers/2026/349_ID_WM_2026/illustrated/src/figures.py --preview
python3 -B papers/2026/349_ID_WM_2026/illustrated/src/figures.py --preview --wechat
~~~

仅导出 SVG 需要 Python 3。光栅化需要 Chrome 或 Chromium，字体优先使用 Noto Sans CJK SC。总览需要 Pillow，最后一条还需本机安装 wechat-article 技能的 make_cover.py 裁切封面。
