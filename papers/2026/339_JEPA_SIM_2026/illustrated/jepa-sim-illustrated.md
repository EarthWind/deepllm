# JEPA-SIM 八张图解

**如果你踩了刹车，模拟器却还在播放原来那段行车录像，下一秒该信谁？**

Linqi Yang、Shengyi Chen、Mantang Guo、Xiaozhi Chen，Zhuoyu Technology，2026 年 12 月。[论文 v1](https://arxiv.org/abs/2612.27831v1) · [本地 PDF](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf) · [原理导读](../339_JEPA_SIM_2026_原理.md) · [互动故事](../JEPA_SIM_2026_storytelling.html) · [数值练习](../../code/jepa_sim_minimal.py) · [全图总览](preview.png)

图册 00–04 跟着一帧观测从相机走到驾驶模型，再回到下一步输入。05–07 按参照物分开看结果。道路和特征格为程序绘制的示意图，数值取自论文，图下给出对应页码。

## 00　一次观测的两条路

![渲染和编码与直接预测特征的路径及耗时](00-cover.png)

先沿右上角的蓝线走。为得到 UniAD 能用的相机特征，SplatAD 先花 139 毫秒画出图像，再花 141 毫秒编码。绿线让一个预测器从历史特征、自车运动和场景布局直接到达同一个交接位置，用时 28 毫秒。

十倍加速说的是这段路。图底部另外三个数中，0.454 米来自公开数据的开环规划，60 个场景和六项领先来自内部闭环执行。它们回答不同的问题。

[矢量图](src/00-cover.svg) · [原文图 1](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=2) · [表 1](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=6)

## 01　从橙色箭头开始读

![控制器改变自车位姿并更新布局与运动，预测器历史和驾驶模型记忆分别更新](01-loop.png)

控制器执行了多少，下一次视角就跟着变多少。计划向前五米，车轮实际只走了三米，布局就该从三米处投影。启动时用真实图像，进入递推后不再定期拿新照片纠偏。

留意两条回线。绿线把预测写回预测器窗口，蓝线让驾驶系统更新自己的记忆。即使驾驶模型的权重一直没动，前几步的观察仍会影响这一步的判断。周车继续走记录的轨迹。

[矢量图](src/01-loop.svg) · [原文图 2、式 1–3](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=3)

## 02　绿色方框放在哪里

![三套系统中相机特征与鸟瞰图特征的接入位置及分块表](02-interface.png)

内部系统和 UniAD 把多相机特征交给原来的融合模块。OpenScene 的单帧规划器直接接收融合后的鸟瞰图特征。绿框往右移，预测器需要代替原模型完成的工作也跟着变。

右表以 UniAD 为例。把第一层从 116 行补到 120 行，每八行一块，恰好得到 15 行。宽度 200 除以 8 得 25 列。四层都得到 375 个词元，乘六路相机共 9,000 个。输出还原网格后把临时补的边裁掉。

[矢量图](src/02-interface.svg) · [原文图 S2、表 S3](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=16)

## 03　向右挪了半米，前车为什么还在同一列

![静止地面点的针孔相机投影，以及反向采样和加残差的数值例子](03-projection.png)

左侧只看前车接地点。起初它在右边两米、前方二十米。相机向右半米、向前五米，横向距离与深度的比值从 2/20 变成 1.5/15，正好相等。于是横坐标没变，纵坐标下移十像素。试试在[互动实验](../JEPA_SIM_2026_storytelling.html)里取消右移。

右边另做一道题。取值点落在 6 和 10 之间，靠近 6，插值得到 7。残差减 1 又回到 6。图像中的十像素位移并不直接给出特征层的采样位置，流场由预测器学习。

[矢量图](src/03-projection.svg) · [原文 §3.2](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=4) · [附录 A.3.1](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=16)

## 04　第五次调用，绿色历史消失了

![四格窗口由真实帧逐渐换成预测帧，训练目标保持真实](04-rollout.png)

用手遮住表格右侧的真值列。第一行四个绿色输入，每向下走一行就少一个。到第五行，预测器需要根据自己刚写下的四份记录继续推算。掀开手，右侧仍是从真实图像提取的答案。

第一轮一次算出四个位置的误差，取均值后算作一组。最后一个预测已经在这一组里评分，写回后不用再算一次。后续各步独立计分，跨调用截断梯度。

[矢量图](src/04-rollout.svg) · [原文图 3、式 4–7](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=4) · [表 S4](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=17)

## 05　把计划叠在计划上

![公开数据集的计划路点差距随生成长度变化](05-planning.png)

横轴从最后一次真实观测算起。四秒意味着已经连续预测八次。此时让同一套 UniAD 各看一次合成观测和真实观测，比较各自历史下给出的计划。对应路点平均相差 0.454 米。图中只连实测点，中间没有额外采样。

两条结论可以同时成立。绿色曲线一直低于另外两条，也一直向上走。右侧的 OpenScene 换了规划器，最长偏移为一秒半。两边都按日志移动自车。

[矢量图](src/05-planning.svg) · [原文表 1–2](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=6)

## 06　这次让车执行自己的决定

![内部闭环的七项执行误差和三种观测的时间开销](06-execution.png)

对照换成同一个模型在实车上走过的路线。七行里六个绿色数值落在最右列。横向误差却是中间的修复版更小，差距 1.4 厘米。基础版纵向误差缺失，不能把横杠读成零。

右图最长的一条里，单是扩散修复就占 4,210 毫秒。把这个版本和普通渲染版分开比较，才能解释两组加速倍数为何差得这么大。所有时长仍只覆盖观测生成。

[矢量图](src/06-execution.svg) · [原文表 3](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=7) · [图 5](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=8)

## 07　如果只测半秒，会选哪个模型

![递推训练和只用真实历史训练的误差差异，以及四个偏移的特征保真度](07-ablation.png)

只看第一列，纯教师强制训练还少了 1 毫米。滑到最后一列，递推微调的误差却从对照的 0.530 米降到 0.454 米。训练中接触自己的预测，优势在多次回填之后才看得清。

右表把驾驶模型暂时放在一边，直接对齐每个空间位置的特征。L1 增大，余弦相似度下降，说明数值与方向都在偏移。这组结果来自单独匹配的 30 个场景，无法用它估计每个路点会偏多少米。

[矢量图](src/07-ablation.svg) · [原文表 4](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=8) · [表 5](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=9) · [表 S6–S7](../JEPA_SIM_Render_Free_Closed_Loop_Driving_Simulation_arXiv_v1.pdf#page=22)

## 重新绘制

从仓库根目录执行。第一条输出 SVG，第二条用 Chrome 或 Chromium 渲染 3200×1800 PNG，再用 Pillow 拼接总览。原版使用 Noto Sans CJK SC。给第二条追加 --wechat 可调用本机 wechat-article 技能的 make_cover.py 生成两种封面。

~~~bash
python3 -B papers/2026/339_JEPA_SIM_2026/illustrated/src/figures.py --svg-only
python3 -B papers/2026/339_JEPA_SIM_2026/illustrated/src/figures.py --preview
~~~

[绘图源码](src/figures.py) · [系列绘图组件](src/lib.py) · [数值与曲线计算](../../code/jepa_sim_minimal.py)
