# On Layer Normalization in the Transformer Architecture — 图解

## 论文信息

- 论文：[arXiv:2002.04745v2](https://arxiv.org/abs/2002.04745v2)（ICML 2020） · 本地 PDF：[On_Layer_Normalization_in_the_Transformer_Architecture_arXiv_v2.pdf](../On_Layer_Normalization_in_the_Transformer_Architecture_arXiv_v2.pdf)
- 配套导读：[Pre-LN 分析原理导读](../98_Pre_LN_2020_原理.md) · 故事版：[Pre_LN_2020_storytelling.html](../Pre_LN_2020_storytelling.html) · 代码：[pre_ln_minimal.py](../../code/pre_ln_minimal.py)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 数值取自 arXiv v2。第 3 页的曲线按引理 2 和定理 1 的公式画出，是理论曲线；第 4 页右图是本仓库代码的实际输出，不是论文数据；第 6 页的学习率曲线按原文设置计算
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：Post-LN 把 LayerNorm 放在残差相加之后，初始化时输出层附近的梯度大，所以离不开 warm-up；Pre-LN 把 LN 放进残差分支，梯度被额外除以 √L，可以去掉 warm-up。封面右侧是全文的因果链：LN 的位置 → 最后一个 LN 的输入尺度 → 穿过 LN 后的梯度尺度 → 学习率调度。橙色的第 3 环是起作用的那一步：LayerNorm 会把梯度除以它输入的尺度。

## 第 1 页：两种结构

![Post-LN 与 Pre-LN](01-post-vs-pre.png)

**讲解**：左边 Post-LN 的两个 LayerNorm（橙色）挡在主干上，每个子层的输出都要先加回残差、再过 LN。中间 Pre-LN 的 LN 在分支里，蓝色主干是一条从 x_l 直通 x_{l+1} 的恒等路径，所以所有层之后要补一个 Final LayerNorm。右表列出两者的五处不同，后三行（隐状态尺度、最后一层梯度、warm-up）就是论文要论证的内容。底部提醒：Pre-LN 在本文之前已经被使用，本文的贡献是解释。

## 第 2 页：实验一，Post-LN 离不开 warm-up

![warm-up 实验](02-warmup-experiment.png)

**讲解**：IWSLT14 德译英上，Post-LN 用 Adam 不做 warm-up，BLEU 最高只有 8.45；做 4000 步 warm-up 能到约 34。warm-up 步数还很敏感：同样 lr_max = 1e-3，只做 500 步 BLEU 只有 2.77。右侧的 SGD 实验是反驳“warm-up 只是为了 Adam”的关键：SGD 没有自适应学习率，不做 warm-up 时 15 个 epoch 后 BLEU 也只略高于 0。

## 第 3 页：理论，三个引理串成定理 1

![梯度理论](03-gradient-theory.png)

**讲解**：上排四个框是证明的骨架。引理 1：ReLU 把高斯向量的能量砍掉一半。引理 2：Post-LN 进入最后一个 LN 的向量范数平方恒为 1.5d，Pre-LN 的则随层号线性增长（左下图的蓝色带）。引理 3：LN 的 Jacobian 谱范数是 √d/‖x‖，输入越大，穿过它的梯度越小。合起来就是定理 1：Post-LN 最后一层梯度与层数无关，Pre-LN 的按 1/√L 下降（右下图）。

## 第 4 页：验证，实测与代码复现

![梯度实测](04-gradient-measurement.png)

**讲解**：左栏是原文 §3.4 在真实 IWSLT 模型上的测量：Post-LN 最后一层 W² 的梯度在 6-6 到 14-14 层的模型里始终约 1.6，Pre-LN 随层数下降；warm-up 之后 Post-LN 各层梯度都变得很小。右图是本仓库零依赖代码在论文简化设定下的实际输出：Post-LN 稳定在 3.5 左右，Pre-LN 从 2.13 降到 1.05，乘以 √L 后基本恒定。绝对值与原文不同，因为模型尺寸、损失和测量方式都不一样，比较的是随 L 的趋势。底部注明了没复现的部分：图 3(a)(b) 的逐层趋势。

## 第 5 页：实验三，去掉 warm-up 的 Pre-LN

![实验结果](05-results.png)

**讲解**：翻译任务上，Pre-LN 不做 warm-up，最终效果与 Post-LN 持平（BLEU 约 34），但第 9 个 epoch 就达到 Post-LN 第 15 个 epoch 的水平。RAdam 对照说明改 LN 位置的影响大于换优化器。BERT 预训练上，验证 loss 达到 1.69 时 Pre-LN 约用 500k 步、Post-LN 约 700k 步，提速约 40%；这个差距远大于 warm-up 本身的 1 万步，说明 Pre-LN 能承受更大的学习率（3e-4 对 1e-4），而 Post-LN 用 3e-4 会发散。原文这段的步数写反了，图中按上下文更正。

## 第 6 页：机制，warm-up 在防什么

![warm-up 机制](06-warmup-mechanism.png)

**讲解**：左图是两种调度：Post-LN 前 4000 步线性升温，再按 1/√t 衰减；Pre-LN 第 1 步就是 lr_max。右侧是原文的解释链：初始化时 Post-LN 输出层附近梯度大 → 直接用大学习率，更新幅度（约等于学习率 × 梯度）一开始就过大 → warm-up 先用小步长走一段，等梯度被训练压小 → Pre-LN 的梯度本来就小，不需要这一段。底部注明这是原文的假设，只有初始化时刻的理论支持。

## 第 7 页：归一化位置的演化

![归一化位置的演化](07-norm-lineage.png)

**讲解**：时间线上灰色是 Post-LN 路线（Transformer、BERT、Admin、DeepNet），蓝色是 Pre-Norm 路线（tensor2tensor、GPT-2、RMSNorm、Sandwich-LN、LLaMA、Gemma 2 / OLMo 2），橙色是本文。下方四张卡片是常见的四种放置方式：Post-LN、Pre-LN、Sandwich（子层前后都加）和 DeepNorm（放大残差后再 LN）。今天主流 LLM 的默认选择是 Pre-Norm + RMSNorm，近两年又有模型在子层输出端再加一次归一化，以进一步控制数值尺度。
