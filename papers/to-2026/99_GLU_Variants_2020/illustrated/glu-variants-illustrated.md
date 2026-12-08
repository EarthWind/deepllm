# GLU Variants Improve Transformer — 图解

## 论文信息

- 论文：[arXiv:2002.05202v1](https://arxiv.org/abs/2002.05202v1) · 本地 PDF：[GLU_Variants_Improve_Transformer_arXiv_v1.pdf](../GLU_Variants_Improve_Transformer_arXiv_v1.pdf)
- 配套导读：[GLU Variants 原理导读](../99_GLU_Variants_2020_原理.md) · 故事版：[GLU_Variants_2020_storytelling.html](../GLU_Variants_2020_storytelling.html) · 最小代码：[glu_variants_minimal.py](../../code/glu_variants_minimal.py)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 门控（第二条线性路 V、逐元素乘 ⊗、所有门控变体），橙 = 激活函数的选择（只换激活的 GELU / Swish、门路上的函数曲线），灰 = ReLU 基线与 T5 原文等对照，黑 = 中性流程与文字
- 数值取自 arXiv v1 表 1–4；第 2 页的响应面和玩具实验、第 5 页的 Δ 与 σ 倍数、第 3 页的 LLaMA 取整由配套代码算出，不是论文原文；第 7 页论文之后的采用情况是背景知识
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：把 Transformer FFN 的第一层拆成两条线性路，一路过激活当“门”，一路不过激活当“值”，两路逐元素相乘再投影回去；在参数和计算量都不变的前提下，T5-base 的预训练困惑度从 1.677 降到 1.633，SwiGLU 就出自这里。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：左边是统一模板：FFN(x) = (act(xW) ⊗ xV)·W₂。橙色的 ① 是“激活选哪个”，蓝色的 ② 是“要不要第二条路做门控”。右边的表把论文比较的 8 个 FFN 放进这个模板：上面 3 个只有 ①（两个矩阵，d_ff = 3072），下面 5 个两者都有（三个矩阵，d_ff = 2048）。底部是实验平台：T5-base、C4 span corruption、52 万步、不用 dropout。

## 第 2 页：门控在做什么

![门控机制](02-gating-mechanism.png)

**讲解**：论文没有解释为什么门控有效，这一页是帮助理解的示意。输入取二维，画一个隐单元的输出：ReLU 单元是一个半平面上的斜坡，只看一个方向的投影；Bilinear 单元是两个投影相乘，得到马鞍面，一个单元就有二次交互；SwiGLU 在此基础上让门路接近 0 时把整个单元关掉。右边是配套代码的玩具实验：等参数（30 个）拟合 y = x₀·x₁，ReLU 的测试误差 0.073，门控几乎为 0。这只说明表达方式不同，不代表语言模型上的结论。

## 第 3 页：等参数，d_ff 乘 2/3

![等参数](03-param-matching.png)

**讲解**：门控 FFN 有三个矩阵，若 d_ff 不变就多 50% 参数，对比就不公平。论文把 d_ff 从 3072 缩到 2048：2×768×3072 = 3×768×2048 = 4,718,592，参数和每 token 的乘加次数都相等。后来 LLaMA 沿用这个比例，d_ff ≈ (2/3)·4d 再向上取整到 256 的倍数，7B/13B/65B 的 11008/13824/22016 都能复现。底部提醒：FLOPs 相等不等于零开销，中间激活多一份，论文也没报告墙钟时间。

## 第 4 页：五种门、三种激活

![变体一览](04-variant-family.png)

**讲解**：上排是只换激活的单路 FFN，下排是五个门控变体门路上用的函数：sigmoid（原始 GLU）、恒等（Bilinear）、ReLU、GELU、Swish。每格下方是 52 万步的困惑度。两个规律：只换激活几乎不动（1.677 / 1.679 / 1.683），加了门全部变好；门路函数里 sigmoid 最弱，GELU / Swish 最好，连没有非线性的 Bilinear 都比 ReLU 好 0.029。

## 第 5 页：表 1，预训练困惑度

![困惑度](05-perplexity-results.png)

**讲解**：左边是完整训练（524,288 步）的结果，右边是 65,536 步、4 次运行的均值和标准差。两张图排序几乎一致：门控变体都在 ReLU 左边，GELU、Swish 和 ReLU 挤在一起。65K 步时 GEGLU 比 ReLU 低 0.055，约 11 个标准差（σ 取 GEGLU 与 ReLU 中较大的 0.005），差距远大于运行间噪声。完整训练时 GEGLU 的困惑度是 ReLU 的 0.957 倍。

## 第 6 页：表 2–4，下游任务

![下游任务](06-downstream-results.png)

**讲解**：三个面板分别是 GLUE 平均、SuperGLUE 平均、SQuAD v1.1 F1。浅灰带是 ReLU ± T5 原文报告的标准差，用来估噪声。门控变体在三项上大多领先，SuperGLUE 最清楚（SwiGLU +1.80，约 4σ），SQuAD 最弱（+0.31，约 1.4σ）。注意：每项只微调一次，没有一个变体三项都第一；虚线框的 T5 原文更低，作者归因于原文预训练时用了 dropout。

## 第 7 页：来龙去脉

![来龙去脉](07-lineage.png)

**讲解**：GLU（2016）和 Swish（2017）都不是本文发明的，本文的贡献是在 T5 平台上把 GLU 族放进 FFN、做了干净的等参数对照。之后 T5.1.1 / mT5 换成 GEGLU，Narang 等（2021）发现它是少数能跨代码库迁移的改动，PaLM、LLaMA 用了 SwiGLU，后来的 Gemma、Mistral、Qwen、DeepSeek 都是门控 FFN。现代 decoder 的常见组合是 Pre-Norm + RMSNorm、RoPE、SwiGLU。论文最后一句把成功归功于“divine benevolence”：没有理论，只有对照实验。

## 总结：3 个核心要点

1. **收益来自门控，不来自激活**：只换激活（GELU、Swish）困惑度几乎不变；加了第二条线性路做逐元素乘法后，五个变体全部优于 ReLU，连没有激活的 Bilinear 也是。
2. **公平比较靠 2/3**：三个矩阵时把 d_ff 缩到原来的 2/3，参数和 FLOPs 与基线完全相等；LLaMA 的 (2/3)·4d 就是这个约定的延续。
3. **证据是实验，不是理论**：预训练困惑度的差距远大于运行噪声，下游任务方向一致但只跑了一次；GEGLU 与 SwiGLU 在本文里难分高下，SwiGLU 的流行更多来自后来大模型的选择。
