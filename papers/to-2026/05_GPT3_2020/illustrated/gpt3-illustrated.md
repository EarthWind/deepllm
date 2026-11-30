# Language Models are Few-Shot Learners — 图解

## 论文信息

- 论文：[arXiv:2005.14165](https://arxiv.org/abs/2005.14165) · 本地 PDF：[Language_Models_are_Few-Shot_Learners.pdf](../Language_Models_are_Few-Shot_Learners.pdf)
- 配套导读：[GPT-3 原理导读](../05_GPT3_2020_原理.md)
- 风格：paper-figure（16:9，3200×1800），与 [GPT-2 图解](../../03_GPT2_2019/illustrated/gpt2-illustrated.md)一致
- 页数：7（封面 + 6 页）
- 颜色（整组统一）：**蓝 = 语言模型 GPT-3**（模型本体、它的预测和结果）；**橙 = 写进输入的任务描述与示例**（in-context 的部分，如 `Translate English to French:`、`sea otter => loutre de mer`）；**灰 = 数据、要回答的问题、baseline / 微调 SOTA**。第 03 页用三种深浅的蓝区分 zero / one / few-shot（都是 GPT-3 的结果）。线型：蓝色虚线框 = GPT-3 生成的内容
- 数值均取自原文 Table 2.1–3.11、Section 4–6 与 Appendix A–D；第 03 页左下角的曲线是按 Figure 1.2 形状画的**示意**，不是原始数值
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：GPT-3 在 3000 亿 token 上训练一个 1750 亿参数的语言模型，不更新任何参数，只在输入里放任务描述和几个示例，模型就能照着做。右侧是 Figure 2.1 的英译法例子：一行任务描述、K 行示例（橙色）、最后一行要回答的问题（灰色），送进参数冻结的 GPT-3，生成 `fromage`。下方三张小卡说明 zero / one / few-shot 只差“给几个例子”。底部 4 张数字卡：175B 参数（GPT-2 为 1.5B）；TriviaQA few-shot 71.2%（微调的闭卷 T5-11B+SSM 为 60.5%）；LAMBADA few-shot 86.4%（此前 SOTA 68.0%）；人分辨 GPT-3 新闻的准确率 52%（随机 50%）。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：上半部分是 Figure 1.1 的两层循环。外循环是预训练：在海量文本上用 SGD 更新参数，只做一次；内循环发生在一次前向计算里：一条文本中常常重复出现同一个小任务（算术、纠错、翻译），模型为了预测后文，学会了在上下文里认出并执行它。论文把内循环叫做 in-context learning。左下是 Section 2 的四种用法，按“用多少任务数据”排列：微调要数千到数十万条标注并更新参数；few / one / zero-shot 不更新参数，只差输入里放几个示例。右下是评测细节：示例从训练集随机抽取，K 在开发集上选，选择题比较各选项的似然，生成题用 beam search。

## 第 2 页：模型与数据

![模型与数据](02-model-and-data.png)

**讲解**：左边是 Table 2.1 的 8 种规模，从 125M 到 175B 跨了 3 个数量级（对数刻度）；175B 有 96 层、d_model = 12,288、batch 为 320 万 token。架构沿用 GPT-2，只是层间交替使用稠密注意力和局部带状稀疏注意力，上下文加到 2048。右上是 Table 2.2 的数据配比：过滤后的 Common Crawl 占 4100 亿 token，但采样占比只有 60%；WebText2、Books1、Wikipedia 被读了 2–3 遍，Common Crawl 和 Books2 一遍都没读完。右下是 Appendix A 的清洗流程：用逻辑回归分类器给网页打分（正例是 WebText 等高质量语料），按 `np.random.pareto(9) > 1 − score` 重采样，再用 MinHashLSH 模糊去重，最终得到 570GB、约 4000 亿 token。175B 的训练算力约 3,640 PF-days（Table D.1）。

## 第 3 页：上下文学习

![上下文学习](03-in-context-learning.png)

**讲解**：两组任务都是作者自己造的，训练数据里几乎不可能原样出现。左上 Table 3.10：五个拼字任务，zero-shot 几乎全部失败（去插入符号 8.26%），给 100 个示例后升到 67.2%，说明能力来自上下文；倒写单词所有设置都不到 1%。右上 Table 3.9：两位数加法 few-shot 100%、三位数减法 94.2%，四五位数明显下降，两位数乘法 29.2%。作者在训练集里搜了 2000 道三位数加法，只找到 17 道（0.8%），错题也常是“忘了进位”。左下按 Figure 1.2 画示意：175B 的曲线随示例数快速上升，13B 和 1.3B 几乎平着走。

## 第 4 页：关键结果

![关键结果](04-key-results.png)

**讲解**：每行一个任务，蓝点是 GPT-3 175B few-shot，灰圈是论文表中的微调 SOTA，统一画在 0–100 的尺子上。左栏是强项：LAMBADA 超过 SOTA 18 个点；TriviaQA 71.2% 超过检索加微调的 RAG（68.0%）；PIQA 超过 SOTA 但标了星号（可能有污染）；COPA、ReCoRD、CoQA 接近 SOTA。右栏是弱项：WiC 49.4% 接近随机；RTE 只和微调的 BERT-Large 相当；QuAC、RACE-h、ARC-Challenge 差距很大；英译罗马尼亚语明显落后。底部左边是 SuperGLUE 总分 71.8，略高于微调的 BERT-Large（69.0），远低于 SOTA（89.0）；右边总结弱项的共同点：比较两段文字、读长文答短答案，作者认为单向结构是原因之一。

## 第 5 页：以假乱真的新闻与数据污染

![新闻与污染](05-news-and-contamination.png)

**讲解**：左边是 Table 3.11：给出真实新闻的标题和副标题，让不同大小的模型写正文，再请约 80 位美国受试者判断真假。故意做差的对照模型能被认出 86%，175B 只剩 52%，接近抛硬币；约 500 词的长文结果同样是 52%（Table 3.12）。右边是 Section 4 的污染分析：训练前本想删掉与所有测试集的 13-gram 重叠，但代码有 bug 只删了一部分，重训太贵，于是为每个测试集构造“干净子集”对比分数。PIQA 和 Winograd 标了星号，维基类语言建模和 CBT 直接不报告；大多数测试集即使重叠率高，干净子集的分数也几乎不变。

## 第 6 页：局限与影响

![局限与影响](06-limits-and-impact.png)

**讲解**：左栏是作者在 Section 5 自己列出的局限：长文本会重复和自相矛盾、常识物理仍差、比较类任务接近随机、预训练目标对每个 token 一视同仁且没有现实世界经验、预训练太费数据、说不清 few-shot 是“学会”还是“认出”、推理太贵。中栏是 Section 6：388 个职业中 83% 更可能接男性词，加上 competent 后偏向更强（−2.14）；种族和宗教也有刻板联想；滥用风险和训练能耗。右栏是从 GPT-1 到 GPT-3 的路线：同样的解码器架构，模型越来越大，任务定制越来越少；虚线框是论文自己指出的下一步，其中“从人类那里学目标”和“用强化学习微调”后来成了 InstructGPT 的 RLHF。

## 总结：3 个核心要点

1. **示例也是输入**：zero / one / few-shot 用的是同一个模型、同一组参数，区别只在输入里放了几个例子；“学习”发生在一次前向计算里，论文叫它 in-context learning。
2. **规模让上下文学习变强**：小模型几乎不会用示例，175B 的 few-shot 优势明显，SuperGLUE 每个任务不到 8 个示例就超过微调的 BERT-Large。
3. **强弱都很鲜明**：问答、补全、常识推理接近或超过微调 SOTA；比较两句话、长文阅读理解仍接近随机。作者同时报告了数据污染、偏见和滥用风险，并指出下一步要从人类反馈中学习。
