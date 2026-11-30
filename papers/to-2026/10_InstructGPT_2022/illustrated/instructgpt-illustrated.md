# Training language models to follow instructions with human feedback — 图解

## 论文信息

- 论文：[arXiv:2203.02155](https://arxiv.org/abs/2203.02155) · 本地 PDF：[Training_Language_Models_to_Follow_Instructions_with_Human_Feedback.pdf](../Training_Language_Models_to_Follow_Instructions_with_Human_Feedback.pdf)
- 配套导读：[InstructGPT 原理导读](../10_InstructGPT_2022_原理.md)
- 风格：paper-figure（16:9，3200×1800），与 [GPT-3 图解](../../05_GPT3_2020/illustrated/gpt3-illustrated.md)一致
- 页数：7（封面 + 6 页）
- 颜色（整组统一）：**蓝 = 策略模型**（SFT / PPO / PPO-ptx，即 InstructGPT 这条线的语言模型与它的结果）；**橙 = 人类反馈**（示范、排序，以及由排序训练出来的奖励模型）；**灰 = prompt、预训练数据、baseline（GPT-3、FLAN、T0）**
- 数值取自原文正文、Table 1–14 与 Appendix A–E；第 05 页的曲线和 SFT 幻觉率是从 Figure 1、Figure 4 **读图得到的近似值**；第 03 页的奖励分数是**示意**
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：模型变大不会自动变得听话。论文让约 40 位标注员写示范、给回答排序，训练出奖励模型，再用 PPO 微调 GPT-3。右侧是 Figure 8 的例子：问“代码里的列表 C 有什么用”，GPT-3 把问题续写成了一道选择题，InstructGPT 直接解释（仍不完全正确）。底部 4 张数字卡：175B 对 175B GPT-3 的偏好率 85 ± 3%；1.3B 的输出比 175B GPT-3 更受偏好；闭域幻觉率从 41% 降到 21%；PPO-ptx 训练 60 PF-days，GPT-3 预训练 3,640 PF-days。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：三步都不改网络结构。第一步，标注员写示范，微调 GPT-3 得到 SFT 模型；第二步，同一条 prompt 采样 4–9 个回答，标注员排序，训练一个 6B 奖励模型；第三步，策略模型自己写回答，由奖励模型打分，用 PPO 更新。容易混淆的是：作为 baseline 的 SFT 训练 16 epochs，而 PPO 的起点和 KL 参照是另一份训练 2 epochs、混入 10% 预训练数据的 SFT（Appendix C.3）。

## 第 2 页：数据与标注员

![数据与标注员](02-data-and-labelers.png)

**讲解**：左上是 Table 6 的三份数据：SFT 12,725 条、RM 33,207 条、PPO 31,144 条 prompt，SFT 以标注员自己写的为主，后两份以真实用户为主。右上是 Table 1：生成加头脑风暴约占 57%，分类加问答只有约 18%。下排：prompt 的来源和清洗、标注员筛选与一致率（72.6% / 77.3%），以及一个重要设定：**收集训练数据时“有用”优先，最终评测时“真实、无害”优先**。

## 第 3 页：奖励模型

![奖励模型](03-reward-model.png)

**讲解**：K 个回答的一次排序可以拆成 K(K−1)/2 个两两比较。损失函数（Eq. 1）只约束分差：分差 1 对应 73.1% 的偏好概率。关键技巧是把同一条 prompt 的全部比较当作一个 batch 元素，每个回答只前向一次；打散训练会在一个 epoch 内过拟合。右下：奖励模型预测训练组标注员偏好的准确率 72.4%，预测没见过的标注员组 69.6%，而人与人的一致率是 72.6%。

## 第 4 页：PPO-ptx

![PPO-ptx](04-ppo-ptx.png)

**讲解**：目标函数（Eq. 2）是三股力：奖励模型的分数、对 SFT 的 KL 惩罚（β = 0.02）、预训练文本的似然（γ = 27.8）。中间画出一次更新里的四个角色：策略和价值模型更新，奖励模型和参照 SFT 冻结。右侧是 1.3B 的消融：KL 系数加到 2.0 也恢复不了 SQuADv2 和 DROP，混入预训练梯度可以。左下取自 Table 14：175B few-shot SQuADv2 从 GPT-3 的 69.75 掉到 PPO 的 51.95，PPO-ptx 回到 69.93；DROP 和法译英仍略低。

## 第 5 页：关键结果

![关键结果](05-key-results.png)

**讲解**：左边按 Figure 1 重画，横轴模型规模，纵轴对 175B SFT 的胜率；1.3B PPO-ptx（约 0.53）高于 175B GPT-3（约 0.24）。右边是正文数字。下排是没变好或变差的部分：Figure 4 中幻觉率最低的是 SFT；Winogender 和 CrowS-Pairs 上偏见没有改善；被要求尽量冒犯时，175B PPO-ptx 的毒性 0.400 高于 GPT-3 的 0.285；1.3B PPO-ptx 的 TruthfulQA 略差于同规模 GPT-3。

## 第 6 页：局限与影响

![局限与影响](06-limits-and-impact.png)

**讲解**：左栏是 Section 5.2 的四层影响：标注员、研究者、OpenAI 的客户、候补名单。中栏是 Section 4.3 的失败例子：顺着假前提走、过度含糊、多约束变差，以及有害请求也照做。作者认为“含糊”来自标注规范奖励了承认不确定。右栏是从 2017 年 RLHF 到 InstructGPT 的路线，以及论文列出的开放问题。

## 总结：3 个核心要点

1. **目标错位，不只是能力不足**：预训练学的是“网页接下来写什么”，用户要的是“照我说的做”；人类反馈补的是后者。
2. **示范 → 排序 → 强化学习**：排序比打分容易，奖励模型把人的偏好变成可反复调用的分数；KL 惩罚和预训练梯度防止模型钻空子和丢能力。
3. **对齐是“对齐到某些人”**：1.3B 胜过 175B 只在这批标注员、这份规范和 API prompt 分布下成立；模型仍会编造、含糊，也会照做有害指令。
