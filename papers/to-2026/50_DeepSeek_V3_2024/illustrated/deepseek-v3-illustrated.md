# DeepSeek-V3 Technical Report — 图解

## 论文信息

- 论文：[arXiv:2412.19437v2](https://arxiv.org/abs/2412.19437v2)（2024-12-27 首发，v2 为 2025-02-18）· 本地 PDF：[DeepSeek-V3_Technical_Report_arXiv_v2.pdf](../DeepSeek-V3_Technical_Report_arXiv_v2.pdf)
- 配套导读：[DeepSeek-V3 原理导读](../50_DeepSeek_V3_2024_原理.md) · 故事版：[DeepSeek_V3_2024_storytelling.html](../DeepSeek_V3_2024_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = 架构 / 算法侧（MLA、DeepSeekMoE、无辅助损失路由、MTP），橙 = 系统 / 训练效率侧（FP8、DualPipe、跨节点 all-to-all、成本、部署），灰 = 对照基线与继承自 DeepSeek-V2 的部分，黑 = DeepSeek-V3 整体与中性流程
- 数值取自 arXiv v2。标注“自己算”的数字是按论文数据计算的，不是论文原文结论，包括：MLA 缓存约为 MHA 的 1.8%、按公开 config 重建的 656.5B / 37.6B 参数账、K_r/M = 2、成本占比 95.6% / 4.3% / 0.2%、第 3 页示意路由的门控值、表 4 中 HumanEval +9.2。第 3 页左侧的路由数值和右下的专家负载色块、第 2 页被选中专家的位置都是示意，不是论文数据；第 6 页时间线的块宽也是示意。本组没有从曲线图上读数
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：DeepSeek-V3 沿用 V2 的 MLA + DeepSeekMoE，把模型放大到 671B 总参数、每 token 激活 37B。右侧是论文自述的四处新设计：两项在算法侧（无辅助损失的负载均衡、MTP），两项在系统侧（FP8 混合精度训练、DualPipe + 跨节点 all-to-all）。底部四个数字依次是规模、预训练 token 数、正式训练消耗的 H800 GPU 小时，以及按每 GPU 小时 2 美元折算的金额。这个金额不包含此前的研究与消融实验。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：上排把 V3 拆成两部分：灰色的 MLA 和 DeepSeekMoE 继承自 V2，四张彩色卡片是新增设计，各自对应后面一页。路由上还有三处小改动：affinity 从 softmax 改成 sigmoid，设备受限路由改成节点受限路由（≤ 4 个节点），训练和推理都不丢 token。中排是训练流程。预训练用 14.8T token、序列长 4K；之后用 YaRN 分两阶段扩展上下文（32K、128K），每阶段 1000 步。SFT 用 1.5M 条数据，其中推理数据由内部 DeepSeek-R1 生成，再经专家模型和拒绝采样控制长度与格式。RL 用 GRPO，奖励来自规则 RM 和模型 RM。下排是表 1：预训练 2664K、上下文扩展 119K、后训练 5K，合计 2788K H800 GPU 小时，即 557.6 万美元。每 1T token 只需 180K GPU 小时，相当于 2048 张卡跑 3.7 天。

## 第 2 页：架构（MLA + DeepSeekMoE）

![架构](02-mla-moe-architecture.png)

**讲解**：左栏：61 层 Transformer，hidden 7168；前 3 层用 dense FFN，其余 58 层换成 MoE。中栏按论文图 2 画出 MLA：h_t 先压成 512 维的 KV latent c^KV，再由它上投影出 128 个头的 k^C 和 v^C；位置信息走一条单独的 64 维 RoPE key k^R，所有头共享。推理时每层每个 token 只缓存 c^KV 和 k^R，共 576 个数。标准 MHA 要缓存 2 × 128 × 128 = 32768 个数，MLA 约为它的 1.8%（自己算）。Query 也压成 1536 维，作用是减少训练激活。右栏是 DeepSeekMoE：每层 1 个共享专家，所有 token 都经过；另有 256 个路由专家（中间维度 2048），平均放在 8 个节点上，每个 token 先挑最多 4 个节点，再从中选 8 个专家。门控值只在选中的 8 个 sigmoid affinity 之间归一化。底部参数账按公开 config 自己算，引自配套导读，与论文的 671B / 37B 吻合。

## 第 3 页：无辅助损失的负载均衡

![无辅助损失路由](03-aux-loss-free-routing.png)

**讲解**：关键是把“选谁”和“给多大权重”分开。每个专家有一个 bias b_i，只加在 affinity 上用来取 Top-K；乘到专家输出上的门控仍由原始 s_{i,t} 归一化得到。左侧示意中，E1 的原始分数最高，但它近来过载、bias 被压低，所以这次被 E4 挤掉。bias 不靠梯度学：每个训练步结束时统计整个 batch 的负载，过载的专家减 γ，欠载的加 γ。前 14.3T token 取 γ = 0.001，最后 500B 取 0。另外保留一个 α = 0.0001 的序列级平衡损失，只用来防止单条序列内极端失衡，所以“无辅助损失”并不是字面上的零。右侧是证据。表 5 中，无辅助损失在大多数基准上更好，但大模型 MMLU、小模型 MBPP 例外。§4.5.3 说明优势来自 batch 级均衡比序列级更宽松：1B 模型上，序列级辅助损失的验证 loss 为 2.258，无辅助损失和 batch 级辅助损失都是 2.253；3B 模型上分别是 2.085、2.080、2.080。图 9 显示无辅助损失模型的专家按领域分工更明显（页面上的色块只是示意）。

## 第 4 页：多 token 预测（MTP）

![MTP](04-multi-token-prediction.png)

**讲解**：按论文图 3 重画，取 V3 实际用的 D = 1。主模型照常预测下一个 token。MTP 模块把主模型最后一层的表示 h^0_i 和下一个 token 的 embedding 各做一次 RMSNorm，拼接后经投影 M_1 和一个 Transformer block，再用共享的输出头预测再下一个 token。embedding 和输出头都与主模型共享。和 Gloeckle 等的并行独立输出头不同，V3 的模块是串行的，每个预测深度都保留完整的因果链。MTP 损失权重 λ 在前 10T token 取 0.3，后 4.8T 取 0.1。推理时可以直接丢掉 MTP 模块；也可以拿来做投机解码，论文报告第 2 个 token 的接受率在 85%–90%，解码 TPS 达到 1.8 倍。表 4 的消融中，推理成本完全相同，多数指标有提升，代码和数学最明显；小模型 BPB 持平，大模型 MMLU 略降。

## 第 5 页：FP8 混合精度训练

![FP8 训练](05-fp8-training.png)

**讲解**：左栏按图 6 简化：Linear 的三个 GEMM（Fprop、Dgrad、Wgrad）都用 FP8 输入、FP32 累加，理论上计算速度是 BF16 的 2 倍。这个 2 倍只指 GEMM 本身，不等于端到端训练快 2 倍。Embedding、输出头、MoE 门控、归一化、注意力算子仍保持 BF16 / FP32。中栏是细粒度量化：激活按 1×128 tile、权重按 128×128 block 各配一个 scale，在线按当前最大绝对值计算，离群值只影响自己那一小块。正因为分块缩放，全部张量都能用精度更高的 E4M3。附录 B.2 的实验表明，若激活梯度也按 block 量化，16B 模型训练约 300B token 时会发散。右栏针对 H800 Tensor Core 累加只保留约 14 位的问题：每累加 N_C = 128 个元素（4 个 WGMMA），就把部分和拷到 CUDA Core 的 FP32 寄存器里累加，并顺带乘上 scale。下排是存储与通信：激活按 FP8 缓存（注意力后那个 Linear 的输入用定制 E5M6），AdamW 的一、二阶矩用 BF16，主权重和梯度用 FP32；dispatch 前把激活量化成 FP8，combine 保留 BF16。在约 16B 和约 230B 两个规模上，相对 BF16 的 loss 相对误差始终低于 0.25%。

## 第 6 页：DualPipe 与跨节点通信

![DualPipe](06-dualpipe-communication.png)

**讲解**：训练集群有 2048 张 H800，并行方式为 16 路 PP、跨 8 节点的 64 路 EP 和 ZeRO-1 DP，没有用 TP。跨节点专家并行让计算与通信之比接近 1 : 1，因此必须把通信藏起来。中上按图 4 重画：每个 chunk 拆成 attention、dispatch、MLP、combine 四段，反向再拆成对输入和对权重两部分；一对前向与反向 chunk 交错执行，all-to-all 和 PP 通信都能被完全隐藏。完整调度从流水线两端同时送入 micro-batch。表 2 显示 DualPipe 的气泡为 (PP/2 − 1)(F&B + B − 3W)，代价是参数存 2 份、峰值激活多 1/PP。由于 EP 很大，参数多存一份对显存影响不明显。通信内核先经 IB 把 token 发到目标节点上同一槽位的 GPU，再经 NVLink 转发到专家所在的 GPU，每个 token 最多去 4 个节点。按每节点平均 3.2 个专家计，同样的通信成本下最多可选 13 个专家。整个通信只占 132 个 SM 中的 20 个。右侧是推理部署：prefill 的最小单元为 4 节点 32 卡，decode 为 40 节点 320 卡，并用冗余专家保持负载均衡。

## 第 7 页：结果与成本

![结果与成本](07-results-cost.png)

**讲解**：左栏是表 3 节选。V3-Base 在大多数基准上超过 V2-Base、Qwen2.5 72B Base 和 LLaMA-3.1 405B Base，数学和代码优势最大，CMMLU 不如 Qwen2.5 72B；它的激活参数只有 LLaMA-3.1 405B 的约 1/11。中栏是表 6 节选加表 7 的 Arena-Hard，所有模型输出上限为 8K token。V3 在 MATH-500（90.2）、AIME 2024（39.2）、Codeforces 百分位（51.6）、LiveCodeBench 上领先 GPT-4o-0513 和 Claude-3.5-Sonnet-1022；MMLU-Pro（75.9）和 GPQA-Diamond（59.1）仅次于 Claude；SWE-bench Verified（42.0）落后 Claude 的 50.8；英文 SimpleQA 落后，中文 C-SimpleQA 反超。右栏是成本与局限。2.788M GPU 小时中预训练占约 95.6%（自己算），这笔账只算正式训练。整个训练没有出现不可恢复的 loss spike，也没有回滚。表 9 提示，R1 蒸馏在提分的同时也拉长了输出：MATH-500 从 74.6 升到 83.2，平均长度从 769 增至 1510 token。论文自述两条局限：推荐部署单元偏大，端到端生成速度仍有提升空间。

## 总结：3 个核心要点

1. **V2 的骨架不变，改进集中在路由和训练目标**：MLA 让每层每 token 只缓存 576 个数，DeepSeekMoE 把 671B 参数压到每 token 只激活 37B。新增的 bias 只决定选哪些专家、不进门控权重，替代了大权重的辅助损失；MTP 让每个位置多学一个未来 token，推理时可以丢掉，也可以拿来做投机解码。
2. **系统与算法一起设计**：FP8 靠 1×128 / 128×128 细粒度缩放和每 128 个元素提升一次的 FP32 累加，相对 BF16 误差保持在 0.25% 以内；DualPipe 把前向、反向 chunk 成对重叠，配合节点受限路由和只占 20 个 SM 的 all-to-all 内核，把计算与通信 1 : 1 时的通信开销藏进计算里，训练不需要 TP。
3. **成本数字要带着口径读**：14.8T token、2.788M H800 GPU 小时、约 557.6 万美元，只覆盖正式训练，不包括前期研究和消融；换来的是开源最强的 Base 模型，以及在数学、算法编程上领先 GPT-4o / Claude-3.5-Sonnet 的 Chat 模型。
