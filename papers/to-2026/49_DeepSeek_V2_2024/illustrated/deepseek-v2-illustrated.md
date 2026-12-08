# DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model — 图解

## 论文信息

- 论文：[arXiv:2405.04434v5](https://arxiv.org/abs/2405.04434v5) · 本地 PDF：[DeepSeek-V2_A_Strong_Economical_and_Efficient_Mixture-of-Experts_Language_Model_arXiv_v5.pdf](../DeepSeek-V2_A_Strong_Economical_and_Efficient_Mixture-of-Experts_Language_Model_arXiv_v5.pdf)
- 配套导读：[DeepSeek-V2 原理导读](../49_DeepSeek_V2_2024_原理.md) · 故事版：[DeepSeek_V2_2024_storytelling.html](../DeepSeek_V2_2024_storytelling.html)
- 风格：paper-figure（16:9，3200×1800）
- 页数：8（封面 + 7 页）
- 颜色：蓝 = MLA（注意力侧、KV 缓存），橙 = DeepSeekMoE（FFN 侧、专家与路由），灰 = MHA / GQA / MQA、DeepSeek 67B 等对照，黑 = DeepSeek-V2 整体与中性流程
- 数值取自 arXiv v5；标注“自己算”的数字（参数账、93.3% 的拆解、128K 下的缓存大小）按论文与公开 config 计算，不是论文原文结论
- 图源码：`src/`（Python 生成 SVG，headless Chrome 渲染）。修改后执行 `cd src && python3 figXX_*.py` 即可重新出图

## 封面

![封面](00-cover.png)

**一句话**：DeepSeek-V2 的 Transformer 骨架没变，只换了两个模块：注意力换成 MLA，FFN 换成 DeepSeekMoE。MLA 把 K、V 压进一个 512 维 latent 再缓存，管推理；DeepSeekMoE 让 236B 参数里每个 token 只激活 21B，管训练。底部四个数字都是对比上一代 DeepSeek 67B。

## 第 1 页：方法总览

![方法总览](01-method-overview.png)

**讲解**：左列是架构：蓝框是 MLA 的维度设置，橙框是 DeepSeekMoE 的专家设置。右边四列是常规训练流水线：8.1T token 预训练（4K 长度），YaRN 扩到 128K，150 万条 SFT，最后两阶段 GRPO。底部把三个 headline 数字分别归因：训练成本主要靠 MoE，KV 缓存主要靠 MLA，吞吐是两者加系统优化的综合结果。

## 第 2 页：MLA 的低秩联合压缩与矩阵吸收

![MLA](02-mla-compression.png)

**讲解**：左边是显式写法：h_t 先降到 512 维的 c_t^KV，再分别上投影出 128 个头的 K 和 V；Query 也降到 1536 维，但只为省训练激活，不影响缓存。右边是关键：矩阵乘法满足结合律，W^UK 可以并进 Query 一侧，W^UV 可以并进输出矩阵，所以推理时直接拿 512 维 latent 做注意力，历史 token 的 K/V 永远不需要还原。换个角度看，推理时的 MLA 像一个共享 512 维 K/V 的 MQA，但每个头用自己的矩阵去读它。

## 第 3 页：解耦 RoPE

![解耦 RoPE](03-decoupled-rope.png)

**讲解**：如果直接给 k^C 加 RoPE，随位置变化的旋转矩阵 R_{j−t} 会夹在 W^UQ 和 W^UK 之间，吸收就失效了。解法是每个头的 q、k 都拼成两段：128 维内容通道不加 RoPE，可以吸收；64 维位置通道加 RoPE，其中 k^R 由所有头共用一份。于是每层每 token 的缓存是 512 + 64 = 576。YaRN 长上下文扩展也只需作用在 k^R 上。

## 第 4 页：KV 缓存账本

![KV 缓存账本](04-kv-cache-ledger.png)

**讲解**：左边按 V2 的形状算：MHA 每层每 token 存 32,768 个数，MLA 只存 576，相当于 2.25 组的 GQA。中间是附录 D 的消融：7B dense 上 MHA > GQA > MQA，说明省缓存通常要掉能力；但 MoE 模型上 MLA 的缓存只有 MHA 的 14% 和 4%，四项基准多数反而更高。右边是自己核对的 93.3%：DeepSeek 67B（95 层 GQA 8 组，16 bit）约 380 KB/token，V2（60 层 × 576，6 bit）约 25.3 KB/token，1 − 25.3/380 = 93.3%，与论文一致。只看结构是 82.2%，剩下来自量化。

## 第 5 页：DeepSeekMoE

![DeepSeekMoE](05-deepseekmoe.png)

**讲解**：每个 MoE 层有 2 个共享专家（每个 token 都经过）和 160 个路由专家（按亲和度选 Top-6），每个专家是中间维 1536 的小 SwiGLU。细粒度切分让专家组合数大增，知识分得更细；共享专家承担通用知识，减少路由专家之间的重复。右下按公开 config 算参数账：专家 225.5B、注意力 9.0B、其他 1.3B，合计 235.7B；每 token 激活 21.4B，与论文的 236B / 21B 吻合。

## 第 6 页：设备受限路由与三级均衡

![设备受限路由](06-device-routing-balance.png)

**讲解**：160 个路由专家按 20 个一组放在 8 张卡上。每个 token 先按每张卡上的最高亲和度选出 3 张卡，再只在这 60 个专家里做 Top-6，这样每 token 最多跨 3 张卡通信；论文发现 M ≥ 3 时效果与不限制大致持平。右边三个辅助损失分别管专家级、设备级和通信的均衡（α = 0.003 / 0.05 / 0.02）。辅助损失不能保证绝对均衡，所以训练时还有设备级 token dropping，评测时不丢。

## 第 7 页：结果

![结果](07-results.png)

**讲解**：左列是对比 DeepSeek 67B 的三个效率数字：训练成本 −42.5%（每万亿 token 300.6K → 172.8K GPU 时）、部署 KV 缓存 −93.3%、最大生成吞吐 5.76×。中列是表 2：21B 激活的 V2 与 LLaMA3 70B、Mixtral 8x22B 相比，英文知识略弱，数学代码持平，中文明显领先。右列是对齐：GRPO 用组内平均分当基线、省掉 critic；RL 后 MT-Bench 8.97、AlpacaEval 2.0 LC 38.9、AlignBench 7.91，代价是 BBH 等基准有对齐税。

## 总结：3 个核心要点

1. **缓存 latent，而不是缓存 K/V**：MLA 把 K、V 联合压到 512 维，再靠矩阵吸收在 latent 上直接算注意力；解耦 RoPE 让位置信息走单独的 64 维共享通道，每层每 token 只缓存 576 个数。
2. **参数多、计算少**：DeepSeekMoE 用 160 个细粒度路由专家 + 2 个共享专家，236B 参数里每 token 只激活 21B；设备受限路由和三级均衡损失把专家并行的通信与负载控制住。
3. **归因要分清**：训练省钱主要靠 MoE，缓存变小主要靠 MLA（93.3% 里还包含 6 bit 量化），5.76× 吞吐是结构加系统优化的综合结果。
