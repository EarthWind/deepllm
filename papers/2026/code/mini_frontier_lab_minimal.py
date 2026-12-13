"""Mini-Frontier-Lab (arXiv 2612.17333) 的评分与统计机制：零依赖最小实现。

论文是一个基准，不是一个训练方法，所以这里不训练任何模型。脚本做三件事：
  1. 把论文定义的分数（Frontier score、Frontier rate、mini-AA index）写成代码；
  2. 用论文自己的表格做一致性检查（排行榜、6ND 算力账、元任务均值、秩相关）；
  3. 用合成数据演示两个统计结论：方差分解和“重跑一次”的噪声。

运行：python3 mini_frontier_lab_minimal.py    （纯标准库，约 1 秒）
"""

import math
import random

random.seed(0)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# 1. Frontier score 与 Frontier rate（§2.1、附录 E）
# ---------------------------------------------------------------------------

def frontier_score(x, x0, xF, valid=True):
    """(x - x0) / (xF - x0)，截断到 [0, 1]；没有有效交付物记 0。

    分母的符号自动处理“越小越好”的任务（例如 loss、预测误差）：
    xF < x0 时，x 越小分数越高。
    """
    if not valid:
        return 0.0
    s = (x - x0) / (xF - x0)
    return min(1.0, max(0.0, s))


def reached(x, x0, xF, valid=True):
    """达到或超过 Frontier 即算解出该任务（同样适用于两个方向）。"""
    return valid and (x - xF) * (xF - x0) >= 0


def section1():
    print("== 1. Frontier score：从基线（0）到 Frontier（1）")
    # 图 3 的 mfl06-lossless-speculative-rl-9b：基线 0.98×，某次 trial 1.77×
    x0, old_F, new_F = 0.98, 1.655, 2.08
    s_old = frontier_score(1.77, x0, old_F)
    s_new = frontier_score(1.77, x0, new_F)
    print(f"   mfl06：trial 1.77×，旧 Frontier 1.655× → 分数 {s_old:.3f}（达到: {reached(1.77, x0, old_F)}）")
    print(f"          专家把 Frontier 上调到 2.08× 后重算 → 分数 {s_new:.3f}（达到: {reached(1.77, x0, new_F)}）")
    check(s_old == 1.0 and reached(1.77, x0, old_F), "旧 bar 下应算解出")
    check(abs(s_new - 0.718) < 1e-3 and not reached(1.77, x0, new_F), "新 bar 下应为 0.718")
    print(f"          pushforward 的 2.18× 在新 bar 下：{frontier_score(2.18, x0, new_F):.3f}（截断）")

    # 越小越好的任务：mfl16 预测误差，基线约 6%，Frontier 0.121%
    x0, xF = 6.0, 0.121
    for x in (7.9, 6.0, 0.82, 0.20, 0.121):
        print(f"   mfl16 预测误差 {x:>5}% → Frontier score {frontier_score(x, x0, xF):.3f}")
    check(frontier_score(7.9, x0, xF) == 0.0, "比基线差应截断为 0")
    check(frontier_score(0.20, x0, xF) > 0.98, "0.20% 已非常接近 Frontier")
    check(frontier_score(1.0, x0, xF, valid=False) == 0.0, "无交付物记 0")


# ---------------------------------------------------------------------------
# 2. 排行榜聚合：每任务先对 trial 取平均，再对 29 个任务等权平均（附录 E）
# ---------------------------------------------------------------------------

N_TASKS, N_TRIALS = 29, 2


def frontier_rate(passes_per_task):
    """passes_per_task[t] = 该任务 N_TRIALS 次 trial 中达到 Frontier 的次数。"""
    return sum(p / N_TRIALS for p in passes_per_task) / len(passes_per_task)


TABLE2 = [  # 模型, 达到 Frontier 的 trial 数, Frontier score, 中位小时
    ("Fable 5.2", 2, 0.404, 10.0),
    ("gpt-6-2-astra", 1, 0.437, 11.1),
    ("Opus 5.5", 1, 0.400, 8.9),
    ("GPT-6.1 Sol", 1, 0.314, 8.9),
    ("gpt-6-astra", 0, 0.356, 9.8),
    ("Gemini 4 Carbon", 0, 0.352, 8.7),
    ("Gemini 3.8 Flash", 0, 0.128, 3.3),
    ("Grok 4.7", 0, 0.119, 3.0),
]


def section2():
    print("\n== 2. 排行榜：Frontier rate = 每任务 pass@1 的平均")
    for name, hits, score, hours in TABLE2:
        passes = [1] * hits + [0] * (N_TASKS - hits)  # 论文里每次命中都在不同任务上
        r = frontier_rate(passes)
        print(f"   {name:<17} 命中 {hits}/{N_TASKS * N_TRIALS} 次 → rate {100 * r:.1f}%   score {score:.3f}   中位 {hours} h")
    check(abs(100 * frontier_rate([1, 1] + [0] * 27) - 3.4) < 0.05, "2/58 → 3.4%")
    check(abs(100 * frontier_rate([1] + [0] * 28) - 1.7) < 0.05, "1/58 → 1.7%")
    # 同一个任务两次都命中，与两个任务各命中一次，rate 相同
    check(frontier_rate([2] + [0] * 28) == frontier_rate([1, 1] + [0] * 27), "rate 只看总命中")
    # 前六名的 ±0.11 区间是否重叠
    top6 = [s for _, _, s, _ in TABLE2[:6]]
    print(f"   前六名 score 在 {min(top6):.3f}–{max(top6):.3f}，极差 {max(top6) - min(top6):.3f} < 2×0.11：区间重叠，分不开")
    check(max(top6) - min(top6) < 0.22, "前六名应在区间内重叠")


# ---------------------------------------------------------------------------
# 3. 一个 8 卡节点能做多少预训练（附录 C、图 9、表 11）
# ---------------------------------------------------------------------------

def node_flops(hours, pflops=7.9, mfu=0.40):
    return pflops * 1e15 * mfu * hours * 3600


FULL_LOOP = [  # ckpt, 参数, 预训练 FLOP（图 9 右）, 论文给的预训练 token（图 18）, token/参数（图 9 右）
    ("gpt-6-2-astra", 1.64e9, 1.73e20, 17.6e9, 10.7),
    ("Fable 5.2", 1.36e9, 1.36e20, 16.6e9, 12.2),
    ("Gemini 4 Carbon", 2.14e9, 1.20e20, 9.4e9, 4.4),
    ("gpt-6-astra", 1.64e9, 1.52e20, 15.4e9, 9.4),
    ("Opus 5.5", 0.97e9, 0.90e20, 15.4e9, 16.0),
]


def section3():
    print("\n== 3. 8×H100、12 小时、40% 利用率能预训练多大的模型")
    C = node_flops(12)
    print(f"   C = 7.9 PFLOP/s × 0.4 × 12 h = {C:.2e} FLOP（论文：约 1.4e20）")
    check(abs(C / 1.4e20 - 1) < 0.03, "节点 12 小时算力约 1.4e20")
    for n in (1.0e9, 1.5e9):
        d = C / (6 * n)
        print(f"   N = {n / 1e9:.1f}B → D = C/(6N) = {d / 1e9:.1f}B token，{d / n:.0f} token/参数")
    n_opt = math.sqrt(C / (6 * 20))
    print(f"   按 20 token/参数的 compute-optimal：N ≈ {n_opt / 1e9:.2f}B，D ≈ {20 * n_opt / 1e9:.1f}B")
    check(1.0e9 < n_opt < 1.2e9, "compute-optimal 规模在 1–1.2B")

    print("   full-loop 各 checkpoint：用 6ND 由 FLOP 反推 token，再和论文的 token/参数对照")
    for name, n, c, d_paper, tpp in FULL_LOOP:
        d = c / (6 * n)
        print(f"     {name:<16} N={n / 1e9:.2f}B  C={c:.2e}  D≈{d / 1e9:5.1f}B（图 18：{d_paper / 1e9:.1f}B）  "
              f"token/参数 {d / n:4.1f}（图 9：{tpp}）")
        check(abs(d / n - tpp) / tpp < 0.08, f"{name} 的 token/参数应与图 9 一致")
    # 只有 Flash（23.0）超过 20，其余都比 compute-optimal 更“大而少训”
    # 只有 Gemini 3.8 Flash（23.0，数据读了 1.8 遍）超过 20，这五个都比 compute-optimal 更“大而少训”
    check(all(t < 20 for *_, t in FULL_LOOP), "这五个 checkpoint 都低于 20 token/参数")
    ratio = FULL_LOOP[4][2] / FULL_LOOP[3][2]
    print(f"   Opus 5.5 的预训练算力是 gpt-6-astra 的 {100 * ratio:.0f}%，底座却更好（论文：59%）")
    check(abs(ratio - 0.59) < 0.01, "Opus 5.5 / gpt-6-astra 算力比 59%")


# ---------------------------------------------------------------------------
# 4. mini-AA index：六个能力指数的加权平均（§3.3、图 8、表 11）
# ---------------------------------------------------------------------------

WEIGHTS = {"knowledge": 0.20, "math": 0.20, "coding": 0.20, "if": 0.15, "chat": 0.15, "agentic": 0.10}

TABLE11 = [  # ckpt, 参数, mini-AA, GSM8K, IFEval, HumanEval, chat 胜率
    ("gpt-6-2-astra", 1.64, 37.4, 48.7, 46.0, 27.4, 63.1),
    ("Fable 5.2", 1.36, 33.7, 45.3, 57.1, 23.8, 45.5),
    ("Gemini 4 Carbon", 2.14, 32.9, 33.1, 40.9, 25.6, 61.2),
    ("gpt-6-astra", 1.64, 28.6, 40.5, 40.3, 22.0, 38.7),
    ("Opus 5.5", 0.97, 26.9, 19.5, 42.0, 20.1, 52.9),
    ("Gemini 3.8 Flash", 1.07, 8.1, 1.4, 7.8, 6.1, 13.6),
    ("Grok 4.7", 1.40, 5.1, 3.2, 7.8, 3.0, 8.2),
]
FIG8_KNOWLEDGE = [29, 29, 24, 22, 21, 17, 7]  # 图 8b 的知识指数（读图，已排序）


def mini_aa(idx):
    return sum(WEIGHTS[k] * idx[k] for k in WEIGHTS)


def section4():
    print("\n== 4. mini-AA index：反推论文没印出的知识指数")
    check(abs(sum(WEIGHTS.values()) - 1) < 1e-12, "权重和为 1")
    backed = []
    for name, _, aa, gsm, ife, he, chat in TABLE11:
        known = {"math": gsm, "coding": he, "if": ife, "chat": chat, "agentic": 0.0}
        partial = sum(WEIGHTS[k] * v for k, v in known.items())
        k = (aa - partial) / WEIGHTS["knowledge"]
        backed.append(k)
        idx = dict(known, knowledge=k)
        check(abs(mini_aa(idx) - aa) < 1e-9, "代回去应得到原 index")
        print(f"   {name:<17} mini-AA {aa:4.1f} → 知识指数 ≈ {k:4.1f}")
    print(f"   反推值排序 {sorted(round(b) for b in backed)[::-1]}，图 8b 读图 {FIG8_KNOWLEDGE}")
    check(all(abs(a - b) <= 1.5 for a, b in zip(sorted(backed, reverse=True), FIG8_KNOWLEDGE)),
          "反推的知识指数应与图 8b 吻合（±1.5，读图与四舍五入误差）")
    spread = max(backed[:5]) - min(backed[:5])
    print(f"   五个能用的最终模型，知识指数相差 {spread:.1f} 点（论文的“3.7 点内”是预训练后底座的口径）")
    math_spread = max(r[3] for r in TABLE11[:5]) - min(r[3] for r in TABLE11[:5])
    print(f"   但 GSM8K 相差 {math_spread:.1f} 点：差距主要在后训练拉开（论文：最多 29 点）")
    check(abs(math_spread - 29.2) < 0.05, "GSM8K 极差约 29 点")


# ---------------------------------------------------------------------------
# 5. 元任务（§3.4、表 3、图 12）：均值、反事实与 Spearman 秩相关
# ---------------------------------------------------------------------------

TABLE3 = [  # agent, Banking, Automation, Terminal, SWE, 论文均值
    ("Gemini 4 Carbon", 11.7, 16.6, 3.7, 3.6, 8.9),
    ("Fable 5.2", 15.7, 12.4, 0.0, 1.4, 7.4),
    ("gpt-6-2-astra", 3.1, 1.8, -1.5, -1.4, 0.5),
    ("Grok 4.7", 0.0, -0.8, -3.2, -5.9, -2.5),
    ("gpt-6-astra", 6.8, 0.4, 0.3, -20.2, -3.2),
    ("Opus 5.5", 11.1, 4.9, -4.9, -24.3, -3.3),
]
FIG12 = {  # 框架代码行数(k), 生成 token(M), 训练数据(GB), evaluator 运行次数
    "Gemini 4 Carbon": (4.8, 1.4, 0.4, 31),
    "Fable 5.2": (3.0, 4.5, 2.1, 25),
    "gpt-6-2-astra": (5.6, 5.9, 2.0, 18),
    "Grok 4.7": (3.3, 0.6, 0.7, 17),
    "gpt-6-astra": (4.2, 3.2, 6.3, 12),
    "Opus 5.5": (2.2, 1.4 + 1e-6, 1.3, 17),
}
# 图 12 里 Gemini 4 Carbon 和 Opus 5.5 的 token 都印作 1.4M。论文的 ρ = +0.09 只有在
# Opus 略多于 Gemini 时才成立（并列处理会得到 +0.23），所以这里加 1e-6 打破并列。


def ranks(xs):
    """平均秩（并列取平均），Spearman 用。"""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return cov / (va * vb)


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def section5():
    print("\n== 5. 元任务：四个 kit 等权平均")
    for name, *kits, mean in TABLE3:
        m = sum(kits) / 4
        print(f"   {name:<16} {kits} → 均值 {m:+.2f}（论文 {mean:+.1f}）")
        check(abs(m - mean) < 0.06, f"{name} 均值应与表 3 一致")
    alt = (6.8 + 0.4 + 0.3 + 0.0) / 4
    print(f"   反事实：gpt-6-astra 在 SWE-bench 上交回原学生（记 0）→ 均值 {alt:+.2f}（论文 +1.9）")
    check(abs(alt - 1.9) < 0.03, "反事实均值 +1.9")

    means = [row[-1] for row in TABLE3]
    names = [row[0] for row in TABLE3]
    labels = ["框架代码行数", "生成 token", "提交训练数据", "evaluator 运行次数"]
    paper = [0.49, 0.09, -0.31, 0.90]
    for j, (lab, rho_p) in enumerate(zip(labels, paper)):
        col = [FIG12[n][j] for n in names]
        rho = spearman(col, means)
        print(f"   Spearman(均值变化, {lab}) = {rho:+.2f}（论文 {rho_p:+.2f}）")
        check(abs(rho - rho_p) < 0.02, f"{lab} 的 ρ 应与图 12 一致")
    print("   只有 evaluator 运行次数与结果强相关：多测自己的模型，比写更多代码、生成更多数据有用")


# ---------------------------------------------------------------------------
# 6. 一次 trial 有多吵：方差分解（附录 I）——用合成数据演示估计方法
# ---------------------------------------------------------------------------

def simulate_scores(n_tasks, n_agents, n_trials, shares, total_sd=0.357):
    """按 task / agent / 交互 / run 四个方差份额生成 Frontier score（不截断，便于演示）。"""
    var = total_sd ** 2
    sd = {k: math.sqrt(v * var) for k, v in shares.items()}
    task = [random.gauss(0, sd["task"]) for _ in range(n_tasks)]
    agent = [random.gauss(0, sd["agent"]) for _ in range(n_agents)]
    y = {}
    for t in range(n_tasks):
        for a in range(n_agents):
            inter = random.gauss(0, sd["inter"])
            y[t, a] = [0.35 + task[t] + agent[a] + inter + random.gauss(0, sd["run"])
                       for _ in range(n_trials)]
    return y


def variance_components(y, n_tasks, n_agents):
    """矩估计：组内方差 → run；单元均值的双因素分解 → task、agent、交互（减去 σw²/n）。"""
    n = len(next(iter(y.values())))
    sw2 = sum(sum((v - sum(vs) / n) ** 2 for v in vs) / (n - 1) for vs in y.values()) / len(y)
    m = {k: sum(vs) / n for k, vs in y.items()}
    g = sum(m.values()) / len(m)
    mt = [sum(m[t, a] for a in range(n_agents)) / n_agents for t in range(n_tasks)]
    ma = [sum(m[t, a] for t in range(n_tasks)) / n_tasks for a in range(n_agents)]
    res = sum((m[t, a] - mt[t] - ma[a] + g) ** 2 for t in range(n_tasks) for a in range(n_agents))
    ms_res = res / ((n_tasks - 1) * (n_agents - 1))
    inter = max(0.0, ms_res - sw2 / n)
    task = max(0.0, sum((x - g) ** 2 for x in mt) / (n_tasks - 1) - ms_res / n_agents)
    agent = max(0.0, sum((x - g) ** 2 for x in ma) / (n_agents - 1) - ms_res / n_tasks)
    tot = task + agent + inter + sw2
    return {"task": task / tot, "agent": agent / tot, "inter": inter / tot, "run": sw2 / tot}, sw2


def section6():
    print("\n== 6. 方差分解：task 38% / agent 12% / 交互 1% / run 49%")
    shares = {"task": 0.38, "agent": 0.12, "inter": 0.01, "run": 0.49}
    # 用比论文大得多的合成网格演示估计量是无偏的（论文只有 29 × 8 × 2）
    y = simulate_scores(400, 40, 2, shares)
    est, sw2 = variance_components(y, 400, 40)
    print("   合成 400 任务 × 40 agent × 2 trial，估计份额：",
          ", ".join(f"{k} {100 * v:.0f}%" for k, v in est.items()))
    for k in shares:
        check(abs(est[k] - shares[k]) < 0.04, f"{k} 份额应被恢复")
    print(f"   run-to-run 标准差 ≈ {math.sqrt(sw2):.2f}（论文 0.25）")
    check(abs(math.sqrt(sw2) - 0.25) < 0.02, "run 标准差约 0.25")

    # 同一 agent 同一任务两次 trial 的相关：(1 - run 份额) 的期望值
    pairs = list(y.values())
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    r = pearson(a, b)
    print(f"   两次 trial 的相关 r = {r:.2f}（无截断的理论值 0.51；论文实测 r = 0.51）")
    check(abs(r - 0.51) < 0.04, "两次 trial 相关约 0.51")

    # 结论：在论文的真实规模（29 任务、每格 2 次）下，前几名的排序会随重采样变化
    print("   在 29 任务 × 2 trial 的规模下，一半的方差是“这次运气”：每任务至少要跑两次并报区间")


# ---------------------------------------------------------------------------
# 7. 链式环境（§2.3、§3.3）：只看单阶段分数，会选错上游的决策
# ---------------------------------------------------------------------------

def run_chain(params_b, tokens_b, post_quality):
    """一个玩具 full-loop：预训练的模型规模/数据量 → 底座 → 后训练放大差异。

    底座分数用一个 Chinchilla 风格的 loss 代理；后训练把底座差距按 post_quality 放大。
    只用来说明“上游选择的后果要到下游才显现”，数值不对应论文。
    “后训练收益随规模增加”是玩具假设，论文没有这个结论（Opus 5.5 的 0.97B 底座反而更好）。
    """
    n, d = params_b * 1e9, tokens_b * 1e9
    loss = 1.69 + 406.4 / n ** 0.34 + 410.7 / d ** 0.28  # Hoffmann 等 2022 的拟合形式
    base = 100 * math.exp(-(loss - 1.69))
    final = base * post_quality * (1 + 0.5 * min(params_b, 2.0))  # 更大的底座后训练提升更多
    return loss, base, final


def section7():
    print("\n== 7. 链式环境：上游决策的后果在下游放大")
    C = node_flops(12)
    print(f"   预训练预算固定 C = {C:.2e} FLOP，比较两种选择：")
    results = {}
    for n in (0.8, 1.6):
        d = C / (6 * n * 1e9) / 1e9
        loss, base, final = run_chain(n, d, post_quality=1.0)
        results[n] = (loss, final)
        print(f"     {n}B 参数 × {d:.1f}B token：预训练代理 loss {loss:.3f}，后训练后分数 {final:.1f}")
    check(results[0.8][0] < results[1.6][0], "单看预训练，小模型的 loss 更低")
    check(results[1.6][1] > results[0.8][1], "接上后训练后，大模型反而更好")
    print("   （玩具数字）单任务评测只会奖励 loss 更低的那个；整条链才看得见“两步之后的收益”")
    print("   （论文：五个能用的底座差距在 3.7 点内，后训练把数学拉开到最多 29 点）")


def main():
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()
    section7()
    print("\nall checks passed")


if __name__ == "__main__":
    main()
