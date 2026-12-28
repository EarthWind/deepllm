"""Knowledge Distillation (Hinton, Vinyals & Dean). Standard-library lab.

The two-point transfer problem is synthetic. Only the result tables are
transcribed from the paper. No downloaded code, datasets or weights required.
"""
from math import exp, fsum, isclose, log
from statistics import mean

LABELS = (2, 3, 7)
V = (4., 2., -4.)   # teacher logits on a handwritten 2 (illustrative)
Z = (4., -4., 2.)   # same winner, exchanged alternatives
SPEECH = (("基线单模型", 58.9, 10.9), ("十模型集成", 61.1, 10.7),
          ("蒸馏单模型", 60.8, 10.7))   # Table 1, frame accuracy and WER
SMALL = (("全量硬标签", 63.4, 58.9), ("3% 硬标签", 67.3, 44.5),
         ("3% 软目标", 65.4, 57.0))    # Table 5, train and test frame accuracy


def log_softmax(scores, t=1.):
    if t <= 0 or not scores:
        raise ValueError("temperature must be positive and scores nonempty")
    peak = max(scores)
    shifted = [(a - peak) / t for a in scores]
    log_sum = log(fsum(map(exp, shifted)))
    return [a - log_sum for a in shifted]


def softmax(scores, t=1.):
    return [exp(a) for a in log_softmax(scores, t)]


def objective(v, z, t, alpha=1., label=None):
    """alpha weights T² KL(teacher || student), label is a zero-based index."""
    if len(v) != len(z) or not 0 <= alpha <= 1:
        raise ValueError("check dimensions or alpha")
    lp, lq = log_softmax(v, t), log_softmax(z, t)
    p, q = list(map(exp, lp)), list(map(exp, lq))
    loss = alpha*t*t*fsum(a*(b-c) for a, b, c in zip(p, lp, lq))
    grad = [alpha*t*(b-a) for a, b in zip(p, q)]
    if alpha < 1:
        if label is None or not 0 <= label < len(z):
            raise ValueError("a valid label is needed for the hard branch")
        hard = log_softmax(z)
        loss -= (1-alpha)*hard[label]
        for j in range(len(z)):
            grad[j] += (1-alpha)*(exp(hard[j]) - int(j == label))
    return loss, grad


def centered_gradient(v, z):
    """High-T limit of the scaled gradient, centered within each example."""
    return [((b-mean(z)) - (a-mean(v))) / len(z) for a, b in zip(v, z)]


def teacher(x, bend=0.):
    # The unobserved curvature term vanishes at BOTH transfer inputs.
    return (-4*x, 2 - bend*(1-x*x), 4*x)


def predict(params, x):
    return [w*x+b for w, b in params]


def train(alpha, t=2., steps=5000, lr=.3, bend=0.):
    """Fit three affine functions on two endpoints with full-batch descent."""
    params = [[0., 0.] for _ in LABELS]
    for _ in range(steps):
        total = [[0., 0.] for _ in LABELS]
        for x, label in ((-1., 0), (1., 2)):
            _, g = objective(teacher(x, bend), predict(params, x), t, alpha, label)
            for pair, a in zip(total, g):
                pair[0] += a*x/2
                pair[1] += a/2
        for p, g in zip(params, total):
            p[0] -= lr*g[0]
            p[1] -= lr*g[1]
    return params


def check():
    # Central differences, including mixed supervision and a pure hard branch.
    for t in (1, 2, 4, 20):
        for alpha in (0., .6, 1.):
            _, g = objective(V, Z, t, alpha, 0)
            assert abs(sum(g)) < 1e-12
            for j, a in enumerate(g):
                def shifted_loss(delta):
                    z = list(Z)
                    z[j] += delta
                    return objective(V, z, t, alpha, 0)[0]
                numerical = (shifted_loss(1e-5)-shifted_loss(-1e-5))/2e-5
                assert isclose(a, numerical, abs_tol=1e-7)
    assert softmax(V) == softmax([x+1000 for x in V])
    assert softmax([1000., -1000.]) == [1., 0.]
    assert objective(V, V, 2)[0] == 0.
    v = [a+7 for a in V]
    for a, b in zip(centered_gradient(v, Z), objective(v, Z, 1e5)[1]):
        assert isclose(a, b, abs_tol=5e-5)
    soft, hard = train(1.), train(0.)
    assert soft == train(1., bend=4)
    assert teacher(0)[1] > 0 > teacher(0, 4)[1]
    for x in (-1, -.8, 0, .8, 1):
        assert max(abs(a-b) for a,b in zip(softmax(predict(soft,x)),
                                          softmax(teacher(x)))) < 1e-6
    assert softmax(predict(hard, 0))[1] < .01
    assert softmax(predict(soft, 0))[1] > .78


def main():
    check()
    print("检查通过。顺序为 2、3、7。以下为三分类教学演算。")
    for t in (1, 2, 4, 8, 20, 100):
        g = objective(V, Z, t)[1][1]
        p = " ".join(f"{a:7.3%}" for a in softmax(V, t))
        print(f"T={t:3d}  教师 {p}  类别3梯度 {g/t**2: .6f}  乘T²后 {g: .6f}")
    for alpha in (0, .5, 1):
        params = train(alpha)
        print(f"软项权重={alpha:g}，学生在中点 T=1 的分布",
              [round(y, 5) for y in softmax(predict(params, 0))])
    print("两位教师在端点相同。中点的类别3概率分别为",
          [round(softmax(teacher(0, b))[1], 5) for b in (0, 4)])
    print("以下由论文数字复算。")
    for bias, total, err in ((0, 206, 133), (3.5, 109, 14)):
        print(f"偏置增量 {bias:g}，3 的召回 {1-err/1010:.2%}，其他类错误 {total-err}")
    a, b, c = [row[1] for row in SPEECH]
    print(f"帧准确率增益保留比例 {(c-a)/(b-a):.2%}")
    print(f"3% 数据测试帧准确率提高 {SMALL[2][2]-SMALL[1][2]:.1f} 个百分点")
    print(f"JFT 专家集成相对增幅 {26.1/25-1:.1%}")


if __name__ == "__main__":
    main()
