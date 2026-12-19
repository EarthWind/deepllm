"""HyperNetworks (Ha, Dai & Le, 2016) 的零依赖数值实验。

运行 python3 papers/to-2026/code/hypernetworks_minimal.py
演示式 2、7、8 与附录中四路调节的计算依赖。全部数据均为手造，
不下载数据、不拟合论文模型，也不依赖 TensorFlow。
"""
from math import exp, isclose, tanh


def counts(blocks, cin, cout, side, r, d):
    """式 2，返回直接保存、生成器本身、生成器加全部块编码的数量。"""
    width = cout * side**2
    shared = cin * d * (r + 1) + width * (d + 1)
    return blocks * cin * width, shared, shared + blocks * r


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mv(w, x):
    return [dot(row, x) for row in w]


def static(z):
    """1×1 卷积，两个输入、两个输出，r=d=1。返回 [输入][输出]。"""
    hidden = [2 * z + 1, -z + 2]
    return [[a, 3 * a - 1] for a in hidden]


def objective(z):
    kernel = static(z)
    # 单位置输入 [1, 2]，读取第二个输出通道，监督值 8。
    out = kernel[0][1] + 2 * kernel[1][1]
    # 这个位置的两路斜率恰好抵消。再加入另一个输入 [2, 1]。
    other = 2 * kernel[0][1] + kernel[1][1]
    return ((out - 8)**2 + (other - 8)**2) / 2


def via_weights(w, x, d):
    return mv([[a * v for v in row] for a, row in zip(d, w, strict=True)], x)


def via_output(w, x, d):
    return [a * v for a, v in zip(d, mv(w, x), strict=True)]


def sigmoid(x):
    return 1 / (1 + exp(-x))


def step(x, state, delayed=False):
    """缩小为标量的双 LSTM。每路 r=1，不做 LN 或 dropout。

    取简单手设参数。delayed=True 改用式 11 所印的旧小状态。
    """
    c, h, small_c, small_h = state
    # 让小 LSTM 的三个门取 sigmoid(0)=1/2，只改变候选内容。
    new_small_c = 0.5 * small_c + 0.5 * tanh(x + h + small_h)
    new_small_h = 0.5 * tanh(new_small_c)
    signal = small_h if delayed else new_small_h

    def branch(k, wx, wh, b):
        dx, dh, db = 1 + k * signal, 1 - k * signal, 0.1 * k * signal
        return dx * (wx * x) + dh * (wh * h) + b + db

    i = branch(1, .4, .2, 0)
    g = branch(2, .8, .3, 0)
    f = branch(-1, .1, .5, 1)
    o = branch(.5, .2, .1, 0)
    new_c = sigmoid(f) * c + sigmoid(i) * tanh(g)
    return new_c, sigmoid(o) * tanh(new_c), new_small_c, new_small_h


def main():
    direct, shared, total = counts(1, 16, 16, 7, 4, 4)
    assert (direct, shared, total) == (12544, 4240, 4244)
    print("MNIST 直接保存 / 生成器 / 含编码", direct, shared, total)
    for b in (8, 33, 34):
        raw, _, gen = counts(b, 16, 16, 3, 64, 64)
        print(f"{b} 块，直接保存 {raw}，生成方案 {gen}")
        assert (gen < raw) == (b >= 34)

    z, eps = 0.5, 1e-5
    assert static(z) == [[2, 5], [1.5, 3.5]]
    grad = (objective(z + eps) - objective(z - eps)) / (2 * eps)
    assert isclose(grad, 9 * (9 * z + 1), rel_tol=1e-8)
    assert objective(z - .01 * grad) < objective(z)
    print(f"静态生成核 {static(z)}，编码梯度 {grad:.3f}")

    w, x, scale = [[1, 2], [3, 4]], [2, 1], [2, .5]
    assert via_weights(w, x, scale) == via_output(w, x, scale) == [8, 5]
    assert via_weights(w, x, [-1, 0]) == via_output(w, x, [-1, 0]) == [-4, 0]
    print("逐行缩放 / 逐项缩放", via_weights(w, x, scale), via_output(w, x, scale))
    assert isclose(dot([.1 / 4] * 4, [1] * 4), .1)

    start = (0., 0., 0., 0.)
    state = lagged = start
    for t, value in enumerate([1., 0., -1., 0.], 1):
        state = step(value, state)
        lagged = step(value, lagged, delayed=True)
        print(f"t={t} 输入 {value:+.0f}，用新状态 h={state[1]:+.5f}，用旧状态 h={lagged[1]:+.5f}")
        assert not isclose(state[1], lagged[1])
    assert step(0, step(1, start))[3] != step(0, step(-1, start))[3]


if __name__ == "__main__":
    main()
