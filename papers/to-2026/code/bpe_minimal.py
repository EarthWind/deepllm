"""ACL 2016 §3.2. Run with Python 3.8+. No dependencies or data downloads."""
from collections import Counter

END = "·"  # Reserved here for the independent </w> marker in Algorithm 1.
WORDS = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
FIG1 = [("r", END), ("l", "o"), ("lo", "w"), ("e", "r·")]


def split(word):
    if not word or END in word or any(c.isspace() for c in word):
        raise ValueError("Expected one nonempty word without the reserved middle dot")
    return tuple(word) + (END,)


def counts(vocab):
    pairs = Counter()
    for symbols, freq in vocab.items():
        for pair in zip(symbols, symbols[1:]):
            pairs[pair] += freq
    return pairs


def merge(symbols, pair):
    """Consume both input symbols on a match, so overlapping hits are skipped."""
    out = []
    i = 0
    while i < len(symbols):
        if symbols[i:i+2] == pair:
            out.append("".join(pair))
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def learn(words, budget):
    """Yield (best pair, weighted count, remaining corpus size including END)."""
    vocab = {split(w): f for w, f in words.items()}
    for _ in range(budget):
        stats = counts(vocab)
        if not stats:
            break
        best = max(stats, key=stats.get)  # First encountered pair wins ties.
        vocab = {merge(s, best): f for s, f in vocab.items()}
        yield best, stats[best], sum(len(s)*f for s, f in vocab.items())


def trace(word, rules):
    """Apply the earliest available rule until no rule matches."""
    rank = {pair: i for i, pair in enumerate(rules)}
    symbols = split(word)
    yield symbols
    while True:
        hits = (p for p in zip(symbols, symbols[1:]) if p in rank)
        best = min(hits, key=rank.get, default=None)
        if best is None:
            return
        symbols = merge(symbols, best)
        yield symbols


def check():
    stats = counts({split(w): f for w, f in WORDS.items()})
    assert stats["e", "s"] == stats["s", "t"] == stats["t", END] == 9
    assert stats["w", "e"] == 8
    assert next(learn(dict(WORDS, widest=1), 1))[0] == ("w", "e")
    assert stats["l", "o"] == stats["o", "w"] == 7
    assert counts({tuple("aaa"): 1})["a", "a"] == 2
    assert merge(tuple("aaa"), ("a", "a")) == ("aa", "a")
    assert counts({split("a"): 2, split("b"): 1})["a", "b"] == 0
    assert list(trace("lower", FIG1))[-1] == ("low", "er·")
    assert list(trace("abc", [("b", "c"), ("a", "b")]))[-1] == ("a", "bc", END)
    for rules in [FIG1, [p for p, _, _ in learn(WORDS, 10)]]:
        for word in [*WORDS, "lowest", "newer", "wider"]:
            for symbols in trace(word, rules):
                assert "".join(symbols) == word + END


if __name__ == "__main__":
    check()
    print("Algorithm 1    pair     count   symbols")
    for i, ((a, b), n, size) in enumerate(learn(WORDS, 10), 1):
        print(f"{i:>11}    {a:>3} {b:<4} {n:>4} {size:>8}")
    print("Figure 1 (separate rules)")
    for state in trace("lower", FIG1):
        print(" ".join(state))
    print("你 in UTF-8:", "你".encode().hex(" "))
