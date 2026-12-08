"""Generate the CSV datasets for the minibatch/dataset benchmark tasks (deterministic).

usage: python bench/make_data.py   -> bench/data/<task>/*.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data"


def write(path: Path, header: list[str], X: np.ndarray, y: np.ndarray, fmt: str = "{:.5g}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(header) + "\n")
        for row, label in zip(X, y):
            f.write(",".join(fmt.format(v) for v in row) + f",{int(label)}\n")


def tabular() -> None:
    """8 features on wildly different scales, 3 classes from a linear teacher with 3% label noise."""
    rng = np.random.default_rng(101)
    n = 1000
    Z = rng.standard_normal((n, 8))
    y = (Z @ rng.standard_normal((8, 3))).argmax(1)
    flip = rng.random(n) < 0.03
    y[flip] = rng.integers(0, 3, flip.sum())
    scale = np.array([1000, 1, 0.01, 50, 1, 0.001, 200, 5])
    offset = np.array([5000, 0, 0, -300, 10, 0, 1000, 0])
    X = Z * scale + offset
    h = [f"f{i}" for i in range(8)] + ["label"]
    write(OUT / "tabular" / "train.csv", h, X[:800], y[:800])
    write(OUT / "tabular" / "test.csv", h, X[800:], y[800:])


def digits() -> None:
    """8x8 grayscale images of 4 noisy, randomly shifted stroke patterns."""
    rng = np.random.default_rng(202)
    t = np.zeros((4, 8, 8))
    t[0, 3:5, 1:7] = 1            # horizontal bar
    t[1, 1:7, 3:5] = 1            # vertical bar
    for i in range(1, 7):
        t[2, i, i] = t[2, i, 7 - i] = 1   # X
    t[3, 1, 1:7] = t[3, 6, 1:7] = t[3, 1:7, 1] = t[3, 1:7, 6] = 1  # square outline
    n = 800
    y = rng.integers(0, 4, n)
    X = np.zeros((n, 8, 8))
    for k in range(n):
        img = np.roll(t[y[k]], (rng.integers(-1, 2), rng.integers(-1, 2)), axis=(0, 1))
        X[k] = np.clip(img * rng.uniform(0.6, 1.0) + rng.normal(0, 0.35, (8, 8)), 0, 1)
    h = [f"p{i}" for i in range(64)] + ["label"]
    write(OUT / "digits" / "train.csv", h, X[:600].reshape(600, 64), y[:600], "{:.3f}")
    write(OUT / "digits" / "test.csv", h, X[600:].reshape(200, 64), y[600:], "{:.3f}")


def seqcls() -> None:
    """Sequences of 16 token ids (vocab 40). Label = the keyword group (0: ids 1-3, 1: 4-6, 2: 7-9)
    that occurs most often; the rest are filler ids 10-39."""
    rng = np.random.default_rng(303)
    n = 1300
    groups = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    X = rng.integers(10, 40, (n, 16))
    y = rng.integers(0, 3, n)
    for k in range(n):
        pos = rng.permutation(16)
        main = rng.integers(3, 6)
        for j in range(main):
            X[k, pos[j]] = rng.choice(groups[y[k]])
        others = [g for g in range(3) if g != y[k]]
        for j in range(main, main + rng.integers(0, main - 1)):
            X[k, pos[j]] = rng.choice(groups[rng.choice(others)])
    h = [f"t{i}" for i in range(16)] + ["label"]
    write(OUT / "seqcls" / "train.csv", h, X[:1000], y[:1000], "{:d}")
    write(OUT / "seqcls" / "test.csv", h, X[1000:], y[1000:], "{:d}")


def full() -> None:
    """6 features on different scales, 4 classes from a small random nonlinear teacher."""
    rng = np.random.default_rng(404)
    n = 1400
    Z = rng.standard_normal((n, 6))
    W1, W2 = rng.standard_normal((6, 16)), rng.standard_normal((16, 4))
    y = (np.tanh(Z @ W1) @ W2).argmax(1)
    X = Z * np.array([100, 0.1, 1, 30, 0.02, 7]) + np.array([20, 0, -5, 100, 0, 3])
    h = [f"x{i}" for i in range(6)] + ["label"]
    write(OUT / "full" / "train.csv", h, X[:1000], y[:1000])
    write(OUT / "full" / "val.csv", h, X[1000:1200], y[1000:1200])
    write(OUT / "full" / "test.csv", h, X[1200:], y[1200:])


def _patterns(size: int) -> np.ndarray:
    t = np.zeros((5, size, size))
    c, lo, hi = size // 2, 1, size - 1
    t[0, c - 1:c + 1, lo:hi] = 1                       # horizontal bar
    t[1, lo:hi, c - 1:c + 1] = 1                       # vertical bar
    for i in range(lo, hi):
        t[2, i, i] = t[2, i, size - 1 - i] = 1         # X
    t[3, lo, lo:hi] = t[3, hi - 1, lo:hi] = t[3, lo:hi, lo] = t[3, lo:hi, hi - 1] = 1  # square outline
    t[4, c - 1:c + 1, lo:hi] = t[4, lo:hi, c - 1:c + 1] = 1  # plus
    return t


def _fusion(name: str, size: int, nfeat: int, ncls: int, seed: int) -> None:
    """Image (size x size) + tabular features; the label needs both: logits = image pattern + tabular teacher."""
    rng = np.random.default_rng(seed)
    n = 1400
    t = _patterns(size)[:ncls]
    pat = rng.integers(0, ncls, n)
    Z = rng.standard_normal((n, nfeat))
    y = (1.6 * np.eye(ncls)[pat] + Z @ rng.standard_normal((nfeat, ncls))).argmax(1)
    imgs = np.zeros((n, size, size))
    for k in range(n):
        img = np.roll(t[pat[k]], (rng.integers(-1, 2), rng.integers(-1, 2)), axis=(0, 1))
        imgs[k] = np.clip(img * rng.uniform(0.6, 1.0) + rng.normal(0, 0.3, (size, size)), 0, 1)
    scale = np.array([500, 0.01, 3, 80, 0.2, 40])[:nfeat]
    feats = Z * scale + np.array([100, 0, -2, 300, 1, -50])[:nfeat]
    X = np.concatenate([imgs.reshape(n, -1).round(3), feats], 1)
    h = [f"p{i}" for i in range(size * size)] + [f"f{i}" for i in range(nfeat)] + ["label"]
    write(OUT / name / "train.csv", h, X[:1000], y[:1000])
    write(OUT / name / "val.csv", h, X[1000:1200], y[1000:1200])
    write(OUT / name / "test.csv", h, X[1200:], y[1200:])


def fusion() -> None:
    _fusion("fusion_old", 8, 4, 4, 505)   # the starter program's data
    _fusion("fusion", 12, 6, 5, 601)      # the data after the requested change


def semi() -> None:
    """20 features from a 4-dim latent through a fixed nonlinear map; few labels, many unlabeled rows."""
    rng = np.random.default_rng(715)
    n = 2600
    Z = rng.standard_normal((n, 4))
    A, B = rng.standard_normal((4, 12)), rng.standard_normal((12, 20))
    X = np.tanh(Z @ A) @ B + 0.1 * rng.standard_normal((n, 20))
    X = X * rng.choice([0.01, 1, 100], 20) + rng.normal(0, 5, 20)
    y = (Z @ rng.standard_normal((4, 4))).argmax(1)
    hf = [f"x{i}" for i in range(20)]
    path = OUT / "semi" / "unlabeled.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(hf) + "\n")
        for row in X[:2000]:
            f.write(",".join(f"{v:.5g}" for v in row) + "\n")
    write(OUT / "semi" / "train.csv", hf + ["label"], X[2000:2100], y[2000:2100])
    write(OUT / "semi" / "val.csv", hf + ["label"], X[2100:2300], y[2100:2300])
    write(OUT / "semi" / "test.csv", hf + ["label"], X[2300:], y[2300:])


def reviews() -> None:
    """One-line product reviews (label<TAB>text). Sentiment words decide the label; `not` flips the next one;
    a fifth of the words are rare (seen once), so a vocabulary with an unknown token is needed."""
    rng = np.random.default_rng(909)
    pos = "great good excellent love happy perfect nice wonderful amazing fine solid recommend".split()
    neg = "bad awful terrible hate poor broken useless disappointing ugly slow cheap refund".split()
    filler = ("the a this it was is product item very really so and but i my it's quite overall "
              "delivery box price color size works arrived after days").split()
    rare = [f"{a}{b}" for a in "bcdfgklmnprstvz" for b in ("ax", "el", "io", "um", "or", "ip")]
    lines = []
    for _ in range(1000):
        y = int(rng.integers(0, 2))
        words = list(rng.choice(filler, size=int(rng.integers(4, 9))))
        for _ in range(int(rng.integers(1, 3))):
            w = str(rng.choice(pos if y else neg))
            if rng.random() < 0.15:                      # "not bad" is positive
                w = "not " + str(rng.choice(neg if y else pos))
            words.insert(int(rng.integers(0, len(words) + 1)), w)
        if rng.random() < 0.6:
            words.insert(int(rng.integers(0, len(words) + 1)), str(rng.choice(rare)))
        text = " ".join(words)
        if rng.random() < 0.3:
            text = text.capitalize() + "!"
        lines.append(f"{y}\t{text}")
    (OUT / "reviews").mkdir(parents=True, exist_ok=True)
    for name, part in (("train.tsv", lines[:800]), ("test.tsv", lines[800:])):
        with open(OUT / "reviews" / name, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(part) + "\n")


def tune() -> None:
    """10 features on different scales, 3 classes from a small random MLP teacher, 8% label noise; little data,
    so the number of epochs and the learning rate matter."""
    rng = np.random.default_rng(1212)
    n = 900
    Z = rng.standard_normal((n, 10))
    W1, W2 = rng.standard_normal((10, 16)), rng.standard_normal((16, 3))
    y = (np.tanh(Z @ W1) @ W2).argmax(1)
    flip = rng.random(n) < 0.08
    y[flip] = rng.integers(0, 3, flip.sum())
    scale = np.array([1, 100, 0.01, 10, 1, 1000, 0.1, 5, 50, 1])
    offset = np.array([0, 500, 0, -20, 3, 0, 1, 0, 100, -2])
    X = Z * scale + offset
    h = [f"f{i}" for i in range(10)] + ["label"]
    write(OUT / "tune" / "train.csv", h, X[:600], y[:600])
    write(OUT / "tune" / "test.csv", h, X[600:], y[600:])


if __name__ == "__main__":
    for f in (tabular, digits, seqcls, full, fusion, semi, reviews, tune):
        f()
    for p in sorted(OUT.rglob("*.csv")):
        print(p.relative_to(OUT), sum(1 for _ in open(p, encoding="utf-8")) - 1, "rows")
