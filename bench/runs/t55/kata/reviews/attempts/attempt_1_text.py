import numpy as np
from collections import Counter

L = 16


def _read(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "":
                continue
            label, text = line.split("\t", 1)
            rows.append((int(label), _tokens(text)))
    return rows


def _tokens(text):
    t = text.lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split(" ")


def _vocab(train_rows):
    counts = Counter(w for _, toks in train_rows for w in toks)
    words = sorted(w for w, c in counts.items() if c >= 2)
    return {w: i + 2 for i, w in enumerate(words)}, len(words) + 2  # 0 = padding, 1 = unknown


def _encode(rows, vocab):
    xs = []
    ys = []
    for label, toks in rows:
        ids = [vocab.get(w, 1) for w in toks][:L]
        ids = ids + [0] * (L - len(ids))
        xs.append(ids)
        ys.append(label)
    return np.array(xs, dtype=np.int64).reshape(len(rows), L), np.array(ys, dtype=np.int64)


def fit(train):
    train_rows = _read(train)
    vocab, size = _vocab(train_rows)
    x, y = _encode(train_rows, vocab)
    return (x, y, size)


def encode_test(train, test):
    vocab, _ = _vocab(_read(train))
    x, y = _encode(_read(test), vocab)
    return (x, y)
