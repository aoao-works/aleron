import numpy as np

L = 16


def _rows(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "":
                continue
            label, text = line.split("\t", 1)
            out.append((int(label), text))
    return out


def _tokens(text):
    t = text.lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split()


def _vocab(rows):
    counts = {}
    for _, text in rows:
        for w in _tokens(text):
            counts[w] = counts.get(w, 0) + 1
    ids = {}
    for _, text in rows:
        for w in _tokens(text):
            if counts[w] >= 2 and w not in ids:
                ids[w] = len(ids) + 2
    return ids


def _encode(rows, ids):
    x = np.zeros((len(rows), L), dtype=np.int64)
    y = np.zeros((len(rows),), dtype=np.int64)
    for i, (label, text) in enumerate(rows):
        for j, w in enumerate(_tokens(text)[:L]):
            x[i, j] = ids.get(w, 1)
        y[i] = label
    return x, y


def encode_train(path):
    rows = _rows(path)
    ids = _vocab(rows)
    x, y = _encode(rows, ids)
    return x, y, len(ids) + 2


def encode_test(train, path):
    ids = _vocab(_rows(train))
    x, y = _encode(_rows(path), ids)
    return x, y
