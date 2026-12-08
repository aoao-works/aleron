import numpy as np

LEN, PAD, UNK = 16, 0, 1


def _read(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            label, text = line.rstrip("\n").split("\t")
            rows.append((int(label), text.lower().rstrip("!").split(" ")))
    return rows


def _vocab():
    counts = {}
    for _, ws in _read("train.tsv"):
        for w in ws:
            counts[w] = counts.get(w, 0) + 1
    return {w: i + 2 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= 2))}


def vocab_size():
    return len(_vocab()) + 2


def load(path):
    vocab = _vocab()
    rows = _read(path)
    ids = [[vocab.get(w, UNK) for w in ws[:LEN]] + [PAD] * (LEN - len(ws[:LEN])) for _, ws in rows]
    return np.array(ids), np.array([y for y, _ in rows])
