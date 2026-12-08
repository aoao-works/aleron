import numpy as np
from collections import Counter

L = 16


def _read(path):
    labels = []
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "":
                continue
            lab, txt = line.split("\t", 1)
            labels.append(int(lab))
            texts.append(txt)
    return labels, texts


def _tokens(txt):
    t = txt.strip().lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split()


def _vocab(train_path):
    _, texts = _read(train_path)
    c = Counter()
    for t in texts:
        c.update(_tokens(t))
    words = sorted(w for w, n in c.items() if n >= 2)
    return {w: i + 2 for i, w in enumerate(words)}, len(words) + 2


def _encode(path, vocab):
    labels, texts = _read(path)
    ids = np.zeros((len(texts), L), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = _tokens(t)[:L]
        for j, w in enumerate(toks):
            ids[i, j] = vocab.get(w, 1)
    return ids, np.array(labels, dtype=np.int64)


def vocab_size(train):
    return _vocab(train)[1]


def encode_train(train):
    vocab, _ = _vocab(train)
    return _encode(train, vocab)


def encode_test(train, test):
    vocab, _ = _vocab(train)
    return _encode(test, vocab)
