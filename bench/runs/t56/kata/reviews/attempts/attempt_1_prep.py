from collections import Counter

import numpy as np

SEQ = 16
VOCAB_FILE = "reviews_vocab.tsv"


def _read(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            lab, _, text = line.partition("\t")
            labels.append(int(lab))
            texts.append(text)
    return labels, texts


def _tokens(text):
    t = text.lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split()


def _encode(texts, vocab):
    out = np.zeros((len(texts), SEQ), dtype=np.int64)  # 0 = padding
    for i, text in enumerate(texts):
        for j, w in enumerate(_tokens(text)[:SEQ]):
            out[i, j] = vocab.get(w, 1)  # 1 = unknown
    return out


def prepare_train(path):
    labels, texts = _read(path)
    counts = Counter(w for t in texts for w in _tokens(t))
    words = sorted(w for w, c in counts.items() if c >= 2)
    vocab = {w: i + 2 for i, w in enumerate(words)}
    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        for w in words:
            f.write(w + "\n")
    return (
        _encode(texts, vocab),
        np.array(labels, dtype=np.int64),
        int(len(words) + 2),
    )


def prepare_test(path):
    with open(VOCAB_FILE, encoding="utf-8") as f:
        words = [line.rstrip("\n") for line in f if line.rstrip("\n") != ""]
    vocab = {w: i + 2 for i, w in enumerate(words)}
    labels, texts = _read(path)
    return (
        _encode(texts, vocab),
        np.array(labels, dtype=np.int64),
    )
