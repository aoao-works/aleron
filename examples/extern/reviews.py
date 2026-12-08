"""Python side of examples/extern/sentiment.ail: text handling, which Aileron leaves to Python."""
import random

import numpy as np

POS = "great good fine excellent happy love nice".split()
NEG = "bad awful sad hate poor terrible ugly".split()
FILLER = "the a movie film was is it this so very".split()
WORDS = sorted(set(POS + NEG + FILLER))


def reviews(n, seed):
    """n synthetic one-line reviews and their labels (1 = positive)."""
    rng = random.Random(seed)
    texts, labels = [], []
    for _ in range(n):
        y = rng.randint(0, 1)
        words = rng.choices(FILLER, k=4) + rng.choices(POS if y else NEG, k=2)
        rng.shuffle(words)
        texts.append(" ".join(words))
        labels.append(y)
    return texts, labels


def encode(n, max_len, seed):
    """Token ids [n, max_len] (0 = padding) and labels [n]."""
    texts, labels = reviews(n, seed)
    ids = np.zeros((n, max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        for j, w in enumerate(t.split()[:max_len]):
            ids[i, j] = WORDS.index(w) + 1
    return ids, np.array(labels)


def vocab_size():
    return len(WORDS) + 1
