# Written by `kata from-python` from solution.py: the statements before the model,
# which use Python values Kata does not have (strings, lists, dicts), run here once; Kata calls
# the functions below with the data files each value comes from.
import torch
MAX_LEN = 16
PAD_ID = 0
UNK_ID = 1
def read_lines(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.strip() == '':
                continue
            parts = line.split('\t', 1)
            label = int(parts[0])
            text = parts[1] if len(parts) > 1 else ''
            rows.append((label, text))
    return rows
def tokenize(text):
    t = text.strip().lower()
    if t.endswith('!'):
        t = t[:-1]
    return [w for w in t.split(' ') if w != '']
next_id = 2
VOCAB_SIZE = 142
def encode(toks):
    ids = [vocab.get(w, UNK_ID) for w in toks[:MAX_LEN]]
    while len(ids) < MAX_LEN:
        ids.append(PAD_ID)
    return ids

_done = None


def _prep():
    global _done, train_rows, test_rows, train_tokens, test_tokens, counts, toks, w, vocab, next_id, train_x, test_x, train_y, test_y
    if _done is None:
        train_rows = read_lines('train.tsv')
        test_rows = read_lines('test.tsv')
        train_tokens = [tokenize(text) for _, text in train_rows]
        test_tokens = [tokenize(text) for _, text in test_rows]
        counts = {}
        for toks in train_tokens:
            for w in toks:
                counts[w] = counts.get(w, 0) + 1
        vocab = {}
        for w in sorted(counts.keys()):
            if counts[w] >= 2:
                vocab[w] = next_id
                next_id += 1
        train_x = torch.tensor([encode(t) for t in train_tokens], dtype=torch.long)
        test_x = torch.tensor([encode(t) for t in test_tokens], dtype=torch.long)
        train_y = torch.tensor([label for label, _ in train_rows], dtype=torch.long)
        test_y = torch.tensor([label for label, _ in test_rows], dtype=torch.long)
        _done = (train_x, train_y, test_x, test_y)
    return _done


def prep(f0):
    v = _prep()
    return (v[0], v[1])


def prep_2(f0):
    v = _prep()
    return (v[2], v[3])
