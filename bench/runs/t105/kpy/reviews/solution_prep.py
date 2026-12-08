# Written by `kata from-python` from solution.py: the statements before the model,
# which use Python values Kata does not have (strings, lists, dicts), run here once; Kata calls
# the functions below with the data files each value comes from.
import collections
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
PAD = 0
UNK = 1
L = 16
def read_file(path):
    try:
        f = open(path, encoding='utf-8')
        text = f.read()
        f.close()
    except OSError:
        print(f'error: cannot read {path}')
        sys.exit(1)
    return text
def split_lines(text):
    lines = []
    for line in text.split('\n'):
        if line.strip() != '':
            lines.append(line.strip())
    return lines
def words(text):
    t = text.strip().lower()
    if t.endswith('!'):
        t = t[:-1]
    return t.split()
def build_vocab(lines):
    counts = collections.Counter()
    for line in lines:
        parts = line.split('\t')
        counts.update(words(parts[1]))
    vocab = {}
    for w in counts:
        if counts[w] >= 2:
            vocab[w] = len(vocab) + 2
    return vocab
def encode(lines, vocab):
    xs = []
    ys = []
    for line in lines:
        parts = line.split('\t')
        ys.append(int(parts[0]))
        ids = []
        for w in words(parts[1]):
            ids.append(vocab.get(w, UNK))
        ids = ids[:L]
        while len(ids) < L:
            ids.append(PAD)
        xs.append(ids)
    return (torch.tensor(xs).long(), torch.tensor(ys).long())
class Bag(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        h = self.emb(x)
        h = h.mean(dim=1)
        return self.fc(h)
def train(model, x, y):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
    for epoch in range(20):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
def main():
    train_lines = split_lines(read_file('train.tsv'))
    test_lines = split_lines(read_file('test.tsv'))
    vocab = build_vocab(train_lines)
    vocab_size = len(vocab) + 2
    x_tr, y_tr = encode(train_lines, vocab)
    x_te, y_te = encode(test_lines, vocab)
    model = Bag(vocab_size)
    train(model, x_tr, y_tr)
    torch.save(model.state_dict(), 'model.pt')
    model.eval()
    with torch.no_grad():
        logits_a = model(x_te)
    back = Bag(vocab_size)
    back.load_state_dict(torch.load('model.pt'))
    back.eval()
    with torch.no_grad():
        logits_b = back(x_te)
    diff = (logits_a - logits_b).abs().max().item()
    print(f'reload_diff={diff:.6f}')
    acc = (logits_b.argmax(1) == y_te).float().mean().item()
    print(f'test_acc={acc:.6f}')

_done = None


def _prep():
    global _done
    if _done is None:
        train_lines = split_lines(read_file('train.tsv'))
        test_lines = split_lines(read_file('test.tsv'))
        vocab = build_vocab(train_lines)
        vocab_size = len(vocab) + 2
        x_tr, y_tr = encode(train_lines, vocab)
        x_te, y_te = encode(test_lines, vocab)
        _done = (x_tr, y_tr, x_te, y_te)
    return _done


def prep(f0):
    v = _prep()
    return (v[0], v[1])


def prep_2(f0):
    v = _prep()
    return (v[2], v[3])
