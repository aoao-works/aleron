# Written by `kata from-python` from solution.py: the statements before the model,
# which use Python values Kata does not have (strings, lists, dicts), run here; Kata calls prep().
from collections import Counter
import torch
import torch.nn as nn
LENGTH = 16
DIM = 32
PAD = 0
UNK = 1
def read_rows(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if line == '':
                continue
            label, text = line.split('\t', 1)
            rows.append((int(label), text))
    return rows
def tokens_of(text):
    text = text.lower()
    if text.endswith('!'):
        text = text[:-1]
    return text.split(' ')
class Reviews(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, DIM)
        self.out = nn.Linear(DIM, 2)

    def forward(self, x):
        h = self.emb(x).mean(dim=1)
        return self.out(h)
def encode(tokens, vocab):
    ids = [vocab.get(w, UNK) for w in tokens[:LENGTH]]
    while len(ids) < LENGTH:
        ids.append(PAD)
    return ids
def main():
    train_rows = read_rows('train.tsv')
    test_rows = read_rows('test.tsv')
    counts = Counter()
    for _, text in train_rows:
        counts.update(tokens_of(text))
    vocab = {}
    for word, n in counts.items():
        if n >= 2:
            vocab[word] = len(vocab) + 2
    vocab_size = len(vocab) + 2
    train_x = torch.tensor([encode(tokens_of(t), vocab) for _, t in train_rows], dtype=torch.long)
    train_y = torch.tensor([y for y, _ in train_rows], dtype=torch.long)
    test_x = torch.tensor([encode(tokens_of(t), vocab) for _, t in test_rows], dtype=torch.long)
    test_y = torch.tensor([y for y, _ in test_rows], dtype=torch.long)
    model = Reviews(vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    n_train = train_x.shape[0]
    for epoch in range(20):
        order = torch.randperm(n_train)
        for start in range(0, n_train, 32):
            idx = order[start:start + 32]
            optimizer.zero_grad()
            loss = loss_fn(model(train_x[idx]), train_y[idx])
            loss.backward()
            optimizer.step()
    torch.save(model.state_dict(), 'model.pt')
    model.eval()
    with torch.no_grad():
        trained_logits = model(test_x)
    loaded = Reviews(vocab_size)
    loaded.load_state_dict(torch.load('model.pt'))
    loaded.eval()
    with torch.no_grad():
        loaded_logits = loaded(test_x)
    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    print(f'reload_diff={reload_diff}')
    preds = loaded_logits.argmax(dim=1)
    test_acc = (preds == test_y).float().mean().item()
    print(f'test_acc={test_acc}')


def prep():
    train_rows = read_rows('train.tsv')
    test_rows = read_rows('test.tsv')
    counts = Counter()
    for _, text in train_rows:
        counts.update(tokens_of(text))
    vocab = {}
    for word, n in counts.items():
        if n >= 2:
            vocab[word] = len(vocab) + 2
    vocab_size = len(vocab) + 2
    train_x = torch.tensor([encode(tokens_of(t), vocab) for _, t in train_rows], dtype=torch.long)
    train_y = torch.tensor([y for y, _ in train_rows], dtype=torch.long)
    test_x = torch.tensor([encode(tokens_of(t), vocab) for _, t in test_rows], dtype=torch.long)
    test_y = torch.tensor([y for y, _ in test_rows], dtype=torch.long)
    return (train_x, train_y, test_x, test_y)
