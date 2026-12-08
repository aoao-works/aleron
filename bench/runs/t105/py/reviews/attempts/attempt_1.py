import random
from collections import Counter

import torch
import torch.nn as nn

MAXLEN = 16
EMB_DIM = 32
PAD = 0
UNK = 1


def tokenize(text):
    t = text.lower().strip()
    if t.endswith("!"):
        t = t[:-1].rstrip()
    return t.split()


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            label, text = line.split("\t", 1)
            rows.append((int(label), tokenize(text)))
    return rows


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM)
        self.fc = nn.Linear(EMB_DIM, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def main():
    random.seed(0)
    torch.manual_seed(0)

    train = read_rows("train.tsv")
    test = read_rows("test.tsv")

    counts = Counter()
    for _, toks in train:
        counts.update(toks)
    words = sorted(w for w, c in counts.items() if c >= 2)
    vocab = {w: i + 2 for i, w in enumerate(words)}
    vocab_size = len(words) + 2

    def encode(toks):
        ids = [vocab.get(w, UNK) for w in toks][:MAXLEN]
        ids += [PAD] * (MAXLEN - len(ids))
        return ids

    X_train = torch.tensor([encode(t) for _, t in train], dtype=torch.long)
    y_train = torch.tensor([l for l, _ in train], dtype=torch.long)
    X_test = torch.tensor([encode(t) for _, t in test], dtype=torch.long)
    y_test = torch.tensor([l for l, _ in test], dtype=torch.long)

    model = Net(vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    n = X_train.shape[0]

    for epoch in range(20):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        trained_logits = model(X_test)

    torch.save(model.state_dict(), "model.pt")

    loaded = Net(vocab_size)
    loaded.load_state_dict(torch.load("model.pt", weights_only=True))
    loaded.eval()
    with torch.no_grad():
        loaded_logits = loaded(X_test)

    diff = (trained_logits - loaded_logits).abs().max().item()
    print(f"reload_diff={diff}")

    pred = loaded_logits.argmax(dim=1)
    correct = int((pred == y_test).sum().item())
    acc = correct / len(y_test)
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
