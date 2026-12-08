from collections import Counter

import torch
import torch.nn as nn

MAXLEN = 16
PAD = 0
UNK = 1


def read_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            label, text = line.split("\t", 1)
            rows.append((int(label), text))
    return rows


def tokens(text):
    t = text.lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split()


def encode(toks, vocab):
    ids = [vocab.get(w, UNK) for w in toks[:MAXLEN]]
    ids += [PAD] * (MAXLEN - len(ids))
    return ids


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def main():
    train = read_tsv("train.tsv")
    test = read_tsv("test.tsv")
    train_toks = [tokens(t) for _, t in train]
    test_toks = [tokens(t) for _, t in test]

    counts = Counter(w for toks in train_toks for w in toks)
    vocab = {}
    for w in sorted(w for w, c in counts.items() if c >= 2):
        vocab[w] = len(vocab) + 2
    vocab_size = len(vocab) + 2

    X_train = torch.tensor([encode(t, vocab) for t in train_toks], dtype=torch.long)
    y_train = torch.tensor([label for label, _ in train], dtype=torch.long)
    X_test = torch.tensor([encode(t, vocab) for t in test_toks], dtype=torch.long)
    y_test = torch.tensor([label for label, _ in test], dtype=torch.long)

    torch.manual_seed(0)
    model = Net(vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    n = X_train.shape[0]
    for _epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

    torch.save(model.state_dict(), "model.pt")
    loaded = Net(vocab_size)
    loaded.load_state_dict(torch.load("model.pt"))

    model.eval()
    loaded.eval()
    with torch.no_grad():
        logits_a = model(X_test)
        logits_b = loaded(X_test)
        diff = (logits_a - logits_b).abs().max().item()
        pred = logits_b.argmax(dim=1)
        acc = (pred == y_test).float().mean().item()

    print(f"reload_diff={diff}")
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
