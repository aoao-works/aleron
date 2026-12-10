from collections import Counter

import torch
import torch.nn as nn

PAD = 0
UNK = 1
MAXLEN = 16


def tokenize(text):
    t = text.lower()
    if t.endswith("!"):
        t = t[:-1]
    return t.split()


def read_reviews(name):
    rows = []
    with open(name, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            label, text = line.split("\t", 1)
            rows.append((int(label), tokenize(text)))
    return rows


class Sentiment(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def encode(tokens, vocab):
    ids = [vocab.get(w, UNK) for w in tokens[:MAXLEN]]
    ids += [PAD] * (MAXLEN - len(ids))
    return ids


def main():
    train = read_reviews("train.tsv")
    test = read_reviews("test.tsv")

    counts = Counter(w for _, toks in train for w in toks)
    vocab = {}
    for w, c in counts.items():
        if c >= 2:
            vocab[w] = len(vocab) + 2
    vocab_size = len(vocab) + 2

    Xtr = torch.tensor([encode(t, vocab) for _, t in train], dtype=torch.long)
    ytr = torch.tensor([l for l, _ in train], dtype=torch.long)
    Xte = torch.tensor([encode(t, vocab) for _, t in test], dtype=torch.long)
    yte = torch.tensor([l for l, _ in test], dtype=torch.long)

    torch.manual_seed(0)
    model = Sentiment(vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits_trained = model(Xte)
    torch.save(model.state_dict(), "model.pt")

    loaded = Sentiment(vocab_size)
    loaded.load_state_dict(torch.load("model.pt"))
    loaded.eval()
    with torch.no_grad():
        logits_loaded = loaded(Xte)

    reload_diff = (logits_trained - logits_loaded).abs().max().item()
    print(f"reload_diff={reload_diff}")
    pred = logits_loaded.argmax(dim=1)
    print(f"test_acc={(pred == yte).float().mean().item()}")


if __name__ == "__main__":
    main()
