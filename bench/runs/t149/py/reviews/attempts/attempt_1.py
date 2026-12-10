from collections import Counter

import torch
import torch.nn as nn

MAXLEN = 16


def read_reviews(name):
    items = []
    with open(name, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            label, text = line.split("\t", 1)
            text = text.lower()
            if text.endswith("!"):
                text = text[:-1]
            words = [w for w in text.split(" ") if w]
            items.append((int(label), words))
    return items


def encode(words, vocab):
    ids = [vocab.get(w, 1) for w in words[:MAXLEN]]
    ids += [0] * (MAXLEN - len(ids))
    return ids


class Bag(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, ids):
        return self.fc(self.emb(ids).mean(1))


def main():
    train = read_reviews("train.tsv")
    test = read_reviews("test.tsv")

    counts = Counter(w for _, words in train for w in words)
    # 0 = padding, 1 = unknown, real words from 2 upward.
    vocab = {}
    for w in sorted(counts):
        if counts[w] >= 2:
            vocab[w] = len(vocab) + 2
    vocab_size = len(vocab) + 2

    xtr = torch.tensor([encode(words, vocab) for _, words in train], dtype=torch.long)
    ytr = torch.tensor([y for y, _ in train], dtype=torch.long)
    xte = torch.tensor([encode(words, vocab) for _, words in test], dtype=torch.long)
    yte = torch.tensor([y for y, _ in test], dtype=torch.long)

    torch.manual_seed(0)
    model = Bag(vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = xtr.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        trained_logits = model(xte)
    torch.save(model.state_dict(), "model.pt")

    loaded = Bag(vocab_size)
    loaded.load_state_dict(torch.load("model.pt"))
    loaded.eval()
    with torch.no_grad():
        loaded_logits = loaded(xte)

    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    print(f"reload_diff={reload_diff}")
    test_acc = (loaded_logits.argmax(1) == yte).float().mean().item()
    print(f"test_acc={test_acc}")


if __name__ == "__main__":
    main()
