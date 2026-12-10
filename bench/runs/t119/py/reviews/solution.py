from collections import Counter

import torch
import torch.nn as nn

PAD = 0
UNK = 1
MAXLEN = 16


def read_tsv(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            label, _, text = line.partition("\t")
            labels.append(int(label))
            texts.append(tokenize(text))
    return labels, texts


def tokenize(text):
    text = text.strip().lower()
    if text.endswith("!"):
        text = text[:-1]
    return text.split()


def encode(tokens, vocab):
    ids = [vocab.get(w, UNK) for w in tokens[:MAXLEN]]
    ids += [PAD] * (MAXLEN - len(ids))
    return ids


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def accuracy(logits, y):
    return (logits.argmax(dim=1) == y).float().mean().item()


def main():
    train_labels, train_tokens = read_tsv("train.tsv")
    test_labels, test_tokens = read_tsv("test.tsv")

    counts = Counter(w for toks in train_tokens for w in toks)
    words = sorted(w for w, c in counts.items() if c >= 2)
    vocab = {w: i + 2 for i, w in enumerate(words)}
    vocab_size = len(words) + 2

    Xtr = torch.tensor([encode(t, vocab) for t in train_tokens], dtype=torch.long)
    ytr = torch.tensor(train_labels, dtype=torch.long)
    Xte = torch.tensor([encode(t, vocab) for t in test_tokens], dtype=torch.long)
    yte = torch.tensor(test_labels, dtype=torch.long)

    torch.manual_seed(0)
    model = Net(vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr.shape[0]
    for _ in range(20):
        perm = torch.randperm(n)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        trained_logits = model(Xte)

    torch.save(model.state_dict(), "model.pt")

    loaded = Net(vocab_size)
    loaded.load_state_dict(torch.load("model.pt"))
    loaded.eval()
    with torch.no_grad():
        loaded_logits = loaded(Xte)

    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    print(f"reload_diff={reload_diff}")
    print(f"test_acc={accuracy(loaded_logits, yte)}")


main()
