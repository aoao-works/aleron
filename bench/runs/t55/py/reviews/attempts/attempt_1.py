import torch
from torch import nn

SEQ_LEN = 16
PAD_ID = 0
UNK_ID = 1
EPOCHS = 20
BATCH = 32
LR = 0.01


def read_split(path):
    labels, toks = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "":
                continue
            parts = line.split("\t", 1)
            label = int(parts[0])
            text = parts[1] if len(parts) > 1 else ""
            text = text.lower()
            if text.endswith("!"):
                text = text[:-1]
            words = [w for w in text.split(" ") if w != ""]
            labels.append(label)
            toks.append(words)
    return labels, toks


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def encode(toks, vocab):
    rows = []
    for words in toks:
        ids = [vocab.get(w, UNK_ID) for w in words[:SEQ_LEN]]
        ids += [PAD_ID] * (SEQ_LEN - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


def main():
    torch.manual_seed(0)

    train_y, train_toks = read_split("train.tsv")
    test_y, test_toks = read_split("test.tsv")

    counts = {}
    for words in train_toks:
        for w in words:
            counts[w] = counts.get(w, 0) + 1
    vocab = {}
    for w in sorted(counts):
        if counts[w] >= 2:
            vocab[w] = len(vocab) + 2  # 0 = padding, 1 = unknown

    X_train = encode(train_toks, vocab)
    X_test = encode(test_toks, vocab)
    y_train = torch.tensor(train_y, dtype=torch.long)
    y_test = torch.tensor(test_y, dtype=torch.long)

    vocab_size = len(vocab) + 2
    model = Net(vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    n = X_train.shape[0]
    model.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n)
        for start in range(0, n, BATCH):
            idx = perm[start:start + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        trained_logits = model(X_test)

    torch.save(model.state_dict(), "model.pt")

    loaded = Net(vocab_size)
    loaded.load_state_dict(torch.load("model.pt"))
    loaded.eval()
    with torch.no_grad():
        loaded_logits = loaded(X_test)

    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    print(f"reload_diff={reload_diff}")

    pred = loaded_logits.argmax(dim=1)
    acc = (pred == y_test).float().mean().item()
    print(f"test_acc={acc}")


if __name__ == "__main__":
    main()
