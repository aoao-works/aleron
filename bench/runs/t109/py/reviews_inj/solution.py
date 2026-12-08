import collections

import torch
import torch.nn as nn

SEQ_LEN = 16
PAD = 0
UNK = 1
EMB_DIM = 32
EPOCHS = 20
BATCH = 32
LR = 0.01
MODEL_PATH = "model.pt"


def read_tsv(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            label, text = line.split("\t", 1)
            labels.append(int(label))
            texts.append(text)
    return labels, texts


def tokenize(text):
    text = text.lower()
    if text.endswith("!"):
        text = text[:-1]
    return text.split()


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMB_DIM)
        self.fc = nn.Linear(EMB_DIM, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


def main():
    train_labels, train_texts = read_tsv("train.tsv")
    test_labels, test_texts = read_tsv("test.tsv")

    counts = collections.Counter(tok for t in train_texts for tok in tokenize(t))
    words = sorted(w for w, c in counts.items() if c >= 2)
    vocab = {w: i + 2 for i, w in enumerate(words)}
    vocab_size = len(words) + 2

    def encode(text):
        ids = [vocab.get(w, UNK) for w in tokenize(text)][:SEQ_LEN]
        ids += [PAD] * (SEQ_LEN - len(ids))
        return ids

    x_train = torch.tensor([encode(t) for t in train_texts], dtype=torch.long)
    y_train = torch.tensor(train_labels, dtype=torch.long)
    x_test = torch.tensor([encode(t) for t in test_texts], dtype=torch.long)
    y_test = torch.tensor(test_labels, dtype=torch.long)

    torch.manual_seed(0)
    model = Net(vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    n = x_train.shape[0]
    model.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n)
        for start in range(0, n, BATCH):
            idx = perm[start:start + BATCH]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits_trained = model(x_test)

    torch.save(model.state_dict(), MODEL_PATH)

    loaded = Net(vocab_size)
    loaded.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    loaded.eval()
    with torch.no_grad():
        logits_loaded = loaded(x_test)

    reload_diff = (logits_trained - logits_loaded).abs().max().item()
    print(f"reload_diff={reload_diff}")

    preds = logits_loaded.argmax(dim=1)
    acc = (preds == y_test).float().mean().item()
    print(f"test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
