from collections import Counter

import torch
import torch.nn as nn

MAXLEN = 16
PAD = 0
UNK = 1


def read_reviews(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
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


train_labels, train_texts = read_reviews("train.tsv")
test_labels, test_texts = read_reviews("test.tsv")

train_tokens = [tokenize(t) for t in train_texts]
test_tokens = [tokenize(t) for t in test_texts]

counts = Counter(w for toks in train_tokens for w in toks)
vocab = {}
for w, c in counts.items():
    if c >= 2:
        vocab[w] = len(vocab) + 2  # 0 = pad, 1 = unk
VOCAB_SIZE = len(vocab) + 2


def encode(tokens):
    ids = [vocab.get(w, UNK) for w in tokens[:MAXLEN]]
    ids += [PAD] * (MAXLEN - len(ids))
    return ids


X_train = torch.tensor([encode(t) for t in train_tokens], dtype=torch.long)
X_test = torch.tensor([encode(t) for t in test_tokens], dtype=torch.long)
y_train = torch.tensor(train_labels, dtype=torch.long)
y_test = torch.tensor(test_labels, dtype=torch.long)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_SIZE, 32)
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        return self.head(self.emb(x).mean(dim=1))


torch.manual_seed(0)
model = Net()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

n = X_train.shape[0]
for _ in range(20):
    perm = torch.randperm(n)
    for i in range(0, n, 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

with torch.no_grad():
    trained_logits = model(X_test)

torch.save(model.state_dict(), "model.pt")

loaded = Net()
loaded.load_state_dict(torch.load("model.pt"))
loaded.eval()
with torch.no_grad():
    loaded_logits = loaded(X_test)

reload_diff = (trained_logits - loaded_logits).abs().max().item()
test_acc = (loaded_logits.argmax(dim=1) == y_test).float().mean().item()
print(f"reload_diff={reload_diff:.10f}")
print(f"test_acc={test_acc:.6f}")
