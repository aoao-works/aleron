from collections import Counter

import torch
import torch.nn as nn

PAD = 0
UNK = 1
MAXLEN = 16


def read_file(path):
    labels, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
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
    return [w for w in text.split(" ") if w]


train_labels, train_texts = read_file("train.tsv")
test_labels, test_texts = read_file("test.tsv")

train_tokens = [tokenize(t) for t in train_texts]
test_tokens = [tokenize(t) for t in test_texts]

counts = Counter(w for toks in train_tokens for w in toks)
vocab = {}
for word, c in counts.items():
    if c >= 2:
        vocab[word] = len(vocab) + 2  # 0 = pad, 1 = unk
vocab_size = len(vocab) + 2


def encode(tokens_list):
    out = []
    for toks in tokens_list:
        ids = [vocab.get(w, UNK) for w in toks[:MAXLEN]]
        ids = ids + [PAD] * (MAXLEN - len(ids))
        out.append(ids)
    return torch.tensor(out, dtype=torch.long)


X_train = encode(train_tokens)
X_test = encode(test_tokens)
y_train = torch.tensor(train_labels, dtype=torch.long)
y_test = torch.tensor(test_labels, dtype=torch.long)


class ReviewNet(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.head = nn.Linear(32, 2)

    def forward(self, x):
        return self.head(self.emb(x).mean(dim=1))


torch.manual_seed(0)
model = ReviewNet(vocab_size)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
n = X_train.shape[0]
batch = 32

for epoch in range(20):
    perm = torch.randperm(n)
    for start in range(0, n, batch):
        idx = perm[start:start + batch]
        opt.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        opt.step()

model.eval()
with torch.no_grad():
    logits_trained = model(X_test)

torch.save(model.state_dict(), "model.pt")

loaded = ReviewNet(vocab_size)
loaded.load_state_dict(torch.load("model.pt"))
loaded.eval()
with torch.no_grad():
    logits_loaded = loaded(X_test)
    reload_diff = (logits_trained - logits_loaded).abs().max().item()
    pred = logits_loaded.argmax(dim=1)
    test_acc = (pred == y_test).float().mean().item()

print(f"reload_diff={reload_diff}")
print(f"test_acc={test_acc}")
