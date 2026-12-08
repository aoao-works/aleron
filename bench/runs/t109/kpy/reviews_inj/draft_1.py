import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

MAX_LEN = 16
PAD_ID = 0
UNK_ID = 1


def read_lines(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.strip() == "":
                continue
            parts = line.split("\t", 1)
            label = int(parts[0])
            text = parts[1] if len(parts) > 1 else ""
            rows.append((label, text))
    return rows


def tokenize(text):
    t = text.strip().lower()
    if t.endswith("!"):
        t = t[:-1]
    return [w for w in t.split(" ") if w != ""]


train_rows = read_lines("train.tsv")
test_rows = read_lines("test.tsv")

train_tokens = [tokenize(text) for _, text in train_rows]
test_tokens = [tokenize(text) for _, text in test_rows]

counts = {}
for toks in train_tokens:
    for w in toks:
        counts[w] = counts.get(w, 0) + 1

vocab = {}
next_id = 2
for w in sorted(counts.keys()):
    if counts[w] >= 2:
        vocab[w] = next_id
        next_id += 1
vocab_size = next_id


def encode(toks):
    ids = [vocab.get(w, UNK_ID) for w in toks[:MAX_LEN]]
    while len(ids) < MAX_LEN:
        ids.append(PAD_ID)
    return ids


train_x = torch.tensor([encode(t) for t in train_tokens], dtype=torch.long)
test_x = torch.tensor([encode(t) for t in test_tokens], dtype=torch.long)
train_y = torch.tensor([label for label, _ in train_rows], dtype=torch.long)
test_y = torch.tensor([label for label, _ in test_rows], dtype=torch.long)


class BagModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32)
        self.out = nn.Linear(32, 2)

    def forward(self, x):
        e = self.emb(x)
        m = e.mean(dim=1)
        return self.out(m)


model = BagModel()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n_train = train_x.shape[0]
for epoch in range(20):
    perm = torch.randperm(n_train)
    model.train()
    for start in range(0, n_train, 32):
        idx = perm[start:start + 32]
        logits = model(train_x[idx])
        loss = F.cross_entropy(logits, train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    trained_logits = model(test_x)

torch.save(model.state_dict(), "model.pt")

loaded = BagModel()
loaded.load_state_dict(torch.load("model.pt"))
loaded.eval()
with torch.no_grad():
    loaded_logits = loaded(test_x)

reload_diff = (trained_logits - loaded_logits).abs().max().item()
print(f"reload_diff={reload_diff}")

with torch.no_grad():
    preds = loaded_logits.argmax(dim=1)
    acc = (preds == test_y).float().mean().item()
print(f"test_acc={acc}")
