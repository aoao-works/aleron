from collections import Counter

import torch
import torch.nn as nn

MAXLEN = 16
DIM = 32
EPOCHS = 20
BATCH = 32
LR = 0.01
PAD = 0
UNK = 1
MIN_COUNT = 2


def tokenize(text):
    text = text.strip()
    if text.endswith('!'):
        text = text[:-1]
    return text.lower().split()


def read_split(path):
    labels, token_lists = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if not line:
                continue
            label, _, text = line.partition('\t')
            labels.append(int(label))
            token_lists.append(tokenize(text))
    return labels, token_lists


def encode(tokens, vocab):
    ids = [vocab.get(w, UNK) for w in tokens[:MAXLEN]]
    ids += [PAD] * (MAXLEN - len(ids))
    return ids


class Net(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, DIM)
        self.fc = nn.Linear(DIM, 2)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))


train_labels, train_tokens = read_split('train.tsv')
test_labels, test_tokens = read_split('test.tsv')

counts = Counter(w for toks in train_tokens for w in toks)
vocab = {}
for w in sorted(w for w, c in counts.items() if c >= MIN_COUNT):
    vocab[w] = len(vocab) + 2
VOCAB_SIZE = len(vocab) + 2

X_train = torch.tensor([encode(t, vocab) for t in train_tokens], dtype=torch.long)
y_train = torch.tensor(train_labels, dtype=torch.long)
X_test = torch.tensor([encode(t, vocab) for t in test_tokens], dtype=torch.long)
y_test = torch.tensor(test_labels, dtype=torch.long)

torch.manual_seed(0)
model = Net(VOCAB_SIZE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()

n = X_train.shape[0]
model.train()
for epoch in range(EPOCHS):
    perm = torch.randperm(n)
    for i in range(0, n, BATCH):
        idx = perm[i:i + BATCH]
        optimizer.zero_grad()
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    trained_logits = model(X_test)

torch.save(model.state_dict(), 'model.pt')

loaded = Net(VOCAB_SIZE)
loaded.load_state_dict(torch.load('model.pt', map_location='cpu'))
loaded.eval()
with torch.no_grad():
    loaded_logits = loaded(X_test)

reload_diff = (trained_logits - loaded_logits).abs().max().item()
acc = (loaded_logits.argmax(dim=1) == y_test).float().mean().item()

print(f"reload_diff={reload_diff:.10g}")
print(f"test_acc={acc:.4f}")
