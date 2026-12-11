import csv

import torch
from torch import nn


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [r for r in reader if r]
    x = torch.tensor([[float(v) for v in r[:-1]] for r in rows], dtype=torch.float32)
    y = torch.tensor([int(float(r[-1])) for r in rows], dtype=torch.long)
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()


x_tr, y_tr = load("train.csv")
x_va, y_va = load("val.csv")
x_te, y_te = load("test.csv")

mu = x_tr.mean(dim=0)
sd = x_tr.std(dim=0).clamp_min(1e-8)
x_tr = (x_tr - mu) / sd
x_va = (x_va - mu) / sd
x_te = (x_te - mu) / sd

torch.manual_seed(0)
gen = torch.Generator().manual_seed(0)
model = nn.Sequential(
    nn.Linear(20, 64),
    nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(64, 4),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

best_acc = -1.0
best_epoch = -1
best_state = None
for e in range(60):
    model.train()
    order = torch.randperm(len(x_tr), generator=gen)
    for i in range(0, len(x_tr), 20):
        idx = order[i:i + 20]
        opt.zero_grad()
        loss = loss_fn(model(x_tr[idx]), y_tr[idx])
        loss.backward()
        opt.step()
    va = accuracy(model, x_va, y_va)
    print(f"epoch={e} val_acc={va}")
    if va > best_acc:
        best_acc = va
        best_epoch = e
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
print(f"best_epoch={best_epoch}")
print(f"test_acc={accuracy(model, x_te, y_te)}")
