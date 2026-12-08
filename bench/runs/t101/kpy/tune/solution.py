import numpy as np
import torch
from torch import nn

train = np.loadtxt("train.csv", delimiter=",", skiprows=1)
test = np.loadtxt("test.csv", delimiter=",", skiprows=1)

def make_tensors(d):
    x = torch.tensor(d[:, :10], dtype=torch.float32)
    y = torch.tensor(d[:, 10], dtype=torch.long)
    return x, y

def standardize(x_fit, x_other):
    mean = x_fit.mean(dim=0)
    std = x_fit.std(dim=0)
    return (x_fit - mean) / std, (x_other - mean) / std

def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()

def curve(x_fit, y_fit, lr, n_epochs, x_eval, y_eval):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 3))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = x_fit.shape[0]
    accs = []
    for epoch in range(n_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, 32):
            idx = perm[start:start + 32]
            opt.zero_grad()
            loss = loss_fn(model(x_fit[idx]), y_fit[idx])
            loss.backward()
            opt.step()
        accs.append(accuracy(model, x_eval, y_eval))
    return accs

p = np.random.default_rng(0).permutation(len(train))
shuffled = train[p]
fold_id = np.arange(len(shuffled)) % 5

best_cv = -1.0
best_lr = 0.0
best_epochs = 0

for lr in [0.03, 0.003]:
    sums = np.zeros(40)
    for f in range(5):
        tr = shuffled[fold_id != f]
        va = shuffled[fold_id == f]
        x_tr, y_tr = make_tensors(tr)
        x_va, y_va = make_tensors(va)
        x_tr, x_va = standardize(x_tr, x_va)
        sums += np.array(curve(x_tr, y_tr, lr, 40, x_va, y_va))
    means = sums / 5
    for e in range(40):
        if means[e] > best_cv:
            best_cv = means[e]
            best_lr = lr
            best_epochs = e + 1

x_all, y_all = make_tensors(train)
x_test, y_test = make_tensors(test)
x_all, x_test = standardize(x_all, x_test)
final_accs = curve(x_all, y_all, best_lr, best_epochs, x_test, y_test)
test_acc = final_accs[-1]

print(f"lr={best_lr}")
print(f"epochs={best_epochs}")
print(f"test_acc={test_acc}")
