import torch
import torch.nn as nn

torch.manual_seed(0)

N = 64
C, H, W = 1, 16, 16
NUM_CLASSES = 4
STEPS = 200
LR = 0.01

X = torch.randn(N, C, H, W)
Wt = torch.randn(256, NUM_CLASSES)
y = torch.argmax(X.reshape(N, -1) @ Wt, dim=1)


model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(8, 16, kernel_size=3, padding=0),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 3 * 3, NUM_CLASSES),
)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()

for step in range(STEPS):
    optimizer.zero_grad()
    logits = model(X)
    loss = loss_fn(logits, y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    preds = torch.argmax(model(X), dim=1)
    acc = (preds == y).float().mean().item()

print(f"acc={acc}")
