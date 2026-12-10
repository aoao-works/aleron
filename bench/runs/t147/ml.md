## Machine learning in Aleron
PyTorch, with nothing to import or seed (`torch`, `nn`, `F`, `math`, `Counter`, ... are there) and less to write:
```python
d = read_csv("train.csv")                  # a float tensor of all rows and columns, without the header line; a file it
                                           # cannot read ends the program with the line `error: cannot read <path>: ...`
x, y = d[:, :6], d[:, 6].long()
model = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 4))
opt = adam(model, lr=0.01)                 # torch.optim.Adam(model.parameters(), lr=0.01); adam([a, b], lr=0.01) trains both
for epoch in range(30):
    for xb, yb in batches(x, y, size=32):                 # minibatches, in a new order every time
        loss = step(opt, F.cross_entropy(model(xb), yb))  # zero_grad, backward, step; returns loss.item()
acc = accuracy(model(x), y)                # a float: the share of rows whose argmax is right
best = copy(model)                         # a deepcopy
save_model(model, "m.pt")                  # its state_dict
load_model(best, "m.pt")
```
Write the program straight down and run `check`: it finds wrong names, shapes and types. Nothing needs working out
beforehand.
