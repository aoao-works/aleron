# PyTorch → Aleron dictionary
PyTorch itself works in a `.ale` file (`aleron guide ml`). This page is for the strict style with braces, `fn` and `let`.
```
torch.manual_seed(0); import ...                → nothing (models and random fns take seed=)
class Net(nn.Module): self.fc = nn.Linear(16, 32) → model Net { fc: Linear(16 -> 32) }   (fields: layers or models `b1: Block`)
def forward(self, x): return self.fc(x)          → fn forward(self, x) { self.fc(x) }   (inside the model; other fns too)
model = Net(); model(x); self.block(h)           → let m = Net(seed=0); m(x); self.block(h)
nn.LayerNorm(32) nn.Embedding(10, 32) nn.Dropout(0.1) → LayerNorm(32) Embedding(10 -> 32) Dropout(0.1)
nn.Conv2d(1, 4, 3, stride=1, padding=1) nn.MaxPool2d(2) → Conv2d(1 -> 4, k=3, stride=1, pad=1) MaxPool2d(2)
F.relu gelu tanh sigmoid exp log sqrt abs (x)    → relu gelu tanh sigmoid exp log sqrt abs (x)   (exp/log/sqrt also on numbers)
np.loadtxt("train.csv", delimiter=",", skiprows=1) → let d = read_csv("train.csv", cols=65, header=true)?
X = d[:, :64]; y = d[:, 64].long()               → let x = d[:, 0:64]; let y = cast(d[:, 64], i64)
x[a:b], x[k:], x[:, i], x[:, :, a:b], x[idx]     → same; x[idx] with an i64 index tensor: take(x, idx)
x[folds != k] (a bool mask); torch.arange(n)    → select(x, folds != k); arange(n)
len(x), x.shape[0]; x.shape                      → rows(x); shape(x) (a Str for printing)
x.view(-1, 8, 8), x.reshape(n, 4, 16), x.flatten(1) → x.reshape([-1, 8, 8]), x.reshape([-1, 4, 16]), flatten(x)
x.permute(0, 2, 1, 3), x.transpose(1, 2)         → x.transpose(1, 2)   (swaps two axes; chain for more)
q @ k.transpose(-2, -1) / math.sqrt(16)          → q @ k.transpose(-2, -1) / 4.0
torch.cat([a, b], dim=1)                         → concat([a, b], dim=1)
torch.stack([a, b], dim=1)  (a, b: [N, 16])      → concat([a.reshape([-1, 1, 16]), b.reshape([-1, 1, 16])], dim=1)
x.mean(0), x.std(0), x.sum(), x.max(dim=1).values → x.mean(dim=0), x.std(dim=0), x.sum(), max(x, dim=1)
x.sum().item(), float(t)                         → item(sum(x)), item(t)
F.softmax(s, dim=-1), F.log_softmax, x.argmax(dim=1) → softmax(s, dim=-1), log_softmax(s, dim=-1), argmax(x, dim=1)
torch.randn(5, 4), torch.randint(0, 3, (5,)), torch.zeros(5, 4) → randn([5, 4], seed=1), randint([5], 0, 3, seed=2), zeros([5, 4])
idx = torch.randperm(n); d[idx[:480]], d[idx[480:]] → let sh = shuffle(d, seed=0); sh[:480], sh[480:]   (randperm(n, seed=0) exists)
DataLoader(TensorDataset(x, y), batch_size=50, shuffle=True) → for (xb, yb) in batches((x, y), size=50, seed=epoch) { }
opt = torch.optim.Adam(model.parameters(), lr=0.003) (SGD) → let opt = adam(m, lr=0.003) (sgd)
opt.zero_grad(); loss = F.cross_entropy(model(xb), yb); loss.backward(); opt.step() → step(opt, cross_entropy(m(xb), yb))
F.mse_loss(p, t); loss.item()                    → mse(p, t); step(...) returns the loss as a Float
model.eval(); with torch.no_grad():              → nothing (automatic)
(logits.argmax(1) == y).float().mean().item()   → accuracy(logits, y)
best = copy.deepcopy(model.state_dict()); model.load_state_dict(best) → var best_m = copy(m); best_m = copy(m); then use best_m
torch.save(model.state_dict(), p); load          → save_model(m, "m.npz")?; let m2 = load_model(Net, "m.npz")?
for epoch in range(20):  for lr in [0.03, 0.003]: → for e in 0..20 { }  for lr in [0.03, 0.003] { }
best = -1; ... best = acc                        → var best = -1.0; ... best = acc   (`let` cannot change)
x = f(x)  (rebinding a name)                     → let x2 = f(x)   (one name, one meaning per fn)
print(f"acc={acc:.4f}"), str(n)                  → print("acc={acc}"), str(n)   (no format specs)
2 where a float is meant; float(n); int(f)       → 2.0; float(n); int(f)   (no implicit conversions)
x.float(), y.long()                              → cast(x, f32), cast(y, i64)
def f(a, b): return a, b;  p, q = f(a, b)        → fn f(a, b) { (a, b) }   let (p, q) = f(a, b)   (no `t[0]` / `t.0`)
try: d = load(p) except: ...                     → read_csv / load_model / read_file / write_file / http_get return a Result:
                                                   `r?` returns the err from the fn (from main: prints it, exit 1); a fn using `?` ends with ok(value)
```
