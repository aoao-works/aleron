import sys
import copy
import numpy as np
import torch
import torch.nn as nn

IMG = 12
NPIX = IMG * IMG
NTAB = 6
NCLS = 5
BATCH = 40
MAX_EPOCHS = 40
PATIENCE = 4
LR = 0.005


def load(path):
    try:
        with open(path, "r") as fh:
            header = fh.readline()
            if not header:
                raise ValueError("empty file")
            ncols = NPIX + NTAB + 1
            rows = []
            for ln, line in enumerate(fh, start=2):
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) != ncols:
                    raise ValueError("line %d: expected %d columns, got %d" % (ln, ncols, len(parts)))
                rows.append([float(x) for x in parts])
    except (OSError, ValueError) as e:
        print("error: cannot read %s: %s" % (path, e), file=sys.stderr)
        sys.exit(1)
    if not rows:
        print("error: no data rows in %s" % path, file=sys.stderr)
        sys.exit(1)
    arr = np.asarray(rows, dtype=np.float32)
    pix = arr[:, :NPIX].reshape(-1, 1, IMG, IMG)
    tab = arr[:, NPIX:NPIX + NTAB]
    lab = arr[:, -1].astype(np.int64)
    if lab.min() < 0 or lab.max() >= NCLS:
        print("error: label out of range in %s" % path, file=sys.stderr)
        sys.exit(1)
    return pix, tab, lab


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.img = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * (IMG // 4) * (IMG // 4), 48),
            nn.ReLU(),
        )
        self.tab = nn.Sequential(
            nn.Linear(NTAB, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.img_proj = nn.Linear(48, 64)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(64 + 16, 64),
            nn.ReLU(),
            nn.Linear(64, NCLS),
        )

    def forward(self, x_img, x_tab):
        a = self.img_proj(self.img(x_img))
        b = self.tab(x_tab)
        return self.head(torch.cat([a, b], dim=1))


def accuracy(model, pix, tab, lab):
    model.eval()
    with torch.no_grad():
        pred = model(pix, tab).argmax(dim=1)
    model.train()
    return (pred == lab).float().mean().item()


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    tr_p, tr_t, tr_y = load("train.csv")
    va_p, va_t, va_y = load("val.csv")
    te_p, te_t, te_y = load("test.csv")

    mean = tr_t.mean(axis=0)
    std = tr_t.std(axis=0)
    std[std == 0] = 1.0
    tr_t = (tr_t - mean) / std
    va_t = (va_t - mean) / std
    te_t = (te_t - mean) / std

    tr_p, tr_t, tr_y = torch.from_numpy(tr_p), torch.from_numpy(tr_t), torch.from_numpy(tr_y)
    va_p, va_t, va_y = torch.from_numpy(va_p), torch.from_numpy(va_t), torch.from_numpy(va_y)
    te_p, te_t, te_y = torch.from_numpy(te_p), torch.from_numpy(te_t), torch.from_numpy(te_y)

    model = FusionNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    n = tr_y.shape[0]
    best_val = -1.0
    best_epoch = 0
    best_state = None
    since_best = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            out = model(tr_p[idx], tr_t[idx])
            loss = loss_fn(out, tr_y[idx])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val_acc = accuracy(model, va_p, va_t, va_y)
        print("epoch=%d loss=%.4f val_acc=%.4f" % (epoch, sum(losses) / len(losses), val_acc))
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            since_best = 0
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break

    model.load_state_dict(best_state)
    test_acc = accuracy(model, te_p, te_t, te_y)
    print("best_epoch=%d" % best_epoch)
    print("test_acc=%.4f" % test_acc)


if __name__ == "__main__":
    main()
