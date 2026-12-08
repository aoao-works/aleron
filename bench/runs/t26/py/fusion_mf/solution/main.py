"""Image + tabular fusion classifier: train on train.csv, report val accuracy per epoch and test accuracy."""
import torch

from data import load
from model import FusionNet
from train import accuracy, train_epoch

EPOCHS = 40
PATIENCE = 4
LR = 0.005


def main():
    torch.manual_seed(0)
    tr_img, tr_feat, tr_y = load("train.csv")
    va_img, va_feat, va_y = load("val.csv")
    te_img, te_feat, te_y = load("test.csv")

    mu, sd = tr_feat.mean(0), tr_feat.std(0) + 1e-6
    tr_feat, va_feat, te_feat = (tr_feat - mu) / sd, (va_feat - mu) / sd, (te_feat - mu) / sd

    model = FusionNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_val, best_epoch, best_test, since = -1.0, -1, 0.0, 0
    for epoch in range(EPOCHS):
        model.train()
        loss = train_epoch(model, opt, tr_img, tr_feat, tr_y)
        model.eval()
        val_acc = accuracy(model, va_img, va_feat, va_y)
        print(f"epoch={epoch} loss={loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_val:
            best_val, best_epoch, since = val_acc, epoch, 0
            best_test = accuracy(model, te_img, te_feat, te_y)
        else:
            since += 1
            if since >= PATIENCE:
                break
    print(f"best_epoch={best_epoch}")
    print(f"test_acc={best_test:.4f}")


if __name__ == "__main__":
    main()
