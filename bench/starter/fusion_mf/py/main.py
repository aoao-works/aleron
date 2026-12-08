"""Image + tabular fusion classifier: train on train.csv, report val accuracy per epoch and test accuracy."""
import torch

from data import load
from model import FusionNet
from train import accuracy, train_epoch

EPOCHS = 20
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
    for epoch in range(EPOCHS):
        loss = train_epoch(model, opt, tr_img, tr_feat, tr_y)
        print(f"epoch={epoch} loss={loss:.4f} val_acc={accuracy(model, va_img, va_feat, va_y):.4f}")
    print(f"test_acc={accuracy(model, te_img, te_feat, te_y):.4f}")


if __name__ == "__main__":
    main()
