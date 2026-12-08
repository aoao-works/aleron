"""One epoch of minibatch training."""
import torch
import torch.nn.functional as F

BATCH = 40


def accuracy(model, img, feat, y):
    with torch.no_grad():
        return (model(img, feat).argmax(1) == y).float().mean().item()


def train_epoch(model, opt, img, feat, y):
    perm = torch.randperm(len(y))
    total, nb = 0.0, 0
    for i in range(0, len(y) - BATCH + 1, BATCH):
        idx = perm[i:i + BATCH]
        loss = F.cross_entropy(model(img[idx], feat[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
        nb += 1
    return total / nb
