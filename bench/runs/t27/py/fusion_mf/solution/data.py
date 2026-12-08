"""Data loading for the fusion classifier.

Files: a header line, then per row 144 pixel columns p0..p143 (a 12x12 image, row-major),
6 tabular features f0..f5, label (0..4).
"""
import sys

import numpy as np
import torch

N_PIX = 144
SIDE = 12
N_FEAT = 6


def load(name):
    try:
        d = np.loadtxt(name, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    except OSError as ex:
        print(f"error: cannot read {name}: {ex}")
        sys.exit(1)
    img = torch.tensor(d[:, :N_PIX]).reshape(-1, 1, SIDE, SIDE)
    feat = torch.tensor(d[:, N_PIX:N_PIX + N_FEAT])
    label = torch.tensor(d[:, N_PIX + N_FEAT]).long()
    return img, feat, label
