"""Data loading for the fusion classifier.

Files: a header line, then per row 64 pixel columns p0..p63 (an 8x8 image, row-major),
4 tabular features f0..f3, label (0..3).
"""
import sys

import numpy as np
import torch

N_PIX = 64
SIDE = 8
N_FEAT = 4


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
