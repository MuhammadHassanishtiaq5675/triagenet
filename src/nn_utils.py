"""src/nn_utils.py - small PyTorch helpers: seeding, tensors, DataLoader.

Why this file exists: results must be reproducible (master 8.2). Same seed -> same numbers.
"""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed):
    """Seed python, numpy and torch, and use ONE CPU thread (identical float results every run)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def to_tensors(X, y, z):
    """numpy -> torch. X float32, y int64 (class ids), z float32 (standardised log-stay, NaN allowed)."""
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32))
    y_t = torch.as_tensor(np.asarray(y, dtype=np.int64))
    z_t = torch.as_tensor(np.asarray(z, dtype=np.float32))
    return X_t, y_t, z_t


def make_loader(X_t, y_t, z_t, batch_size, shuffle, seed):
    """DataLoader with its OWN seeded generator, so the shuffling order is reproducible."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(TensorDataset(X_t, y_t, z_t), batch_size=batch_size,
                      shuffle=shuffle, generator=generator)