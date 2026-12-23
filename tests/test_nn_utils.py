import numpy as np
import torch

from src.nn_utils import make_loader, set_seed, to_tensors


def test_set_seed_gives_same_random_numbers():
    set_seed(42)
    a = torch.rand(5)
    set_seed(42)
    b = torch.rand(5)
    assert torch.equal(a, b)


def test_to_tensors_dtypes_and_nan_kept():
    X_t, y_t, z_t = to_tensors(np.zeros((4, 3)), [0, 1, 2, 1], [0.5, np.nan, 1.0, -1.0])
    assert X_t.dtype == torch.float32 and y_t.dtype == torch.int64 and z_t.dtype == torch.float32
    assert torch.isnan(z_t[1])


def _order(seed):
    X = np.arange(20, dtype=float).reshape(10, 2)
    X_t, y_t, z_t = to_tensors(X, np.zeros(10, dtype=int), np.zeros(10))
    return [xb[:, 0].tolist() for xb, _, _ in make_loader(X_t, y_t, z_t, 4, True, seed)]


def test_loader_same_seed_same_order_other_seed_other_order():
    assert _order(1) == _order(1)
    assert _order(1) != _order(2)


def test_loader_batch_sizes():
    sizes = [len(b) for b in _order(1)]
    assert sizes == [4, 4, 2]