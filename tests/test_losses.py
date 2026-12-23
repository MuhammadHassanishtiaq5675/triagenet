import pytest
import torch
import torch.nn.functional as F

from src.losses import class_weights, masked_huber, total_loss

NAN = float("nan")


def test_class_weights_power_zero_is_all_ones():
    assert torch.allclose(class_weights([0, 0, 1, 2], 0.0), torch.ones(3))


def test_class_weights_power_one_is_balanced():
    # counts 2,1,1 ; N=4 ; K=3 -> N/(K*n_c) = 4/6, 4/3, 4/3
    w = class_weights([0, 0, 1, 2], 1.0)
    assert torch.allclose(w, torch.tensor([4 / 6, 4 / 3, 4 / 3]), atol=1e-6)


def test_masked_huber_ignores_nan_targets():
    pred = torch.tensor([0.0, 5.0, 1.0])
    target = torch.tensor([0.0, NAN, 3.0])
    expected = F.huber_loss(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 3.0]), delta=1.0)
    assert torch.isclose(masked_huber(pred, target), expected)


def test_masked_huber_all_nan_is_zero_with_clean_gradient():
    pred = torch.tensor([1.0, 2.0], requires_grad=True)
    loss = masked_huber(pred, torch.tensor([NAN, NAN]))
    loss.backward()
    assert loss.item() == 0.0 and not torch.isnan(pred.grad).any()


def test_total_loss_three_variants():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    y = torch.tensor([0, 1])
    stay, z, w = torch.tensor([0.0, 1.0]), torch.tensor([0.5, 0.0]), torch.ones(3)
    ce = F.cross_entropy(logits, y, weight=w)
    hub = F.huber_loss(stay, z, delta=1.0)
    both, _, _ = total_loss(logits, stay, y, z, w, 2.0, True, True)
    only_t, _, _ = total_loss(logits, stay, y, z, w, 2.0, True, False)
    only_s, _, _ = total_loss(logits, stay, y, z, w, 2.0, False, True)
    assert torch.isclose(both, ce + 2.0 * hub)
    assert torch.isclose(only_t, ce)
    assert torch.isclose(only_s, hub)


def test_total_loss_needs_at_least_one_task():
    with pytest.raises(ValueError):
        total_loss(torch.zeros(1, 3), torch.zeros(1), torch.zeros(1, dtype=torch.long),
                   torch.zeros(1), torch.ones(3), 1.0, False, False)