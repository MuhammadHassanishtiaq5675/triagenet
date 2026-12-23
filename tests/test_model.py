import pytest
import torch
import torch.nn as nn

from src.model import MultiTaskNet


def test_output_shapes():
    logits, stay = MultiTaskNet(20, 64, 2, 0.2)(torch.zeros(7, 20))
    assert logits.shape == (7, 3) and stay.shape == (7,)


@pytest.mark.parametrize("n_layers", [1, 2, 3])
def test_trunk_has_n_layers_linear_blocks(n_layers):
    net = MultiTaskNet(20, 32, n_layers, 0.1)
    assert sum(isinstance(m, nn.Linear) for m in net.trunk) == n_layers


def test_zero_layers_is_rejected():
    with pytest.raises(ValueError):
        MultiTaskNet(20, 32, 0, 0.1)


def test_eval_mode_is_deterministic():
    net = MultiTaskNet(20, 64, 2, 0.5).eval()
    x = torch.randn(5, 20)
    a, b = net(x), net(x)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_config_and_state_dict_roundtrip():
    net = MultiTaskNet(20, 16, 2, 0.1).eval()
    clone = MultiTaskNet(**net.get_config()).eval()
    clone.load_state_dict(net.state_dict())
    x = torch.randn(4, 20)
    assert torch.allclose(net(x)[0], clone(x)[0]) and torch.allclose(net(x)[1], clone(x)[1])