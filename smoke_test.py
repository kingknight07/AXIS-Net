"""Exercise both inference paths on CPU without downloading data or weights."""
import torch
from study import AXISNet, parse_args


@torch.inference_mode()
def test_routing():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = AXISNet(4, {}, "AXIS", pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    full = model(x)
    early, final = model._exits
    assert full.shape == early.shape == (1, 4)
    assert torch.isfinite(full).all() and torch.isfinite(early).all()
    torch.testing.assert_close(full, final)
    model.exit_tau = 0.0
    torch.testing.assert_close(model(x), early)
    assert model.exited
    model.exit_tau = 1.01
    torch.testing.assert_close(model(x), full)
    assert not model.exited
    model.combine = "mean"
    expected = (early.softmax(-1) + full.softmax(-1)) / 2
    torch.testing.assert_close(model(x).softmax(-1), expected)
    parse_args(["--tasks", "mri", "--seeds", "42", "--preflight-only"])


if __name__ == "__main__":
    test_routing()
    print("Passed CPU routing and CLI checks.")
