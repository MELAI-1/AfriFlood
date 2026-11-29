import pytest
import torch

from afriflood.models.multimodal import MultiHorizonRiskNet


def test_model_returns_three_horizon_pixel_logits() -> None:
    model = MultiHorizonRiskNet(input_channels=4, horizons=3)
    output = model(torch.randn(2, 4, 16, 16))
    assert output.shape == (2, 3, 16, 16)


def test_model_rejects_wrong_input_rank() -> None:
    model = MultiHorizonRiskNet(input_channels=4)
    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(4, 16, 16))
