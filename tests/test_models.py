import gc
from dataclasses import replace

import pytest
import torch

from rmldnet.config import ModelConfig, TrainingConfig
from rmldnet.models import BASELINES, build_model
from rmldnet.training.losses import criterion


@pytest.mark.parametrize("name", ["rmldnet", *BASELINES])
def test_trainable_model(name):
    config = ModelConfig(name=name, backbone="compact", width=16)
    model = build_model(config)
    image = torch.rand(2, 3, 64, 96)
    instances = torch.zeros(2, 64, 96)
    instances[:, 31:, 10:17] = 1
    instances[:, 31:, 41:48] = 2
    batch = {
        "image": image,
        "instances": instances,
        "center": instances > 0,
        "clean": image,
        "paired": torch.tensor([True, False]),
        "synthetic": torch.tensor([True, False]),
        "transmission": torch.ones(2, 1, 64, 96),
        "airlight": torch.ones(2, 3, 1, 1),
    }
    output = model(image)
    loss, terms = criterion(output, batch, TrainingConfig())
    loss.backward()
    assert torch.isfinite(loss)
    assert {"segmentation", "instance", "iou"} <= terms.keys()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if name == "rmldnet":
        assert model.defogger.transmission.weight.grad.abs().sum() > 0
        assert model.decoder.weighting.weight.grad.abs().sum() > 0


def test_swin_b_forward():
    model = build_model(ModelConfig(width=16)).eval()
    with torch.inference_mode():
        output = model(torch.rand(1, 3, 65, 97))
    assert output["logits"].shape == (1, 1, 17, 25)
    assert sum(parameter.numel() for parameter in model.encoder.parameters()) > 80_000_000
    del model
    gc.collect()


def test_gradient_checkpointing_preserves_gradients():
    torch.manual_seed(42)
    model = build_model(ModelConfig(backbone="compact", width=16))
    image = torch.rand(1, 3, 64, 96)
    eager = model(image)["logits"]
    eager.mean().backward()
    gradient = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    model.zero_grad(set_to_none=True)
    model.encoder.checkpoint_blocks = True
    streamed = model(image)["logits"]
    streamed.mean().backward()
    torch.testing.assert_close(streamed, eager)
    for name, param in model.named_parameters():
        if name in gradient:
            torch.testing.assert_close(param.grad, gradient[name])


@pytest.mark.parametrize("fpn,defog", [(False, False), (True, False), (False, True)])
def test_component_removal(fpn, defog):
    model = build_model(ModelConfig(backbone="compact", width=8, fpn=fpn, defog=defog))
    output = model(torch.rand(1, 3, 64, 96))
    assert ("transmission" in output) is defog


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_autocast():
    model = build_model(replace(ModelConfig(), backbone="compact", width=16)).cuda()
    with torch.autocast(device_type="cuda"):
        output = model(torch.rand(2, 3, 64, 96, device="cuda"))
    output["logits"].float().square().mean().backward()
    assert model.head.foreground.weight.grad.is_cuda
