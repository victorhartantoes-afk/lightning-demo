import lightning as L
import torch

from after import LitAutoEncoder, build_decoder, build_encoder


def test_output_shape_matches_input() -> None:
    model = LitAutoEncoder(build_encoder(), build_decoder())
    x = torch.randn(4, 28 * 28)
    assert model.decoder(model.encoder(x)).shape == x.shape


def test_latent_size_is_three() -> None:
    assert build_encoder()(torch.randn(2, 28 * 28)).shape == (2, 3)


def test_seed_makes_weights_reproducible() -> None:
    L.seed_everything(0)
    a = build_encoder()[0].weight.clone()
    L.seed_everything(0)
    b = build_encoder()[0].weight.clone()
    assert torch.equal(a, b)