import torch

from model.src.model import LatentDiffusionVAE, latent_diffusion_vae_loss


def test_reconstruction_only_supervises_each_head_on_its_target():
    logits = torch.zeros((1, 4), requires_grad=True)
    values = torch.full((1, 4), .5, requires_grad=True)
    target = torch.tensor([[1., .25, 0., float('nan')]])
    latent = torch.zeros((1, 2))
    loss, *_ = latent_diffusion_vae_loss(
        (logits, values), target, target.isfinite(), latent, latent, latent, latent, 0., 0.)
    loss.backward()
    assert logits.grad[0, 0] < 0 and (logits.grad[0, 1:3] > 0).all()
    assert logits.grad[0, 3] == 0
    assert (values.grad[0, 1:3] > 0).all()
    assert (values.grad[0, [0, 3]] == 0).all()


def test_sampling_retains_exact_ones_and_other_head_stays_below_one():
    model = LatentDiffusionVAE(2, 1, latent_dim=2, hidden_dim=4)
    with torch.no_grad():
        model.one_head.weight.zero_()
        model.one_head.bias.copy_(torch.tensor([100., -100.]))
        model.not_one_head.weight.zero_()
        model.not_one_head.bias.fill_(100.)
    z = torch.zeros((4, 2))
    sampled = model.decode(z, generator=torch.Generator().manual_seed(4))
    assert (sampled[:, 0] == 1).all()
    assert (sampled[:, 1] < 1).all()
