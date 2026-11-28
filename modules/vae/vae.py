"""Convolutional Variational Autoencoder for document-image augmentation.

Encoder q(z|x): 4 strided convs (1->32->64->128->256, 64x64 -> 4x4) -> mu, log sigma^2.
Reparameterisation: z = mu + sigma * eps, eps ~ N(0, I)  (keeps sampling differentiable).
Decoder p(x|z): mirror with transposed convs -> sigmoid pixel intensities.
Loss (negative ELBO): BCE reconstruction + beta * KL(q(z|x) || N(0,I)),
  KL = -0.5 * sum(1 + log sigma^2 - mu^2 - sigma^2).
Augmentation: encode a real page, perturb z with Gaussian noise, decode -> a new
plausible variant. Every generated image is stamped "SYNTHETIC" by `mark_synthetic`.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    def __init__(self, latent=16):
        super().__init__()
        self.latent = latent
        chs = [1, 32, 64, 128, 256]
        enc = []
        for a, b in zip(chs[:-1], chs[1:]):
            enc += [nn.Conv2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.LeakyReLU(0.2)]
        self.enc = nn.Sequential(*enc)
        self.fc_mu = nn.Linear(256 * 4 * 4, latent)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent)
        self.fc_dec = nn.Linear(latent, 256 * 4 * 4)
        dec = []
        for a, b in zip(chs[::-1][:-2], chs[::-1][1:-1]):
            dec += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.ReLU()]
        dec += [nn.ConvTranspose2d(32, 1, 4, 2, 1)]
        self.dec = nn.Sequential(*dec)

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * (0.5 * logvar).exp()

    def decode(self, z):
        return torch.sigmoid(self.dec(self.fc_dec(z).view(-1, 256, 4, 4)))

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=1.0):
    bce = F.binary_cross_entropy(recon, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return bce + beta * kl, bce, kl


def mark_synthetic(img: np.ndarray) -> np.ndarray:
    """Return an RGB copy with a visible red 'SYNTHETIC' banner (generated samples must be identifiable)."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    h, w = out.shape[:2]
    scale = max(w / 260, 0.25)
    cv2.rectangle(out, (0, 0), (w, int(14 * scale) + 2), (220, 38, 38), -1)
    cv2.putText(out, "SYNTHETIC", (2, int(12 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


@torch.no_grad()
def augment(model: ConvVAE, x: torch.Tensor, noise: float = 0.5, n: int = 4) -> torch.Tensor:
    """x: (1,1,64,64) real image. Returns n decoded variants from perturbed latent codes."""
    mu, logvar = model.encode(x)
    z = mu.repeat(n, 1) + noise * torch.randn(n, model.latent, device=x.device)
    return model.decode(z)
