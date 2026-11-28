"""Train the convolutional VAE on 64x64 grayscale document thumbnails and run the
augmentation experiment.

Outputs (outputs/vae/): loss curves, reconstructions, random samples (stamped SYNTHETIC),
latent-space PCA/t-SNE coloured by document class, latent interpolation, and
augmentation experiment: small CNN trained on a 10% low-data subset with vs without
VAE-generated variants (generated ONLY from that training subset -> no test leakage), 3 seeds.
Usage: venv\\Scripts\\python experiments\\train_vae.py --epochs 60
"""
import argparse
import json

from common import Timer, device, out_dir, plot_curves, save_json, set_seed

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from config.settings import DATA, VAE_CKPT, VAE_IMG_SIZE, VAE_LATENT
from modules.vae.vae import ConvVAE, augment, mark_synthetic, vae_loss

CLS_DIR = DATA / "processed" / "classification"
CLASSES = ["Application Form", "Invoice", "Receipt"]


def load_split(split):
    X, y = [], []
    for ci, c in enumerate(CLASSES):
        for f in sorted((CLS_DIR / split / c).glob("*.png")):
            g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            X.append(cv2.resize(g, (VAE_IMG_SIZE, VAE_IMG_SIZE), interpolation=cv2.INTER_AREA)); y.append(ci)
    return torch.tensor(np.array(X), dtype=torch.float32)[:, None] / 255.0, torch.tensor(y)


def grid(imgs, nrow):
    imgs = [mark_synthetic((i * 255).astype(np.uint8)) if s else cv2.cvtColor((i * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            for i, s in imgs]
    rows = [np.concatenate(imgs[r * nrow:(r + 1) * nrow], 1) for r in range(len(imgs) // nrow)]
    return np.concatenate(rows, 0)


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                                 nn.Flatten(), nn.Linear(64, 3))

    def forward(self, x):
        return self.net(x)


def fit_tiny(X, y, Xte, yte, dev, seed, epochs=40):
    set_seed(seed)
    m = TinyCNN().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    X, y = X.to(dev), y.to(dev)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for k in range(0, len(X), 32):
            i = perm[k:k + 32]
            loss = nn.functional.cross_entropy(m(X[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((m(Xte.to(dev)).argmax(1).cpu() == yte).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--beta", type=float, default=1.0)
    args = ap.parse_args()
    set_seed(); dev = device(); od = out_dir("vae")
    Xtr, ytr = load_split("train"); Xva, yva = load_split("validation"); Xte, yte = load_split("test")
    print("VAE data", Xtr.shape, Xva.shape, Xte.shape)
    model = ConvVAE(VAE_LATENT).to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    hist = {"train_loss": [], "val_loss": [], "recon": [], "kl": []}
    best = 1e18
    VAE_CKPT.parent.mkdir(parents=True, exist_ok=True)
    with Timer() as tt:
        for ep in range(args.epochs):
            model.train(); perm = torch.randperm(len(Xtr)); tl, rl, kl = [], [], []
            beta = args.beta * min(1.0, (ep + 1) / 10)  # KL warm-up avoids early posterior collapse
            for k in range(0, len(Xtr), 64):
                x = Xtr[perm[k:k + 64]].to(dev)
                r, mu, lv = model(x); loss, bce, kld = vae_loss(r, x, mu, lv, beta)
                opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item()); rl.append(bce.item()); kl.append(kld.item())
            model.eval()
            with torch.no_grad():
                r, mu, lv = model(Xva.to(dev)); vl = vae_loss(r, Xva.to(dev), mu, lv, args.beta)[0].item()
            for key, v in zip(hist, [np.mean(tl), vl, np.mean(rl), np.mean(kl)]):
                hist[key].append(float(v))
            print(f"ep {ep + 1:02d} train {np.mean(tl):.1f} val {vl:.1f} recon {np.mean(rl):.1f} kl {np.mean(kl):.2f}", flush=True)
            if vl < best:
                best = vl; torch.save({"model": model.state_dict(), "latent": VAE_LATENT, "epoch": ep + 1}, VAE_CKPT)
    model.load_state_dict(torch.load(VAE_CKPT, map_location=dev, weights_only=False)["model"]); model.eval()
    plot_curves(hist, ["train_loss", "val_loss"], od / "vae_loss.png", "VAE negative ELBO (per image)")
    plot_curves(hist, ["recon", "kl"], od / "vae_terms.png", "Reconstruction (BCE) vs KL")
    with torch.no_grad():
        te = Xte[:8].to(dev); rec = model(te)[0].cpu().numpy()[:, 0]
        orig = te.cpu().numpy()[:, 0]
        cv2.imwrite(str(od / "vae_reconstructions.png"),
                    cv2.cvtColor(cv2.resize(grid([(o, False) for o in orig] + [(r, True) for r in rec], 8), None, fx=2, fy=2,
                                            interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
        samples = model.decode(torch.randn(16, VAE_LATENT, device=dev)).cpu().numpy()[:, 0]
        cv2.imwrite(str(od / "vae_random_samples_SYNTHETIC.png"),
                    cv2.cvtColor(cv2.resize(grid([(s, True) for s in samples], 8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
        aug_rows = []
        for ci in range(3):
            x = Xte[(yte == ci).nonzero()[0, 0]][None].to(dev)
            aug_rows += [(x.cpu().numpy()[0, 0], False)] + [(a, True) for a in augment(model, x, 0.8, 5).cpu().numpy()[:, 0]]
        cv2.imwrite(str(od / "vae_augmentation_original_vs_SYNTHETIC.png"),
                    cv2.cvtColor(cv2.resize(grid(aug_rows, 6), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
        a, b = model.encode(Xte[(yte == 0).nonzero()[0, 0]][None].to(dev))[0], model.encode(Xte[(yte == 2).nonzero()[0, 0]][None].to(dev))[0]
        interp = model.decode(torch.cat([a + (b - a) * t for t in np.linspace(0, 1, 8)])).cpu().numpy()[:, 0]
        cv2.imwrite(str(od / "vae_interpolation_form_to_receipt_SYNTHETIC.png"),
                    cv2.cvtColor(cv2.resize(grid([(i, True) for i in interp], 8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))
        mu = torch.cat([model.encode(Xte[k:k + 256].to(dev))[0].cpu() for k in range(0, len(Xte), 256)]).numpy()
    for name, emb in [("pca", PCA(2, random_state=0).fit_transform(mu)),
                      ("tsne", TSNE(2, random_state=0, perplexity=min(30, len(mu) - 1)).fit_transform(mu))]:
        plt.figure(figsize=(6, 5))
        for ci, c in enumerate(CLASSES):
            plt.scatter(emb[yte.numpy() == ci, 0], emb[yte.numpy() == ci, 1], s=10, label=c, alpha=0.7)
        plt.legend(); plt.title(f"VAE latent space (test set, {name.upper()} of {VAE_LATENT}-D mu)"); plt.tight_layout()
        plt.savefig(od / f"vae_latent_{name}.png", dpi=130); plt.close()

    # ---- augmentation experiment (low-data regime)
    rng = np.random.default_rng(0)
    sub = np.concatenate([rng.choice((ytr == c).nonzero().flatten().numpy(), max(5, int(0.1 * (ytr == c).sum())), replace=False)
                          for c in range(3)])
    Xs, ys = Xtr[sub], ytr[sub]
    # A SEPARATE VAE trained only on the low-data subset, so the augmenter has seen no image the classifier
    # could not see (the main VAE was trained on 100 % of train; using it would leak extra information).
    set_seed()
    sub_vae = ConvVAE(VAE_LATENT).to(dev)
    sopt = torch.optim.Adam(sub_vae.parameters(), 1e-3)
    for ep in range(150):
        sub_vae.train(); perm = torch.randperm(len(Xs))
        beta = args.beta * min(1.0, (ep + 1) / 25)
        for k in range(0, len(Xs), 32):
            x = Xs[perm[k:k + 32]].to(dev)
            r, mu, lv = sub_vae(x); loss = vae_loss(r, x, mu, lv, beta)[0]
            sopt.zero_grad(); loss.backward(); sopt.step()
    sub_vae.eval()
    with torch.no_grad():
        gen = torch.cat([augment(sub_vae, Xs[i:i + 1].to(dev), 0.6, 3).cpu() for i in range(len(Xs))])
    yg = ys.repeat_interleave(3)
    exp = {"subset_size": int(len(Xs)), "generated": int(len(gen)), "augmenter": "separate VAE trained on the subset only (150 epochs)", "seeds": [0, 1, 2], "without_vae_aug": [], "with_vae_aug": []}
    for s in exp["seeds"]:
        exp["without_vae_aug"].append(fit_tiny(Xs, ys, Xte, yte, dev, s))
        exp["with_vae_aug"].append(fit_tiny(torch.cat([Xs, gen]), torch.cat([ys, yg]), Xte, yte, dev, s))
    exp["mean_without"] = float(np.mean(exp["without_vae_aug"])); exp["mean_with"] = float(np.mean(exp["with_vae_aug"]))
    res = {"best_val_loss": best, "train_minutes": round(tt.s / 60, 2), "latent_dim": VAE_LATENT,
           "hyperparams": {"epochs": args.epochs, "beta": args.beta, "kl_warmup_epochs": 10, "optimizer": "Adam 1e-3",
                           "batch": 64, "input": "64x64 grayscale"}, "augmentation_experiment": exp}
    print(json.dumps(res, indent=1))
    save_json({"history": hist, "results": res}, od / "vae_results.json")


if __name__ == "__main__":
    main()
