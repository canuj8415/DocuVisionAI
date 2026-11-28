"""Run every Neural Network Fundamentals experiment and save the evidence.

    python -m modules.neural_fundamentals.experiments      (from the project root)

Outputs (in outputs/fundamentals/): PNG plots, results.json, results.md.
All randomness uses fixed seeds, so re-running reproduces the same numbers.
"""
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import tensor_math as tm  # noqa: E402
from .datasets import letter_glyphs, make_blobs, make_doc_glyphs, make_moons, make_xor  # noqa: E402
from .learning_rules import (RBM, Hopfield, cluster_purity, competitive_learning, corrupt,  # noqa: E402
                             delta_rule, first_principal_component, hebbian, oja_vs_pca, perceptron)
from .mlp import MLP, check_model_gradients  # noqa: E402
from .neurons import mp_and, mp_not, mp_or, mp_xor_search, plot_activations  # noqa: E402
from .optimizers import GradientDescent, Momentum, Nesterov, train  # noqa: E402

OUT = Path("outputs/fundamentals")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)
    return name


def moons_splits():
    """Shared 2-moons data: 400 train / 200 validation / 200 test, different seeds."""
    Xtr, ytr = make_moons(400, 0.25, seed=1)
    Xva, yva = make_moons(200, 0.25, seed=2)
    Xte, yte = make_moons(200, 0.25, seed=3)
    return Xtr, ytr, Xva, yva, Xte, yte


def final(hist):
    return {"final_train_loss": hist["train_loss"][-1], "final_train_acc": hist["train_acc"][-1],
            "final_val_loss": hist["val_loss"][-1] if hist["val_loss"] else None,
            "final_val_acc": hist["val_acc"][-1] if hist["val_acc"] else None}


# --------------------------------------------------------------- 1. basics
def exp_tensors_and_svd():
    rng = np.random.default_rng(0)
    X, b = rng.standard_normal((4, 3)), rng.standard_normal(3)
    A, B = rng.standard_normal((3, 4)), rng.standard_normal((4, 2))
    imgs = rng.standard_normal((2, 4, 5))
    flat, back = tm.reshape_roundtrip(imgs)
    basics = {
        "tensors": tm.tensor_basics(),
        "broadcast_max_abs_diff_vs_loops": float(np.abs(tm.broadcast_add(X, b) - tm.broadcast_add_loops(X, b)).max()),
        "matmul_max_abs_diff_vs_loops": float(np.abs(tm.matmul_loops(A, B) - A @ B).max()),
        "reshape": {"in": list(imgs.shape), "flat": list(flat.shape), "roundtrip_exact": bool(np.array_equal(back, imgs))},
        "tanh_layer_gradient_check_rel_error": tm.gradient_check_demo(),
    }
    img = tm.synth_document_image()
    ranks = [1, 2, 4, 8, 16, 32, 64]
    rows, S = tm.svd_compression_table(img, ranks)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title(f"original {img.shape[0]}x{img.shape[1]}")
    for ax, k in zip(axes.flat[1:5], [1, 4, 8, 16]):
        r = next(r for r in rows if r["rank"] == k)
        ax.imshow(np.clip(tm.svd_low_rank(img, k), 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"rank {k}: err {r['relative_error']:.3f}, store {r['storage_fraction']:.2f}")
    for ax in axes.flat[:5]:
        ax.axis("off")
    axes[1, 2].semilogy(S, ".-")
    axes[1, 2].set_title("singular values")
    plot = save(fig, "svd_document_compression.png")
    return {"basics": basics, "svd": {"image_shape": list(img.shape), "table": rows, "plot": plot}}


def exp_mp_neurons():
    tables = {name: [[list(map(int, bits)), out] for bits, out in f().truth_table()]
              for name, f in [("AND", mp_and), ("OR", mp_or), ("NOT", mp_not)]}
    return {"truth_tables": tables, "xor_search": mp_xor_search()}


def exp_gradient_check():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((8, 4))
    y = rng.integers(0, 3, 8)
    rows = []
    for loss, act, l2 in [("ce", "tanh", 0.0), ("ce", "sigmoid", 0.0), ("ce", "relu", 0.0),
                          ("mse", "tanh", 0.0), ("ce", "tanh", 0.01)]:
        model = MLP([4, 6, 5, 3], activation=act, loss=loss, l2=l2, seed=0)
        for k in model.params:  # non-zero biases: zero biases can put z exactly on ReLU's kink
            if k.startswith("b"):
                model.params[k] = rng.normal(0, 0.1, model.params[k].shape)
        errs = check_model_gradients(model, X, y)
        rows.append({"loss": loss, "activation": act, "l2": l2, "max_relative_error": max(errs.values()),
                     "passed_1e-5": max(errs.values()) < 1e-5})
    return {"network": [4, 6, 5, 3], "dtype": "float64", "eps": 1e-5, "rows": rows}


# ---------------------------------------------------------- 2. activations
def exp_activations():
    plot_activations(OUT / "activations.png")
    Xtr, ytr, Xva, yva, _, _ = moons_splits()
    rows, hists = [], {}
    for act in ["step", "sigmoid", "tanh"]:
        model = MLP([2, 8, 2], activation=act, init="xavier", seed=0)
        h = train(model, Xtr, ytr, GradientDescent(0.5), epochs=500, X_val=Xva, y_val=yva)
        _, g = model.loss_and_grads(Xtr, ytr, train=False)
        rows.append({"activation": act, **final(h), "hidden_grad_norm_at_end": float(np.linalg.norm(g["W1"]))})
        hists[act] = h
    X, y = make_xor()
    xor = {}
    for act in ["sigmoid", "tanh"]:
        m = MLP([2, 4, 2], activation=act, seed=0)
        h = train(m, X, y, GradientDescent(0.5), epochs=2000)
        xor[act] = {"final_loss": h["train_loss"][-1], "accuracy": m.accuracy(X, y),
                    "epochs_to_loss_below_0.1": next((i + 1 for i, v in enumerate(h["train_loss"]) if v < 0.1), None)}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for act, h in hists.items():
        ax[0].plot(h["train_loss"], label=act)
        ax[1].plot(h["val_acc"], label=act)
    ax[0].set(title="2-moons train loss (hidden activation)", xlabel="epoch", ylabel="cross-entropy")
    ax[1].set(title="validation accuracy", xlabel="epoch")
    ax[0].legend()
    plot = save(fig, "activation_training.png")
    return {"setup": "MLP 2-8-2, Xavier, batch GD lr=0.5, 500 epochs, 2-moons (400 train/200 val)",
            "moons": rows, "xor_2-4-2_2000_epochs": xor, "plots": ["activations.png", plot]}


# ----------------------------------------------------------- 3. optimizers
def exp_optimizers():
    Xtr, ytr, Xva, yva, _, _ = moons_splits()
    configs = [("Batch GD", GradientDescent(0.1), None), ("Mini-batch SGD (32)", GradientDescent(0.1), 32),
               ("Stochastic GD (1)", GradientDescent(0.1), 1), ("Momentum 0.9", Momentum(0.1, 0.9), None),
               ("Nesterov 0.9", Nesterov(0.1, 0.9), None)]
    rows, fig = [], plt.figure(figsize=(7, 4.5))
    for name, opt, bs in configs:
        model = MLP([2, 16, 2], activation="tanh", init="xavier", seed=0)  # identical init
        t0 = time.perf_counter()
        h = train(model, Xtr, ytr, opt, epochs=100, batch_size=bs, X_val=Xva, y_val=yva, seed=0)
        dt = time.perf_counter() - t0
        n_updates = 100 * (1 if bs is None else int(np.ceil(len(ytr) / bs)))
        rows.append({"optimizer": name, "updates": n_updates, **final(h), "seconds": dt,
                     "epochs_to_loss_below_0.3": next((i + 1 for i, v in enumerate(h["train_loss"]) if v < 0.3), None)})
        plt.plot(h["train_loss"], label=name)
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("train cross-entropy")
    plt.title("Optimiser comparison (same init, lr=0.1)")
    plt.legend()
    return {"setup": "MLP 2-16-2 tanh, Xavier seed 0, lr=0.1, 100 epochs, 2-moons", "rows": rows,
            "plot": save(fig, "optimizers.png")}


# -------------------------------------------------------- 4. initialisation
def exp_init():
    Xtr, ytr, Xva, yva, _, _ = moons_splits()
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, act in zip(axes, ["tanh", "relu"]):
        for init in ["zeros", "small", "xavier", "he"]:
            model = MLP([2, 32, 32, 32, 32, 2], activation=act, init=init, seed=0)
            _, g = model.loss_and_grads(Xtr, ytr, train=False)
            g0 = float(np.linalg.norm(g["W1"]))
            h = train(model, Xtr, ytr, GradientDescent(0.1), epochs=300, X_val=Xva, y_val=yva)
            rows.append({"activation": act, "init": init, "initial_grad_norm_W1": g0, **final(h)})
            ax.plot(h["train_loss"], label=init)
        ax.set(title=f"5-layer MLP ({act}), batch GD lr=0.1", xlabel="epoch", ylabel="train CE")
        ax.legend()
    return {"setup": "MLP 2-32-32-32-32-2, batch GD lr=0.1, 300 epochs, 2-moons", "rows": rows,
            "plot": save(fig, "initialization.png")}


# --------------------------------------------------------- 5. normalisation
def exp_normalization():
    Xtr, ytr, Xva, yva, _, _ = moons_splits()
    # simulate badly scaled features: x2 measured in different units with an offset
    scale, shift = np.array([1.0, 100.0]), np.array([0.0, 500.0])
    rows, fig = [], plt.figure(figsize=(7, 4))
    for std in [False, True]:
        model = MLP([2, 16, 2], activation="tanh", standardize=std, seed=0)
        h = train(model, Xtr * scale + shift, ytr, GradientDescent(0.1), epochs=300,
                  X_val=Xva * scale + shift, y_val=yva)
        rows.append({"standardize": std, **final(h)})
        plt.plot(h["train_loss"], label=f"standardize={std}")
    plt.title("Input standardisation (x2 scaled x100, shifted +500)")
    plt.xlabel("epoch")
    plt.ylabel("train CE")
    plt.legend()
    return {"setup": "MLP 2-16-2 tanh, batch GD lr=0.1, 300 epochs; feature 2 = 100*x2+500",
            "rows": rows, "plot": save(fig, "normalization.png")}


# ------------------------------------- 6./7. regularisation and augmentation
SMALL_SETUP = "30 noisy training points (2-moons, noise 0.3), 500 validation points; MLP 2-64-64-2 tanh; Momentum lr=0.05 mu=0.9, full batch, 1000 epochs"


def small_noisy():
    Xtr, ytr = make_moons(30, 0.3, seed=10)
    Xva, yva = make_moons(500, 0.3, seed=11)
    return Xtr, ytr, Xva, yva


def run_small(Xtr, ytr, Xva, yva, augment=None, **kw):
    model = MLP([2, 64, 64, 2], activation="tanh", seed=0, **kw)
    h = train(model, Xtr, ytr, Momentum(0.05, 0.9), epochs=1000, X_val=Xva, y_val=yva, augment=augment)
    best = int(np.argmax(h["val_acc"]))
    return h, {**final(h), "best_val_acc": h["val_acc"][best], "best_epoch": best + 1,
               "generalization_gap_acc": h["train_acc"][-1] - h["val_acc"][-1]}


def exp_regularization():
    data = small_noisy()
    rows, fig = [], None
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=True)
    for ax, (name, kw) in zip(axes, [("none", {}), ("L2 1e-3", {"l2": 1e-3}), ("L2 1e-2", {"l2": 1e-2}), ("dropout 0.5", {"dropout": 0.5})]):
        h, res = run_small(*data, **kw)
        rows.append({"regularization": name, **res})
        ax.plot(h["train_loss"], label="train")
        ax.plot(h["val_loss"], label="validation")
        ax.set(title=f"{name}", xlabel="epoch", ylabel="cross-entropy", yscale="log")
        ax.legend()
    return {"setup": SMALL_SETUP, "rows": rows, "plot": save(fig, "regularization.png")}


def jitter_augment(copies=5, sigma=0.15):
    def aug(X, y, rng):
        Xs = [X] + [X + rng.normal(0, sigma, X.shape) for _ in range(copies)]
        return np.vstack(Xs), np.tile(y, copies + 1)
    return aug


def exp_augmentation():
    data = small_noisy()
    rows, fig = [], plt.figure(figsize=(7, 4))
    for name, aug in [("none", None), ("gaussian jitter x5 (sigma=0.15)", jitter_augment())]:
        h, res = run_small(*data, augment=aug)
        rows.append({"augmentation": name, **res})
        plt.plot(h["val_loss"], label=f"val - {name}")
        plt.plot(h["train_loss"], "--", label=f"train - {name}")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy")
    plt.title("Data augmentation on a 30-sample training set")
    plt.legend(fontsize=8)
    return {"setup": SMALL_SETUP + "; augmentation regenerated every epoch", "rows": rows,
            "plot": save(fig, "augmentation.png")}


# ----------------------------------------------------- 8. hyperparameters
def exp_hyperparameters():
    Xtr, ytr, Xva, yva, Xte, yte = moons_splits()
    lrs, hiddens = [0.01, 0.03, 0.1, 0.3, 1.0], [2, 4, 8, 16, 32]
    grid = np.zeros((len(lrs), len(hiddens)))
    for i, lr in enumerate(lrs):
        for j, hdim in enumerate(hiddens):
            m = MLP([2, hdim, 2], activation="tanh", seed=0)
            h = train(m, Xtr, ytr, GradientDescent(lr), epochs=200, X_val=Xva, y_val=yva)
            grid[i, j] = h["val_acc"][-1]
    i, j = np.unravel_index(np.argmax(grid), grid.shape)  # first max => smaller lr / width on ties
    best = MLP([2, hiddens[j], 2], activation="tanh", seed=0)
    train(best, Xtr, ytr, GradientDescent(lrs[i]), epochs=200)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(grid, cmap="viridis")
    ax.set_xticks(range(len(hiddens)), hiddens)
    ax.set_yticks(range(len(lrs)), lrs)
    ax.set(xlabel="hidden units", ylabel="learning rate", title="Validation accuracy (200 epochs batch GD)")
    for a in range(len(lrs)):
        for b in range(len(hiddens)):
            ax.text(b, a, f"{grid[a, b]:.3f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im)
    return {"setup": "MLP 2-H-2 tanh, batch GD, 200 epochs; selected on validation, reported on held-out test",
            "learning_rates": lrs, "hidden_sizes": hiddens, "val_acc_grid": grid.tolist(),
            "best": {"lr": lrs[i], "hidden": hiddens[j], "val_acc": float(grid[i, j]),
                     "test_acc": best.accuracy(Xte, yte)},
            "plot": save(fig, "hyperparameter_heatmap.png")}


# --------------------------------------------------------- 9. glyph task
def exp_doc_glyphs():
    X, y, names = make_doc_glyphs(n_per_class=100, flip_prob=0.12, seed=0)
    n = len(y)
    tr, va = int(0.6 * n), int(0.8 * n)
    model = MLP([64, 32, 3], activation="tanh", seed=0)
    h = train(model, X[:tr], y[:tr], Momentum(0.05, 0.9), epochs=60, batch_size=16,
              X_val=X[tr:va], y_val=y[tr:va])
    pred = model.predict(X[va:])
    conf = np.zeros((3, 3), int)
    for t, p in zip(y[va:], pred):
        conf[t, p] += 1
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.4))
    for k in range(6):
        axes[k].imshow(X[k].reshape(8, 8), cmap="gray_r")
        axes[k].set_title(names[y[k]])
        axes[k].axis("off")
    return {"setup": "8x8 synthetic layout glyphs (text/table/figure), +-1 px shift, 12% pixel flips; "
                     "300 samples split 180/60/60; MLP 64-32-3 tanh, Momentum lr=0.05, batch 16, 60 epochs",
            "classes": names, **final(h), "test_acc": float(np.mean(pred == y[va:])),
            "test_confusion_matrix(rows=true)": conf.tolist(),
            "parameters": model.num_parameters(), "plot": save(fig, "doc_glyph_samples.png")}


# ------------------------------------------------------ 10. learning rules
def exp_learning_rules():
    res = {}
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 2)) @ np.array([[3.0, 1.0], [1.0, 1.0]])
    o = oja_vs_pca(X, lr=0.005, epochs=20)
    Xc = X - X.mean(0)
    w_h, norms_h = hebbian(Xc, lr=0.001, epochs=5)
    pc1 = first_principal_component(X)
    res["oja"] = {"abs_cosine_with_pc1": o["abs_cosine_oja_pc1"], "final_norm": o["final_norm"],
                  "w": o["w"].tolist(), "pc1_svd": pc1.tolist()}
    res["hebbian"] = {"norm_per_epoch": norms_h,
                      "abs_cosine_with_pc1": abs(tm.cosine_similarity(w_h, pc1))}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].scatter(*Xc.T, s=4, alpha=0.4)
    for vec, lab, c in [(o["w"], "Oja w", "r"), (pc1, "PC1 (SVD)", "k")]:
        axes[0].arrow(0, 0, *(4 * vec), width=0.05, color=c, label=lab)
    axes[0].set(title="Oja's rule vs PCA", aspect="equal")
    axes[0].legend()

    Xb, yb, centers = make_blobs(seed=0)
    W, assign = competitive_learning(Xb, k=3, seed=0)
    d = np.sqrt(((W[:, None] - centers[None]) ** 2).sum(-1))
    res["competitive"] = {"purity": cluster_purity(assign, yb), "prototypes": W.tolist(),
                          "max_dist_prototype_to_nearest_true_centre": float(d.min(1).max())}
    axes[1].scatter(*Xb.T, c=assign, s=6, cmap="tab10")
    axes[1].scatter(*W.T, c="k", marker="X", s=120, label="prototypes")
    axes[1].set(title="Competitive (winner-take-all) learning")
    axes[1].legend()

    mask = yb < 2
    Xp, tp = Xb[mask], yb[mask].astype(float)
    w, b, errs = perceptron(Xp, tp)
    Xx, yx = make_xor()
    _, _, errs_xor = perceptron(Xx, yx.astype(float), epochs=50)
    wd, bd, mse = delta_rule(Xp, 2 * tp - 1, lr=0.005, epochs=30)
    res["perceptron"] = {"blobs_epochs_until_no_errors": len(errs) if errs[-1] == 0 else None, "blobs_final_errors": errs[-1],
                         "blobs_accuracy": float(np.mean((Xp @ w + b >= 0) == tp)),
                         "xor_errors_last_epoch_after_50": errs_xor[-1]}
    res["delta_rule"] = {"mse_first_epoch": mse[0], "mse_last_epoch": mse[-1],
                         "accuracy": float(np.mean(np.sign(Xp @ wd + bd) == 2 * tp - 1))}

    # Hopfield
    glyphs = letter_glyphs()
    pats = [2 * g.ravel() - 1 for g in glyphs.values()]
    net = Hopfield(25)
    net.store(pats)
    rec = []
    for flips in [2, 4, 6, 8]:
        ok, monotone = 0, True
        for name, p in zip(glyphs, pats):
            for s in range(10):
                out, en = net.recall(corrupt(p, flips, seed=100 * flips + s), seed=s)
                ok += int(np.array_equal(out, p))
                monotone &= all(b2 <= a2 + 1e-12 for a2, b2 in zip(en, en[1:]))
        rec.append({"bits_flipped_of_25": flips, "trials": 30, "exact_recall": ok, "energy_non_increasing": monotone})
    noisy = corrupt(pats[0], 4, seed=7)
    out, en = net.recall(noisy, seed=0)
    res["hopfield"] = {"patterns": list(glyphs), "recall": rec, "example_energy_start": en[0], "example_energy_end": en[-1],
                       "stored_pattern_energies": [net.energy(p) for p in pats]}
    axes[2].plot(en)
    axes[2].set(title=f"Hopfield energy during recall of '{list(glyphs)[0]}' (4 flips)", xlabel="single-neuron update", ylabel="E")
    plot1 = save(fig, "learning_rules.png")

    fig, axes = plt.subplots(1, 3, figsize=(7, 2.6))
    for ax, img, t in zip(axes, [pats[0], noisy, out], ["stored", "noisy input", "recalled"]):
        ax.imshow(img.reshape(5, 5), cmap="gray_r")
        ax.set_title(t)
        ax.axis("off")
    plot2 = save(fig, "hopfield_recall.png")

    # RBM
    rng = np.random.default_rng(1)
    clean = np.array([g.ravel() for g in glyphs.values()])
    V = np.repeat(clean, 40, axis=0)
    V = np.where(rng.random(V.shape) < 0.05, 1 - V, V)
    rbm = RBM(25, 12, seed=0)
    before = float(np.mean((rbm.reconstruct(clean) - clean) ** 2))
    errs = rbm.fit(V, lr=0.1, epochs=300, batch_size=10)
    after = float(np.mean((rbm.reconstruct(clean) - clean) ** 2))
    test_noisy = np.where(rng.random(clean.shape) < 0.1, 1 - clean, clean)
    rec_noisy = rbm.reconstruct(test_noisy)
    res["rbm"] = {"setup": "25 visible / 12 hidden, CD-1, lr 0.1, 300 epochs, 120 noisy copies (5% flips) of T/L/X",
                  "clean_recon_mse_before": before, "clean_recon_mse_after": after,
                  "train_recon_mse_first_epoch": errs[0], "train_recon_mse_last_epoch": errs[-1],
                  "denoise_10pct_flips_input_mse": float(np.mean((test_noisy - clean) ** 2)),
                  "denoise_10pct_flips_output_mse": float(np.mean((rec_noisy - clean) ** 2)),
                  "denoise_binary_pixel_errors_after_threshold": int(np.sum((rec_noisy > 0.5) != clean))}
    fig, axes = plt.subplots(3, 3, figsize=(5, 5))
    for r in range(3):
        for c, (img, t) in enumerate([(clean[r], "clean"), (test_noisy[r], "noisy (10%)"), (rec_noisy[r], "RBM recon")]):
            axes[r, c].imshow(img.reshape(5, 5), cmap="gray_r", vmin=0, vmax=1)
            axes[r, c].set_title(t, fontsize=8)
            axes[r, c].axis("off")
    plot3 = save(fig, "rbm_reconstruction.png")
    res["plots"] = [plot1, plot2, plot3]
    return res


# --------------------------------------------------------------- report
def fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}"
    return "-" if v is None else str(v)


def table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def write_markdown(R):
    L = R["learning_rules"]
    md = ["# Neural Network Fundamentals - measured results",
          "", f"Generated by `python -m modules.neural_fundamentals.experiments` (total runtime {R['runtime_seconds']:.1f} s). "
          "All numbers below are produced by that run with fixed seeds.", ""]
    b = R["tensors_svd"]["basics"]
    md += ["## 1. Tensor maths", "",
           f"- Broadcasting vs explicit loops, max |diff|: {fmt(b['broadcast_max_abs_diff_vs_loops'])}",
           f"- `A @ B` vs triple-loop matmul, max |diff|: {fmt(b['matmul_max_abs_diff_vs_loops'])}",
           f"- Reshape {b['reshape']['in']} -> {b['reshape']['flat']} -> back, exact: {b['reshape']['roundtrip_exact']}",
           f"- Gradient check of f(W)=sum(tanh(XW)): relative error {fmt(b['tanh_layer_gradient_check_rel_error'])}", "",
           f"### SVD low-rank compression of a synthetic {R['tensors_svd']['svd']['image_shape']} document image", "",
           table(R["tensors_svd"]["svd"]["table"], ["rank", "relative_error", "theory_error", "storage_fraction"]),
           "", "`theory_error` = sqrt(sum of discarded sigma^2)/||A|| (Eckart-Young). Plot: `svd_document_compression.png`", ""]
    mp = R["mp_neurons"]
    md += ["## 2. McCulloch-Pitts neurons", ""]
    for k, rows in mp["truth_tables"].items():
        md.append(f"- {k}: " + ", ".join(f"{bits}->{o}" for bits, o in rows))
    md += [f"- XOR: {mp['xor_search']['configurations_tried']} (w1, w2, theta) grid configurations tried, "
           f"{mp['xor_search']['xor_solutions_found']} implement XOR.", ""]
    g = R["gradient_check"]
    md += ["## 3. MLP gradient check (backprop vs central differences, float64)", "",
           f"Network {g['network']}, eps={g['eps']}", "",
           table(g["rows"], ["loss", "activation", "l2", "max_relative_error", "passed_1e-5"]), ""]
    a = R["activations"]
    md += ["## 4. Activation functions", "", a["setup"], "",
           table(a["moons"], ["activation", "final_train_loss", "final_train_acc", "final_val_acc", "hidden_grad_norm_at_end"]),
           "", "XOR with a 2-4-2 MLP (batch GD lr 0.5, 2000 epochs):", "",
           table([{"activation": k, **v} for k, v in a["xor_2-4-2_2000_epochs"].items()],
                 ["activation", "final_loss", "accuracy", "epochs_to_loss_below_0.1"]), ""]
    o = R["optimizers"]
    md += ["## 5. Optimisers", "", o["setup"], "",
           table(o["rows"], ["optimizer", "updates", "final_train_loss", "final_val_acc", "epochs_to_loss_below_0.3", "seconds"]), ""]
    i = R["initialization"]
    md += ["## 6. Weight initialisation", "", i["setup"], "",
           table(i["rows"], ["activation", "init", "initial_grad_norm_W1", "final_train_loss", "final_val_acc"]), ""]
    n = R["normalization"]
    md += ["## 7. Input standardisation", "", n["setup"], "",
           table(n["rows"], ["standardize", "final_train_loss", "final_train_acc", "final_val_acc"]), ""]
    for key, title, col in [("regularization", "8. Regularisation (overfitting demo)", "regularization"),
                            ("augmentation", "9. Data augmentation", "augmentation")]:
        r = R[key]
        md += [f"## {title}", "", r["setup"], "",
               table(r["rows"], [col, "final_train_loss", "final_val_loss", "final_train_acc", "final_val_acc",
                                 "generalization_gap_acc", "best_val_acc", "best_epoch"]), ""]
    h = R["hyperparameters"]
    md += ["## 10. Hyperparameter grid (validation accuracy)", "", h["setup"], "",
           "| lr \\ hidden | " + " | ".join(map(str, h["hidden_sizes"])) + " |", "|" + "---|" * (len(h["hidden_sizes"]) + 1)]
    md += [f"| {lr} | " + " | ".join(f"{v:.3f}" for v in row) + " |" for lr, row in zip(h["learning_rates"], h["val_acc_grid"])]
    md += ["", f"Best: lr={h['best']['lr']}, hidden={h['best']['hidden']}, val acc {h['best']['val_acc']:.3f}, "
           f"held-out test acc {h['best']['test_acc']:.3f}", ""]
    d = R["doc_glyphs"]
    md += ["## 11. Document-flavoured glyph classification", "", d["setup"], "",
           f"- train acc {fmt(d['final_train_acc'])}, val acc {fmt(d['final_val_acc'])}, test acc {fmt(d['test_acc'])}, "
           f"parameters {d['parameters']}",
           f"- test confusion matrix (rows = true {d['classes']}): {d['test_confusion_matrix(rows=true)']}", ""]
    md += ["## 12. Learning rules", "",
           f"- Oja's rule: |cos(w, PC1 from SVD)| = {fmt(L['oja']['abs_cosine_with_pc1'])}, ||w|| = {fmt(L['oja']['final_norm'])}",
           f"- Plain Hebbian: ||w|| per epoch = {[round(v, 2) for v in L['hebbian']['norm_per_epoch']]} (unbounded growth), "
           f"|cos with PC1| = {fmt(L['hebbian']['abs_cosine_with_pc1'])}",
           f"- Competitive learning (3 blobs): purity {fmt(L['competitive']['purity'])}, max prototype-to-centre distance "
           f"{fmt(L['competitive']['max_dist_prototype_to_nearest_true_centre'])}",
           f"- Perceptron (2 separable blobs): {L['perceptron']['blobs_epochs_until_no_errors']} epochs to zero errors, "
           f"accuracy {fmt(L['perceptron']['blobs_accuracy'])}; on XOR still {L['perceptron']['xor_errors_last_epoch_after_50']} "
           "errors in epoch 50",
           f"- Delta rule (LMS): MSE {fmt(L['delta_rule']['mse_first_epoch'])} -> {fmt(L['delta_rule']['mse_last_epoch'])}, "
           f"accuracy {fmt(L['delta_rule']['accuracy'])}", "",
           f"Hopfield network (25 neurons, patterns {L['hopfield']['patterns']}), 10 random corruptions per pattern:", "",
           table(L["hopfield"]["recall"], ["bits_flipped_of_25", "trials", "exact_recall", "energy_non_increasing"]), "",
           f"Example recall energy: {fmt(L['hopfield']['example_energy_start'])} -> {fmt(L['hopfield']['example_energy_end'])} "
           f"(stored pattern energies {[round(e, 3) for e in L['hopfield']['stored_pattern_energies']]})", ""]
    r = L["rbm"]
    md += [f"RBM ({r['setup']}):", "",
           f"- reconstruction MSE of the clean glyphs: {fmt(r['clean_recon_mse_before'])} before training -> {fmt(r['clean_recon_mse_after'])} after",
           f"- training reconstruction MSE: epoch 1 {fmt(r['train_recon_mse_first_epoch'])} -> epoch 300 {fmt(r['train_recon_mse_last_epoch'])}",
           f"- denoising 10% flipped glyphs: input MSE {fmt(r['denoise_10pct_flips_input_mse'])} -> reconstruction MSE "
           f"{fmt(r['denoise_10pct_flips_output_mse'])}; wrong pixels after thresholding: {r['denoise_binary_pixel_errors_after_threshold']} / 75", ""]
    md += ["## Timings (s)", "", table([{"experiment": k, "seconds": v} for k, v in R["timings"].items()], ["experiment", "seconds"]), ""]
    (OUT / "results.md").write_text("\n".join(md), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    R, timings = {}, {}
    for key, fn in [("tensors_svd", exp_tensors_and_svd), ("mp_neurons", exp_mp_neurons),
                    ("gradient_check", exp_gradient_check), ("activations", exp_activations),
                    ("optimizers", exp_optimizers), ("initialization", exp_init),
                    ("normalization", exp_normalization), ("regularization", exp_regularization),
                    ("augmentation", exp_augmentation), ("hyperparameters", exp_hyperparameters),
                    ("doc_glyphs", exp_doc_glyphs), ("learning_rules", exp_learning_rules)]:
        t0 = time.perf_counter()
        R[key] = fn()
        timings[key] = time.perf_counter() - t0
        print(f"[done] {key:16s} {timings[key]:6.1f} s", flush=True)
    R["timings"] = timings
    R["runtime_seconds"] = time.perf_counter() - t_start
    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_markdown(R)
    print(f"Saved results to {OUT.resolve()} (total {R['runtime_seconds']:.1f} s)")


if __name__ == "__main__":
    main()
