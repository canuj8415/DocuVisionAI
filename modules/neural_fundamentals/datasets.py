"""Small synthetic datasets generated with NumPy only (fixed seeds => reproducible).

Nothing here is downloaded: every dataset is produced from a seeded random
generator so that every number in ``outputs/fundamentals/results.md`` can be
re-created exactly by re-running the experiments.
"""
import numpy as np


def make_xor():
    """The 4-point XOR problem (not linearly separable)."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([0, 1, 1, 0])
    return X, y


def make_moons(n=200, noise=0.2, seed=0):
    """Two interleaving half-circles ("two moons"), a classic nonlinear 2-D task."""
    rng = np.random.default_rng(seed)
    n0 = n // 2
    n1 = n - n0
    t0 = rng.uniform(0, np.pi, n0)
    t1 = rng.uniform(0, np.pi, n1)
    X0 = np.c_[np.cos(t0), np.sin(t0)]
    X1 = np.c_[1 - np.cos(t1), 0.5 - np.sin(t1)]
    X = np.vstack([X0, X1]) + rng.normal(0, noise, (n, 2))
    y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_blobs(n_per_class=100, centers=((0, 0), (4, 4), (0, 5)), std=0.8, seed=0):
    """Isotropic Gaussian clusters (one per centre)."""
    rng = np.random.default_rng(seed)
    centers = np.asarray(centers, dtype=np.float64)
    X = np.vstack([c + std * rng.standard_normal((n_per_class, centers.shape[1])) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per_class)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], centers


# ---------------------------------------------------------------- glyphs
# 5x5 letter-like glyphs used by the Hopfield network and the RBM.
_LETTERS = {
    "T": ["#####",
          "..#..",
          "..#..",
          "..#..",
          "..#.."],
    "L": ["#....",
          "#....",
          "#....",
          "#....",
          "#####"],
    "X": ["#...#",
          ".#.#.",
          "..#..",
          ".#.#.",
          "#...#"],
}


def letter_glyphs():
    """Return {name: 5x5 array of {0,1}}."""
    return {k: np.array([[c == "#" for c in row] for row in v], dtype=np.float64)
            for k, v in _LETTERS.items()}


# 8x8 "document-flavoured" layout glyphs for a 3-class classification task.
def _doc_templates():
    text = np.zeros((8, 8))
    text[1, 1:7] = 1          # three lines of "text"
    text[3, 1:6] = 1
    text[5, 1:7] = 1
    table = np.zeros((8, 8))
    table[[1, 4, 7], 1:8] = 1  # horizontal rules
    table[1:8, [1, 4, 7]] = 1  # vertical rules => a 2x2 grid of cells
    figure = np.zeros((8, 8))
    figure[2:6, 2:6] = 1       # a filled block ("image region")
    return {"text": text, "table": table, "figure": figure}


def make_doc_glyphs(n_per_class=60, flip_prob=0.12, seed=0):
    """Noisy 8x8 layout glyphs (text / table / figure).

    Each sample = template randomly shifted by -1..+1 pixels in each
    direction, then every pixel flipped with probability ``flip_prob``.
    Returns X (N, 64) in {0,1}, y (N,), class names.
    """
    rng = np.random.default_rng(seed)
    templates = _doc_templates()
    names = list(templates)
    X, y = [], []
    for label, name in enumerate(names):
        for _ in range(n_per_class):
            img = np.roll(templates[name], rng.integers(-1, 2, size=2), axis=(0, 1))
            flips = rng.random(img.shape) < flip_prob
            X.append(np.where(flips, 1 - img, img).ravel())
            y.append(label)
    X, y = np.array(X), np.array(y)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], names
