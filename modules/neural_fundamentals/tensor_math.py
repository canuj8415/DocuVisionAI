"""Tensor mathematics needed for neural networks, written with plain NumPy.

Covers: tensor creation, broadcasting, matrix multiplication, inner products,
reshaping, the singular value decomposition (SVD) with a low-rank image
compression demo, and numerical gradient checking.

Vocabulary
----------
* scalar = 0-D tensor, vector = 1-D, matrix = 2-D, a batch of grayscale
  images = 3-D tensor of shape (N, H, W).
* Broadcasting: when two arrays have different shapes NumPy aligns the
  trailing axes and virtually "stretches" every axis of size 1, e.g.
  (N, D) + (D,) -> (N, D). This is exactly how a bias vector is added to every
  row of a mini-batch in a dense layer: Z = X @ W + b.
"""
import numpy as np


# ------------------------------------------------------------- basic tensors
def tensor_basics():
    """Create tensors of rank 0..3 and return their shapes / ranks."""
    scalar = np.array(3.0)
    vector = np.arange(4.0)                      # shape (4,)
    matrix = np.eye(3)                           # shape (3, 3)
    batch = np.zeros((2, 4, 5))                  # 2 images of 4x5 pixels
    rng = np.random.default_rng(0)
    random = rng.standard_normal((2, 3))         # Gaussian tensor, fixed seed
    return {name: {"shape": list(t.shape), "rank": t.ndim}
            for name, t in [("scalar", scalar), ("vector", vector), ("matrix", matrix),
                            ("image_batch", batch), ("gaussian", random)]}


def broadcast_add(X, b):
    """Add a bias vector b (D,) to every row of X (N, D) via broadcasting."""
    return X + b  # b is treated as shape (1, D) and repeated N times


def broadcast_add_loops(X, b):
    """Reference implementation with explicit loops (to prove broadcasting is correct)."""
    out = np.empty_like(X, dtype=np.result_type(X, b))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            out[i, j] = X[i, j] + b[j]
    return out


def matmul_loops(A, B):
    """Textbook matrix product C_ij = sum_k A_ik B_kj (slow, for checking A @ B)."""
    n, k = A.shape
    k2, m = B.shape
    assert k == k2, "inner dimensions must agree"
    C = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            C[i, j] = inner_product(A[i, :], B[:, j])
    return C


def inner_product(u, v):
    """<u, v> = sum_i u_i v_i (the dot product; a neuron's pre-activation is <w, x> + b)."""
    return float(np.sum(u * v))


def cosine_similarity(u, v):
    return inner_product(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))


def reshape_roundtrip(images):
    """Flatten a batch (N, H, W) -> (N, H*W) for a dense layer, then restore it.

    Reshape never copies or reorders data; it only changes how the same
    row-major memory is indexed, so the round trip is lossless.
    """
    n, h, w = images.shape
    flat = images.reshape(n, h * w)
    back = flat.reshape(n, h, w)
    return flat, back


# ---------------------------------------------------------------------- SVD
def synth_document_image(h=64, w=96, seed=0):
    """Synthesise a grayscale "document" image: white page with dark text-like
    word blocks arranged in lines, plus a little scanner noise. Values in [0, 1]."""
    rng = np.random.default_rng(seed)
    img = np.ones((h, w))
    for top in range(6, h - 6, 8):               # one text line every 8 px
        x = 4
        while x < w - 8:
            word = rng.integers(4, 14)           # word width
            img[top:top + 4, x:min(x + word, w - 4)] = 0.1
            x += word + rng.integers(2, 5)       # inter-word gap
    img += rng.normal(0, 0.03, img.shape)
    return np.clip(img, 0, 1)


def svd_low_rank(A, k):
    """Best rank-k approximation of A (Eckart-Young theorem): keep the k
    largest singular values. A = U S V^T  ->  A_k = U[:, :k] S[:k] V[:k, :]."""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * S[:k]) @ Vt[:k, :]


def svd_compression_table(A, ranks):
    """For each rank k: relative Frobenius error ||A - A_k|| / ||A|| and the
    storage ratio (k*(m+n+1) numbers instead of m*n)."""
    m, n = A.shape
    S = np.linalg.svd(A, compute_uv=False)
    rows = []
    for k in ranks:
        Ak = svd_low_rank(A, k)
        rel_err = np.linalg.norm(A - Ak) / np.linalg.norm(A)
        # Eckart-Young: the error equals sqrt(sum of discarded sigma^2)
        theory = np.sqrt(np.sum(S[k:] ** 2)) / np.linalg.norm(A)
        rows.append({"rank": int(k), "relative_error": float(rel_err),
                     "theory_error": float(theory),
                     "storage_fraction": float(k * (m + n + 1) / (m * n))})
    return rows, S


# ------------------------------------------------------- gradient checking
def numerical_gradient(f, x, eps=1e-5):
    """Central-difference gradient of scalar f() w.r.t. array x (modified in place
    and restored). df/dx_i ~ (f(x + eps e_i) - f(x - eps e_i)) / (2 eps), error O(eps^2)."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        f_plus = f()
        x[i] = old - eps
        f_minus = f()
        x[i] = old
        grad[i] = (f_plus - f_minus) / (2 * eps)
    return grad


def relative_error(a, b):
    """||a - b|| / max(||a|| + ||b||, tiny). < 1e-7 is excellent in float64."""
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12))


def gradient_check_demo(seed=0):
    """Check an analytic gradient on f(W) = sum(tanh(X W)).
    Analytic: df/dW = X^T (1 - tanh(XW)^2)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((5, 3))
    W = rng.standard_normal((3, 2))
    analytic = X.T @ (1 - np.tanh(X @ W) ** 2)
    numeric = numerical_gradient(lambda: np.sum(np.tanh(X @ W)), W)
    return relative_error(analytic, numeric)
