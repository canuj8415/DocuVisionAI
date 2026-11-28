"""Tests for modules/neural_fundamentals (run: python -m pytest tests/test_fundamentals.py -q)."""
import numpy as np
import pytest

from modules.neural_fundamentals import tensor_math as tm
from modules.neural_fundamentals.datasets import letter_glyphs, make_moons, make_xor
from modules.neural_fundamentals.learning_rules import Hopfield, corrupt, oja_vs_pca
from modules.neural_fundamentals.mlp import MLP, check_model_gradients
from modules.neural_fundamentals.neurons import mp_and, mp_not, mp_or, mp_xor_search
from modules.neural_fundamentals.optimizers import GradientDescent, Momentum, Nesterov, train


# ------------------------------------------------------------ tensor math
def test_broadcasting_matches_loops():
    rng = np.random.default_rng(0)
    X, b = rng.standard_normal((4, 3)), rng.standard_normal(3)
    assert np.allclose(tm.broadcast_add(X, b), tm.broadcast_add_loops(X, b))


def test_matmul_and_inner_product():
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((3, 4)), rng.standard_normal((4, 2))
    assert np.allclose(tm.matmul_loops(A, B), A @ B)
    assert tm.inner_product(np.array([1., 2, 3]), np.array([4., 5, 6])) == 32.0


def test_reshape_roundtrip():
    imgs = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    flat, back = tm.reshape_roundtrip(imgs)
    assert flat.shape == (2, 12)
    assert np.array_equal(back, imgs)
    assert np.array_equal(flat[1], imgs[1].ravel())


def test_svd_reconstruction():
    img = tm.synth_document_image()
    full = min(img.shape)
    assert np.allclose(tm.svd_low_rank(img, full), img)
    rows, _ = tm.svd_compression_table(img, [1, 5, 20])
    errs = [r["relative_error"] for r in rows]
    assert errs[0] > errs[1] > errs[2]
    for r in rows:  # Eckart-Young: error equals the discarded singular-value energy
        assert r["relative_error"] == pytest.approx(r["theory_error"], rel=1e-8)


def test_simple_gradient_check():
    assert tm.gradient_check_demo() < 1e-8


# ---------------------------------------------------------------- neurons
def test_mp_truth_tables():
    assert [o for _, o in mp_and().truth_table()] == [0, 0, 0, 1]
    assert [o for _, o in mp_or().truth_table()] == [0, 1, 1, 1]
    assert [o for _, o in mp_not().truth_table()] == [1, 0]
    assert mp_xor_search()["xor_solutions_found"] == 0


# -------------------------------------------------------------------- MLP
@pytest.mark.parametrize("loss,act,l2", [("ce", "tanh", 0.0), ("ce", "sigmoid", 0.01),
                                         ("mse", "tanh", 0.0), ("ce", "relu", 0.0)])
def test_mlp_gradient_check(loss, act, l2):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 3))
    y = rng.integers(0, 3, 6)
    model = MLP([3, 5, 4, 3], activation=act, loss=loss, l2=l2, seed=0)
    for k in model.params:  # non-zero biases: avoid z == 0 exactly, where ReLU has a kink
        if k.startswith("b"):
            model.params[k] = rng.normal(0, 0.1, model.params[k].shape)
    errors = check_model_gradients(model, X, y)
    assert max(errors.values()) < 1e-5, errors


def test_xor_solved():
    X, y = make_xor()
    model = MLP([2, 8, 2], activation="tanh", seed=0)
    train(model, X, y, GradientDescent(lr=0.5), epochs=1000)
    assert model.accuracy(X, y) == 1.0


def test_parameter_count_and_hyperparameters():
    m = MLP([2, 4, 3], dropout=0.2)
    assert m.num_parameters() == 2 * 4 + 4 + 4 * 3 + 3
    assert m.hyperparameters()["dropout"] == 0.2


@pytest.mark.parametrize("opt,bs", [(GradientDescent(0.1), None), (GradientDescent(0.05), 16),
                                    (Momentum(0.05, 0.9), None), (Nesterov(0.05, 0.9), None)])
def test_optimizers_reduce_loss(opt, bs):
    X, y = make_moons(100, 0.2, seed=0)
    model = MLP([2, 8, 2], seed=0)
    initial = model.data_loss(model.forward(X)[0], y)
    hist = train(model, X, y, opt, epochs=30, batch_size=bs)
    assert hist["train_loss"][-1] < initial


# --------------------------------------------------------- learning rules
def test_oja_aligns_with_pca():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 2)) @ np.array([[3.0, 1.0], [1.0, 1.0]])
    res = oja_vs_pca(X, lr=0.005, epochs=20)
    assert res["abs_cosine_oja_pc1"] > 0.95
    assert abs(res["final_norm"] - 1) < 0.1


def test_hopfield_recall_and_energy():
    pats = [2 * g.ravel() - 1 for g in letter_glyphs().values()]
    net = Hopfield(25)
    net.store(pats)
    for k, p in enumerate(pats):
        noisy = corrupt(p, 2, seed=k)
        s, energies = net.recall(noisy, seed=k)
        assert np.array_equal(s, p)
        assert all(b <= a + 1e-12 for a, b in zip(energies, energies[1:]))
