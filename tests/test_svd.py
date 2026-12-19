"""Verificări numerice ale rezultatelor teoretice din raport."""
import numpy as np
import pytest
from src import svd_tools as st
from src.synthetic import make_dataset

rng = np.random.default_rng(0)
A = rng.standard_normal((40, 25))


def test_reconstruction_and_orthogonality():
    U, s, Vt = st.svd(A)
    assert np.allclose((U * s) @ Vt, A)
    assert np.allclose(U.T @ U, np.eye(U.shape[1]))
    assert np.allclose(Vt @ Vt.T, np.eye(Vt.shape[0]))
    assert np.all(np.diff(s) <= 1e-12)


def test_singular_values_are_sqrt_eigs():
    s = st.svd(A)[1]
    lam = np.sort(np.linalg.eigvalsh(A.T @ A))[::-1]
    assert np.allclose(s ** 2, lam)


@pytest.mark.parametrize("k", [1, 3, 10])
def test_eckart_young(k):
    U, s, Vt = st.svd(A)
    Ak = st.truncate(U, s, Vt, k)
    assert np.isclose(np.linalg.norm(A - Ak, 2), s[k])
    assert np.isclose(np.linalg.norm(A - Ak, "fro") ** 2, (s[k:] ** 2).sum())
    for _ in range(50):  # niciun alt rang-k aleator nu bate SVD trunchiat
        B = rng.standard_normal((40, k)) @ rng.standard_normal((k, 25))
        assert np.linalg.norm(A - B, "fro") >= np.linalg.norm(A - Ak, "fro") - 1e-9


def test_weyl_perturbation():
    s = st.svd(A)[1]
    E = 0.1 * rng.standard_normal(A.shape)
    s2 = st.svd(A + E)[1]
    assert np.max(np.abs(s - s2)) <= np.linalg.norm(E, 2) + 1e-12


def test_variance_equals_sigma_sq_over_nminus1():
    X, _ = make_dataset(20, seed=1)
    Xc, _ = st.center(X)
    s = st.svd(Xc)[1]
    C = Xc.T @ Xc / (len(X) - 1)
    lam = np.sort(np.linalg.eigvalsh(C))[::-1][:5]
    assert np.allclose(s[:5] ** 2 / (len(X) - 1), lam)
