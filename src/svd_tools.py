"""Unelte SVD (convenție: X are N rânduri = imagini vectorizate, d coloane = pixeli).
X = U diag(s) V^T ;  rândurile lui V^T sunt "imaginile singulare" (în spațiul pixelilor)."""
import numpy as np


def center(X, mean=None):
    mean = X.mean(axis=0) if mean is None else mean
    return X - mean, mean


def svd(X):
    return np.linalg.svd(X, full_matrices=False)


def truncate(U, s, Vt, k):
    """Cea mai bună aproximare de rang k (Eckart–Young–Mirsky)."""
    return (U[:, :k] * s[:k]) @ Vt[:k]


def energy_ratio(s):
    e = s ** 2
    return e / e.sum()


def choose_k_by_energy(s, thr=0.95):
    return int(np.searchsorted(np.cumsum(energy_ratio(s)), thr) + 1)


def project(X, Vt, k):
    """Coordonatele (scorurile) în baza primelor k imagini singulare."""
    return X @ Vt[:k].T


def residual_norms(Z, Vk):
    """||z - Vk Vk^T z||_2 pentru fiecare rând z din Z; Vk are coloane ortonormate (d x k)."""
    R = Z - (Z @ Vk) @ Vk.T
    return np.linalg.norm(R, axis=1)
