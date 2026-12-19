"""Clasificatori bazați pe SVD."""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from . import svd_tools as st


class SubspaceClassifier:
    """Clasificare prin subspații SVD pe clasă (cf. Eldén, 2007).
    Pentru fiecare clasă c: SVD a matricei X_c (centrată cu media GLOBALĂ), baza V_c = primii k
    vectori singulari drepți. Un exemplu z primește clasa cu reziduul minim ||(I - V_c V_c^T) z||."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        Xc, self.mean_ = st.center(X)
        self.classes_ = np.unique(y)
        self.bases_ = {}
        for c in self.classes_:
            _, _, Vt = st.svd(Xc[y == c])
            self.bases_[c] = Vt[: self.k].T
        return self

    def residuals(self, X):
        Z = X - self.mean_
        return np.column_stack([st.residual_norms(Z, self.bases_[c]) for c in self.classes_])

    def decision_function(self, X):
        r = self.residuals(X)
        return r[:, 0] - r[:, 1]  # >0  =>  mai aproape de subspațiul "cancer"

    def predict(self, X):
        return self.classes_[np.argmin(self.residuals(X), axis=1)]


class SVDLDA:
    """Proiecție pe primele k componente SVD (global) + analiză discriminantă liniară."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        Xc, self.mean_ = st.center(X)
        _, _, self.Vt_ = st.svd(Xc)
        self.lda_ = LinearDiscriminantAnalysis().fit(st.project(Xc, self.Vt_, self.k), y)
        return self

    def _z(self, X):
        return st.project(X - self.mean_, self.Vt_, self.k)

    def decision_function(self, X):
        return self.lda_.decision_function(self._z(X))

    def predict(self, X):
        return self.lda_.predict(self._z(X))


class RawCentroid:
    """Baza de comparație: cel mai apropiat centroid în spațiul pixelilor (fără SVD)."""

    def fit(self, X, y):
        self.c_ = np.array([X[y == c].mean(axis=0) for c in (0, 1)])
        return self

    def decision_function(self, X):
        d = np.linalg.norm(X[:, None, :] - self.c_[None], axis=2)
        return d[:, 0] - d[:, 1]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
