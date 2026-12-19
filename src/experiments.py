"""Rulează întregul experiment: python -m src.experiments [--real data/real]"""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from . import svd_tools as st
from .classify import SubspaceClassifier, SVDLDA, RawCentroid
from .synthetic import make_dataset, N
from .loader import load_folder

OUT = "results"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})


def metrics(model, X, y):
    pred, score = model.predict(X), model.decision_function(X)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(acc=(tp + tn) / len(y), sens=tp / (tp + fn), spec=tn / (tn + fp),
                auc=roc_auc_score(y, score), cm=[[int(tn), int(fp)], [int(fn), int(tp)]])


def cv_acc(make, X, y, folds=5, seed=0):
    accs = []
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        accs.append((make().fit(X[tr], y[tr]).predict(X[va]) == y[va]).mean())
    return float(np.mean(accs)), float(np.std(accs))


def show(ax, v, title="", cmap="gray", sym=False):
    im = v.reshape(N, N)
    kw = dict(vmin=-np.abs(im).max(), vmax=np.abs(im).max()) if sym else dict(vmin=0, vmax=1)
    ax.imshow(im, cmap="coolwarm" if sym else cmap, **kw)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main(real=None):
    if real:
        X, y = load_folder(real, N)
        print(f"Date reale: {len(y)} patch-uri")
    else:
        X, y = make_dataset(300, seed=42)
        print(f"Date sintetice: {len(y)} patch-uri ({N}x{N})")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
    res = {"n_train": int(len(ytr)), "n_test": int(len(yte))}

    # Fig. 1 - exemple + medii
    fig, ax = plt.subplots(3, 4, figsize=(7, 5.4))
    for c, name in enumerate(["Inflamație", "Cancer"]):
        idx = np.where(y == c)[0][:3]
        for j, i in enumerate(idx):
            show(ax[j, 2 * c], X[i], f"{name} #{j+1}")
        show(ax[0, 2 * c + 1], X[y == c].mean(0), f"Media: {name}")
        show(ax[1, 2 * c + 1], X[y == c].std(0) / X.std(0).max(), "Abatere std. (norm.)")
        ax[2, 2 * c + 1].axis("off")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_exemple.png"); plt.close(fig)

    # SVD pe setul de antrenare centrat
    Xc, mu = st.center(Xtr)
    U, s, Vt = st.svd(Xc)
    ratio, cum = st.energy_ratio(s), np.cumsum(st.energy_ratio(s))
    res["k_95pct_energie"] = st.choose_k_by_energy(s, 0.95)
    res["energie_primele_5"] = [float(r) for r in ratio[:5]]

    # Fig. 2 - spectrul singular
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    ax[0].semilogy(s[:60], "o-", ms=3); ax[0].set_xlabel("i"); ax[0].set_ylabel(r"$\sigma_i$")
    ax[0].set_title("Valori singulare (scară log)")
    ax[1].plot(cum[:60], "o-", ms=3); ax[1].axhline(0.95, ls="--", c="r", lw=.8)
    ax[1].set_xlabel("k"); ax[1].set_title(r"Energie cumulată (raport)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_spectru.png"); plt.close(fig)

    # Fig. 3 - imagini singulare
    fig, ax = plt.subplots(2, 4, figsize=(7, 3.8))
    for i, a in enumerate(ax.ravel()):
        show(a, Vt[i], rf"$v_{i+1}$ ({100*ratio[i]:.1f}%)", sym=True)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_imagini_singulare.png"); plt.close(fig)

    # Fig. 4 - reconstrucții + verificare Eckart-Young
    ks = [1, 3, 10, 30]
    i0 = np.where(ytr == 1)[0][0]
    fig, ax = plt.subplots(1, 5, figsize=(8, 2.0))
    show(ax[0], Xtr[i0], "Original")
    for a, k in zip(ax[1:], ks):
        show(a, np.clip(st.truncate(U, s, Vt, k)[i0] + mu, 0, 1), f"k={k}")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_reconstructii.png"); plt.close(fig)
    ey = []
    for k in (1, 5, 10, 30):
        err = np.linalg.norm(Xc - st.truncate(U, s, Vt, k), "fro")
        ey.append(dict(k=k, eroare_fro=float(err), formula=float(np.sqrt((s[k:] ** 2).sum()))))
    res["eckart_young_verificare"] = ey

    # Fig. 5 - scoruri PC1/PC2 (setul de antrenare)
    Z = st.project(Xc, Vt, 2)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for c, col, nm in [(0, "tab:blue", "Inflamație"), (1, "tab:red", "Cancer")]:
        ax.scatter(Z[ytr == c, 0], Z[ytr == c, 1], s=8, c=col, alpha=.6, label=nm)
    ax.set_xlabel("scor pe $v_1$"); ax.set_ylabel("scor pe $v_2$"); ax.legend()
    ax.set_title("Proiecția pe primele 2 componente SVD")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_scoruri.png"); plt.close(fig)

    # Selecția lui k prin validare încrucișată (doar pe antrenare)
    kgrid = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80]
    cvt = {"subspatii": [], "svd_lda": []}
    for k in kgrid:
        cvt["subspatii"].append(cv_acc(lambda: SubspaceClassifier(k), Xtr, ytr))
        cvt["svd_lda"].append(cv_acc(lambda: SVDLDA(k), Xtr, ytr))
    res["cv"] = {"k": kgrid, **cvt}
    best = {m: kgrid[int(np.argmax([a for a, _ in v]))] for m, v in cvt.items()}
    res["k_ales"] = best

    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for m, lab in [("subspatii", "Subspații SVD / clasă"), ("svd_lda", "SVD + LDA")]:
        ax.errorbar(kgrid, [a for a, _ in cvt[m]], [d for _, d in cvt[m]], marker="o", ms=3, capsize=2, label=lab)
    ax.set_xlabel("k (nr. componente)"); ax.set_ylabel("acuratețe CV (5-fold)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6_k_cv.png"); plt.close(fig)

    # Evaluare finală pe setul de test (neatins)
    models = {
        "Subspații SVD / clasă": SubspaceClassifier(best["subspatii"]).fit(Xtr, ytr),
        "SVD + LDA": SVDLDA(best["svd_lda"]).fit(Xtr, ytr),
        "Centroid pe pixeli (fără SVD)": RawCentroid().fit(Xtr, ytr),
    }
    res["test"] = {n: metrics(m, Xte, yte) for n, m in models.items()}

    # Fig. 7 - robustețe la zgomot + verificare Weyl
    rng = np.random.default_rng(7)
    sigmas = [0, .05, .1, .2, .3, .4]
    rob = {n: [] for n in models}
    weyl = []
    for sg in sigmas:
        E = sg * rng.standard_normal(Xte.shape)
        for n, m in models.items():
            rob[n].append(float((m.predict(Xte + E) == yte).mean()))
        s2 = st.svd(st.center(Xte + E)[0])[1]; s0 = st.svd(st.center(Xte)[0])[1]
        weyl.append(dict(sigma=sg, max_dif_sv=float(np.abs(s2 - s0).max()), norma_E=float(np.linalg.norm(E, 2))))
    res["robustete_zgomot"] = {"sigma": sigmas, **rob}
    res["weyl_verificare"] = weyl
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for n, v in rob.items():
        ax.plot(sigmas, v, "o-", ms=3, label=n)
    ax.set_xlabel(r"$\sigma$ zgomot gaussian adăugat (test)"); ax.set_ylabel("acuratețe"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig7_zgomot.png"); plt.close(fig)

    with open(f"{OUT}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("k_95pct_energie", "k_ales", "test")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None, help="folder cu date reale (inflamatie/, cancer/)")
    main(ap.parse_args().real)
