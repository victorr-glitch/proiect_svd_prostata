"""Generează docs/rezultate.tex din results/metrics.json (tabelele din raport)."""
import json
r = json.load(open("results/metrics.json", encoding="utf-8"))
L = []
# CV după k
L.append(r"\begin{tabular}{rcc}\toprule $k$ & Subspații SVD / clasă & SVD + LDA \\ \midrule")
for k, a, b in zip(r["cv"]["k"], r["cv"]["subspatii"], r["cv"]["svd_lda"]):
    L.append(f"{k} & {a[0]:.3f} $\\pm$ {a[1]:.3f} & {b[0]:.3f} $\\pm$ {b[1]:.3f} \\\\")
L.append(r"\bottomrule\end{tabular}")
open("docs/tab_cv.tex", "w").write("\n".join(L))
# test
L = [r"\begin{tabular}{lcccc}\toprule Metodă & Acuratețe & Sensibilitate & Specificitate & AUC \\ \midrule"]
for n, m in r["test"].items():
    L.append(f"{n} & {m['acc']:.3f} & {m['sens']:.3f} & {m['spec']:.3f} & {m['auc']:.3f} \\\\")
L.append(r"\bottomrule\end{tabular}")
open("docs/tab_test.tex", "w").write("\n".join(L))
# Eckart-Young
L = [r"\begin{tabular}{rcc}\toprule $k$ & $\|X_c-(X_c)_k\|_F$ (calculat direct) & $\big(\sum_{i>k}\sigma_i^2\big)^{1/2}$ \\ \midrule"]
for e in r["eckart_young_verificare"]:
    L.append(f"{e['k']} & {e['eroare_fro']:.4f} & {e['formula']:.4f} \\\\")
L.append(r"\bottomrule\end{tabular}")
open("docs/tab_ey.tex", "w").write("\n".join(L))
# Weyl
L = [r"\begin{tabular}{ccc}\toprule $\sigma$ zgomot & $\max_i|\sigma_i(A+E)-\sigma_i(A)|$ & $\|E\|_2$ \\ \midrule"]
for w in r["weyl_verificare"][1:]:
    L.append(f"{w['sigma']} & {w['max_dif_sv']:.2f} & {w['norma_E']:.2f} \\\\")
L.append(r"\bottomrule\end{tabular}")
open("docs/tab_weyl.tex", "w").write("\n".join(L))
print("ok", r["n_train"], r["n_test"], r["k_ales"], r["k_95pct_energie"])
