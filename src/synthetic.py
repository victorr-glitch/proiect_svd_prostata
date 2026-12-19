"""Generator de patch-uri SINTETICE care imită, calitativ, aspectul zonei periferice
a prostatei pe secvența MRI T2 ponderată (nu radiografie clasică).

IMPORTANT: datele sunt simulate, doar pentru demonstrarea metodei matematice.
Descrierea calitativă urmează logica PI-RADS v2.1:
  * cancer      -> leziune FOCALĂ, bine delimitată, hipointensă omogenă ("erased charcoal"),
                   formă lenticulară/rotundă, contur ușor neregulat;
  * inflamație  -> scădere de semnal DIFUZĂ, în pană/bandă, margini estompate,
                   textură eterogenă, scădere mai moderată.
O fracțiune din cazuri este "încrucișată" (cancer cu halou difuz, inflamație cu
focar mic), pentru ca problema să nu fie trivială — în practică cele două se
suprapun parțial.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

N = 64  # latura patch-ului (pixeli)
_yy, _xx = np.mgrid[0:N, 0:N].astype(float)


def _background(rng):
    smooth = gaussian_filter(rng.standard_normal((N, N)), 6)
    smooth /= smooth.std() + 1e-9
    return 0.75 + 0.04 * smooth


def _focal_mask(rng, a, b, irregular=0.18):
    cx, cy = N / 2 + rng.uniform(-9, 9, 2)
    th = rng.uniform(0, np.pi)
    x, y = _xx - cx, _yy - cy
    xr = x * np.cos(th) + y * np.sin(th)
    yr = -x * np.sin(th) + y * np.cos(th)
    ang = np.arctan2(yr, xr)
    # perturbare radială de ordin mic -> contur neregulat (spiculat)
    wob = 1 + irregular * (rng.uniform(-1, 1) * np.cos(2 * ang + rng.uniform(0, 6))
                           + rng.uniform(-1, 1) * np.cos(3 * ang + rng.uniform(0, 6)))
    r = np.sqrt((xr / a) ** 2 + (yr / b) ** 2) / wob
    return (r <= 1.0).astype(float)


def _wedge_mask(rng):
    cx, cy = N / 2 + rng.uniform(-8, 8, 2)
    th0 = rng.uniform(0, 2 * np.pi)
    width = rng.uniform(0.7, 1.4)  # unghi (rad)
    x, y = _xx - cx, _yy - cy
    rad = np.hypot(x, y)
    dth = np.angle(np.exp(1j * (np.arctan2(y, x) - th0)))
    return ((np.abs(dth) <= width / 2) & (rad <= rng.uniform(20, 30))).astype(float)


def make_patch(label, rng, noise=0.03):
    """label = 0 inflamație (prostatită), 1 cancer. Întoarce imagine NxN în [0,1]."""
    img = _background(rng)
    cross = rng.random() < 0.18  # cazuri ambigue
    if label == 1:
        m = _focal_mask(rng, rng.uniform(6, 11), rng.uniform(4, 8))
        m = gaussian_filter(m, rng.uniform(0.7, 1.6))
        img -= rng.uniform(0.28, 0.45) * m
        if cross:  # halou difuz în jurul tumorii
            w = gaussian_filter(_wedge_mask(rng), 4)
            img -= rng.uniform(0.05, 0.12) * w
    else:
        m = gaussian_filter(_wedge_mask(rng), rng.uniform(3, 5))
        het = 1 + 0.5 * gaussian_filter(rng.standard_normal((N, N)), 2) * 3
        img -= rng.uniform(0.14, 0.28) * m * het
        if cross:  # focar mic, relativ bine delimitat
            f = gaussian_filter(_focal_mask(rng, rng.uniform(3, 5), rng.uniform(3, 4)), 1.0)
            img -= rng.uniform(0.15, 0.25) * f
    img += noise * rng.standard_normal((N, N))
    return np.clip(img, 0, 1)


def make_dataset(n_per_class=300, seed=42, noise=0.03):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            X.append(make_patch(label, rng, noise).ravel())
            y.append(label)
    X, y = np.array(X), np.array(y)
    p = rng.permutation(len(y))
    return X[p], y[p]
