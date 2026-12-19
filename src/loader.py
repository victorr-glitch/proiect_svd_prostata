"""Încărcarea datelor REALE (opțional): foldere data/real/inflamatie/*.png și data/real/cancer/*.png,
fiecare fișier = un patch decupat din regiunea de interes (ROI), imagine în tonuri de gri.
Datele trebuie anonimizate și folosite conform licenței setului (ex. PROSTATEx / TCIA)."""
import glob
import os
import numpy as np
from matplotlib.image import imread
from scipy.ndimage import zoom


def load_folder(root, size=64):
    X, y = [], []
    for label, name in enumerate(["inflamatie", "cancer"]):
        for f in sorted(glob.glob(os.path.join(root, name, "*.png"))):
            im = imread(f)
            if im.ndim == 3:
                im = im[..., :3].mean(axis=2)
            im = zoom(im, (size / im.shape[0], size / im.shape[1]), order=1)
            im = (im - im.min()) / (np.ptp(im) + 1e-9)
            X.append(im.ravel())
            y.append(label)
    return np.array(X), np.array(y)
