"""Boards for the DINOvol tracers: slice of PHerc1545 or whole slice of Paris 4, tracers given as arguments (name=file:key), + share of long lines.
    python board_dino.py 1545|paris4 <out.png> "title=file.npz:key" ..."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.morphology import skeletonize; from scipy import ndimage as ndi
WHAT, OUT = sys.argv[1:3]; R = {}; ct = None
for a in sys.argv[3:]:
    t, r = a.split("="); f, k = r.split(":"); d = np.load(f); R[t] = d[k]; ct = d["ct"] if ct is None and "ct" in d.files else ct
H, W = ct.shape; R = {t: r for t, r in R.items() if r.shape == ct.shape}
for n, r in R.items():
    sq = skeletonize(r > 127); lab, k = ndi.label(sq, np.ones((3, 3))); t = np.bincount(lab.ravel())[1:]; print("LINES %s | pixels %d | pieces %d | >= 200 px : %.1f %% | >= 500 px : %.1f %%" % (n, sq.sum(), k, 100 * t[t >= 200].sum() / max(t.sum(), 1), 100 * t[t >= 500].sum() / max(t.sum(), 1)), flush=True)
Z = [(slice(None), slice(None), "whole section"), (slice(1500, 2100), slice(2200, 3000), "zoom A"), (slice(900, 1500), slice(1200, 2000), "zoom B")] if WHAT == "1545" else [(slice(None), slice(None), "whole section"), (slice(H // 2 - 300, H // 2 + 300), slice(W // 2 - 400, W // 2 + 400), "zoom A (centre)"), (slice(H // 4 - 300, H // 4 + 300), slice(3 * W // 4 - 400, 3 * W // 4 + 400), "zoom B")]
name = "PHerc1545" if WHAT == "1545" else "PHerc Paris 4 (9.6 um)"; n = len(R) + 1; fig, ax = plt.subplots(3, n, figsize=(7 * n, 17.5))
for i, (sy, sx, t) in enumerate(Z):
    ax[i, 0].imshow(ct[sy, sx], cmap="gray", vmin=40 if WHAT == "1545" else 30, vmax=200 if WHAT == "1545" else 170); ax[i, 0].set_title("CT scan, %s, %s" % (name, t), fontsize=15)
    for j, (m, r) in enumerate(R.items()): ax[i, j + 1].imshow(r[sy, sx], cmap="gray", vmin=0, vmax=255); ax[i, j + 1].set_title(m, fontsize=15)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(OUT, dpi=70); print("BOARD_OK", OUT)
