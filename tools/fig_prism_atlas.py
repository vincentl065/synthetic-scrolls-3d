"""Prism vs ATLAS vs WSM v2 (phase lines in the common format, wsm_format.py) on PHerc1545 (breaks and merges) + grey / heat zooms.
    python fig_prism_atlas.py -> figures/prism_atlas_wsm_merges.png, figures/prism_atlas_wsm_1545(_heat).png"""
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.morphology import skeletonize; from scipy import ndimage as ndi
G = "E:/vesuvius/rouleau_synthetique/realisme14/gonfle/"; O = "E:/vesuvius/rouleau_synthetique/publication/ss3d_hf/figures/"
BG, FG, GR, OR, BL, VE = "#0f0f11", "#e8e8e8", "#9a9a9a", "#E69F00", "#56B4E9", "#009E73"; plt.rcParams.update({"figure.facecolor": BG, "text.color": FG}); K = np.ones((3, 3), np.uint8)
d = np.load(G + "pod_2607325/coupe_1545_d_v2.npz"); ct, us = d["ct"], d["d_v2"]; at = np.load(G + "coupe_1545_atlas_recouv.npz")["atlas3dink"]; ws = __import__("wsm_format").wsm_lines(G + "pod_2607733/coupe_wsm_PHerc1545.npz"); RO = "#CC79A7"; sy, sx = slice(880, 1480), slice(1180, 1980)
def marks(a, r):
    s = 0.5 * np.median(r[skeletonize(r > 127)]); sq = skeletonize(r > s); v = ndi.convolve(sq.astype(np.uint8), K, mode="constant") - 1; j = (sq & (v >= 3))[sy, sx]; e = (sq & (v == 1))[sy, sx]
    a.imshow(sq[sy, sx], cmap="gray", vmin=0, vmax=1.6, interpolation="nearest"); y, x = np.nonzero(e); a.scatter(x, y, s=16, c=BL, linewidths=0); y, x = np.nonzero(j); a.scatter(x, y, s=40, c=OR, marker="D", linewidths=0)
fig, ax = plt.subplots(2, 4, figsize=(36, 14))
ax[0, 0].imshow(ct[sy, sx], cmap="gray", vmin=40, vmax=200, interpolation="lanczos"); ax[0, 0].set_title("CT scan, PHerc1545 (never seen by Prism)", fontsize=18, pad=8)
ax[0, 1].imshow(us[sy, sx], cmap="inferno", vmin=0, vmax=255, interpolation="lanczos"); ax[0, 1].set_title("Prism (SS3D + ATLAS-15k labels)", fontsize=18, pad=8)
ax[0, 2].imshow(at[sy, sx], cmap="inferno", vmin=0, vmax=255, interpolation="lanczos"); ax[0, 2].set_title("ATLAS (same overlapping tiles)", fontsize=18, pad=8)
ax[0, 3].imshow(ws[sy, sx], cmap="inferno", vmin=0, vmax=255, interpolation="lanczos"); ax[0, 3].set_title("WSM v2 (phase lines, same tiles)", fontsize=18, pad=8)
marks(ax[1, 1], us.astype(np.float32)); ax[1, 1].set_title("Prism's extracted lines: blue = a sheet stops, orange = two sheets merge", fontsize=15, pad=8)
marks(ax[1, 2], at.astype(np.float32)); ax[1, 2].set_title("same extraction for ATLAS", fontsize=15, pad=8)
marks(ax[1, 3], ws.astype(np.float32)); ax[1, 3].set_title("same extraction for WSM v2", fontsize=15, pad=8)
a = ax[1, 0]; name = ["merges of two sheets\nper 1,000 px of line", "line ends\nper 1,000 px", "grey in air pockets\n(0-255)", "line length N50 (px)\n(higher is better)"]; import json; J = json.load(open("E:/vesuvius/rouleau_synthetique/publication/ss3d_hf/slice_measures.json"))["PHerc1545"]; v = [tuple("%.1f" % J[m]["merges"] for m in ("ours", "atlas", "wsm")), tuple("%.0f" % J[m]["ends"] for m in ("ours", "atlas", "wsm")), tuple("%.0f" % J[m]["pockets"] for m in ("ours", "atlas", "wsm")), tuple("%d" % J[m]["n50"] for m in ("ours", "atlas", "wsm"))]
for i, (n, (x1, x2, x3)) in enumerate(zip(name, v)):
    y = 3 - i; a.text(0.0, y, n, fontsize=16, va="center"); fs = 24; a.text(0.52, y, x1, fontsize=fs, weight="bold", color=VE, va="center"); a.text(0.78, y, x2, fontsize=fs, weight="bold", color=OR, va="center"); a.text(1.04, y, x3, fontsize=fs, weight="bold", color=RO, va="center")
a.text(0.52, 4, "Prism", fontsize=17, color=VE, weight="bold"); a.text(0.78, 4, "ATLAS", fontsize=17, color=OR, weight="bold"); a.text(1.04, 4, "WSM v2", fontsize=17, color=RO, weight="bold"); a.set_xlim(0, 1.3); a.set_ylim(-0.7, 4.5)
a.text(0.0, -0.6, "whole slice of PHerc1545, lines thresholded at half each model's own response", fontsize=13, color=GR)
for x in ax.ravel(): x.axis("off")
fig.suptitle("PHerc1545, whole slice: Prism, ATLAS and WSM v2 with the same tiles and the same line extraction", fontsize=24, weight="bold", y=0.995)
plt.subplots_adjust(0.01, 0.02, 0.99, 0.92, 0.04, 0.12); plt.savefig(O + "prism_atlas_wsm_merges.png", dpi=70); plt.close()
Z = [((slice(1450, 2050), slice(2150, 2950)), "zoom A"), ((slice(880, 1480), slice(1180, 1980)), "zoom B")]
for cm, suf in (("gray", ""), ("inferno", "_heat")):
    fig, ax = plt.subplots(2, 4, figsize=(36, 13.6))
    for i, ((zy, zx), z) in enumerate(Z):
        ax[i, 0].imshow(ct[zy, zx], cmap="gray", vmin=40, vmax=200, interpolation="lanczos"); ax[i, 0].set_title("CT scan, PHerc1545, " + z, fontsize=18, pad=8)
        ax[i, 1].imshow(us[zy, zx], cmap=cm, vmin=0, vmax=255, interpolation="lanczos"); ax[i, 1].set_title("Prism (SS3D + ATLAS-15k labels)", fontsize=18, pad=8)
        ax[i, 2].imshow(at[zy, zx], cmap=cm, vmin=0, vmax=255, interpolation="lanczos"); ax[i, 2].set_title("ATLAS (same overlapping tiles)", fontsize=18, pad=8)
        ax[i, 3].imshow(ws[zy, zx], cmap=cm, vmin=0, vmax=255, interpolation="lanczos"); ax[i, 3].set_title("WSM v2 (phase lines, same tiles)", fontsize=18, pad=8)
    for x in ax.ravel(): x.axis("off")
    fig.suptitle("Prism, ATLAS and WSM v2 on PHerc1545 (never seen by Prism; ATLAS-15k has labels on this scroll)", fontsize=21, y=0.995)
    fig.text(0.5, 0.008, "800 x 600 voxels (~7.5 x 5.6 mm) of a 9.4 um scan, one horizontal slice.", ha="center", color=GR, fontsize=14)
    plt.subplots_adjust(0.005, 0.03, 0.995, 0.93, 0.02, 0.1); plt.savefig(O + "prism_atlas_wsm_1545%s.png" % suf, dpi=72); plt.close()
print("ok")
