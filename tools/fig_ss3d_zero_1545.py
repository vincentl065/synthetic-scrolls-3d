"""Whole slice of PHerc1545 + 2 zooms: CT / SS3D-zero (no real label) / Prism / ATLAS (overlapping tiles) / WSM v2 (common format).
    python fig_ss3d_zero_1545.py -> post_images/3_ss3d_only_1545(_heat).png"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "E:/vesuvius/rouleau_synthetique/publication/ss3d_hf"); from wsm_format import wsm_lines
G = "E:/vesuvius/rouleau_synthetique/realisme14/gonfle/"; O = "E:/vesuvius/rouleau_synthetique/publication/ss3d_hf/post_images/"; BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"
plt.rcParams.update({"figure.facecolor": BG, "text.color": FG})
d = np.load(G + "pod_2607325/coupe_1545_d_v2.npz"); ct, pr = d["ct"], d["d_v2"]; ss = np.load(G + "pod_2606590/coupe_1545_d_ss3dseul_dg.npz")["d_ss3dseul_dg"]
at = np.load(G + "coupe_1545_atlas_recouv.npz")["atlas3dink"]; ws = wsm_lines(G + "pod_2607733/coupe_wsm_PHerc1545.npz")
assert ss.shape == ct.shape == at.shape == ws.shape
C = [("CT scan, PHerc1545", ct, True), ("SS3D-zero (SS3D only, no real label)", ss, False), ("Prism (SS3D + ATLAS-15k labels)", pr, False), ("ATLAS (same overlapping tiles)", at, False), ("WSM v2 (phase lines, same tiles)", ws, False)]
Z = [("whole section", slice(None), slice(None)), ("zoom A", slice(1450, 2050), slice(2150, 2950)), ("zoom B", slice(880, 1480), slice(1180, 1980))]
for cm, suf in (("gray", ""), ("inferno", "_heat")):
    fig, ax = plt.subplots(3, 5, figsize=(40, 19.5))
    for i, (zn, sy, sx) in enumerate(Z):
        for k, (t, r, is_ct) in enumerate(C):
            im = r[sy, sx]; im = im[::4, ::4] if i == 0 else im
            ax[i, k].imshow(im, cmap="gray" if is_ct else cm, vmin=40 if is_ct else 0, vmax=200 if is_ct else 255, interpolation="lanczos"); ax[i, k].set_title(t + (", " + zn if is_ct else ""), fontsize=18, pad=8); ax[i, k].axis("off")
    fig.suptitle("PHerc1545, never seen by the tracers: SS3D-zero, trained on SS3D only, already finds the sheets", fontsize=26, weight="bold", y=0.995)
    fig.text(0.5, 0.006, "Zooms: 800 x 600 voxels (~7.5 x 5.6 mm) of a 9.4 um scan, one horizontal slice. The tracers never saw this scroll (ATLAS-15k has labels on it; the SS3D painter learned scan appearance from 12 scrolls, 1545 included).", ha="center", color=GR, fontsize=16)
    plt.subplots_adjust(0.005, 0.025, 0.995, 0.94, 0.02, 0.1); plt.savefig(O + "3_ss3d_only_1545%s.png" % suf, dpi=55); plt.close()
print("ok")
