"""Images of the multi-scroll benchmark: for each scroll, 2 windows of 800 x 600 vx drawn AT RANDOM (fixed seed) among those full of papyrus,
CT / Prism / ATLAS / WSM v2 (phase lines, if the slice exists), in grey and in heat. No hand picking.
    python fig_multi.py   -> figures/multi_<scroll>.png and _heat.png"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
G = "E:/vesuvius/rouleau_synthetique/realisme14/gonfle/"; O = "E:/vesuvius/rouleau_synthetique/publication/ss3d_hf/figures/"; BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"; plt.rcParams.update({"figure.facecolor": BG, "text.color": FG})
SRC = {"PHerc1545": (G + "pod_2607325/coupe_1545_d_v2.npz", "d_v2", G + "coupe_1545_atlas_recouv.npz")}
for r in ("PHerc0191", "PHerc0257", "PHerc0343", "PHerc0358", "PHerc1203"): SRC[r] = (G + "pod_2607733/coupe_bm_%s.npz" % r, "d_v2", G + "pod_2607733/coupe_bm_%s.npz" % r)
rng = np.random.default_rng(17)
for scroll, (fu, ku, fa) in SRC.items():
    d = np.load(fu); ct, us = d["ct"], d[ku]; at = np.load(fa)["atlas3dink"]; fw = G + "pod_2607733/coupe_wsm_%s.npz" % scroll; ws = __import__("wsm_format").wsm_lines(fw) if os.path.exists(fw) else None
    pap = ndi.uniform_filter((ndi.gaussian_filter(ct.astype(np.float32), 2) > 0.65 * np.median(ct[ct > 0])).astype(np.float32), (600, 800))
    ys, xs = np.nonzero(pap[300:-300:50, 400:-400:50] > 0.85); ys, xs = ys * 50 + 300, xs * 50 + 400; F = []
    for i in rng.permutation(len(ys)):
        if all(abs(ys[i] - a) > 600 or abs(xs[i] - b) > 800 for a, b in F): F.append((ys[i], xs[i]))
        if len(F) == 2: break
    cols = [("CT scan", ct, None), ("Prism (SS3D + ATLAS-15k labels)", us, 1), ("ATLAS", at, 1)] + ([("WSM v2 (phase lines)", ws, 1)] if ws is not None else [])
    for cm, suf in (("gray", ""), ("inferno", "_heat")):
        fig, ax = plt.subplots(len(F), len(cols), figsize=(8.5 * len(cols), 6.6 * len(F)), squeeze=False)
        for i, (cy, cx) in enumerate(F):
            sy, sx = slice(cy - 300, cy + 300), slice(cx - 400, cx + 400)
            for k, (t, r, m) in enumerate(cols):
                ax[i, k].imshow(r[sy, sx], cmap="gray" if m is None else cm, vmin=40 if m is None else 0, vmax=200 if m is None else 255, interpolation="lanczos"); ax[i, k].set_title(t, fontsize=18, pad=8); ax[i, k].axis("off")
        fig.suptitle("%s, whole-slice prediction, 2 random 800 x 600 vx windows (no picking)" % scroll, fontsize=22, weight="bold", y=0.995)
        plt.subplots_adjust(0.005, 0.01, 0.995, 0.93, 0.02, 0.1); plt.savefig(O + "multi_%s%s.png" % (scroll, suf), dpi=62); plt.close()
    print(scroll, F, "wsm" if ws is not None else "")
