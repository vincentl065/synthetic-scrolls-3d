"""Synthetic only vs real labels: the same DINOvol tracer trained on SS3D only (SS3D-zero), on the ATLAS-15k labels only, on both (Prism); ATLAS and WSM v2 as references.
Absolute measures on a whole slice of 6 scrolls (slice_measures.json): bar = mean of the 6, dots = each scroll.   python fig_ss3d_zero_vs_real.py <out.png>"""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("slice_measures.json")); rs = ["PHerc1545", "PHerc0191", "PHerc0257", "PHerc0343", "PHerc0358", "PHerc1203"]
BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"
M = (("ss3d", "SS3D-zero: SS3D only, 480 blocks,\nno real label (last blocks fine-tuned)", "#0072B2"), ("a15k", "ATLAS-15k labels only:\n2,880 real cubes (frozen backbone)", "#8c8c8c"), ("ours", "Prism: ATLAS-15k labels + SS3D", "#009E73"), ("atlas", "ATLAS (reference)", "#E69F00"), ("wsm", "WSM v2 (reference)", "#CC79A7"))
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GR, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 14})
fig, ax = plt.subplots(1, 3, figsize=(28, 9.5)); y = np.arange(len(M))[::-1]
P = (("merges", "merges of two sheets\nper 1,000 px of line (lower is better)", "%.1f"), ("n50", "line length N50, px\n(higher is better)", "%.0f"), ("pockets", "grey in air pockets, 0-255\n(lower is better)", "%.0f"))
for a, (k, t, f) in zip(ax, P):
    for yy, (m, lab, col) in zip(y, M):
        v = np.array([R[r][m][k] for r in rs]); a.barh(yy, v.mean(), color=col, height=0.62); a.scatter(v, np.full(len(v), yy), s=28, color=FG, zorder=3, edgecolor=BG)
        a.text(max(v.max(), v.mean()) * 1.03 + 0.5, yy, f % v.mean(), va="center", fontsize=16, weight="bold")
    a.set_yticks(y); a.set_yticklabels([l for _, l, _ in M] if a is ax[0] else [""] * len(M), fontsize=14); a.set_title(t, fontsize=17, weight="bold", pad=12); a.set_xlim(0, a.get_xlim()[1] * 1.15)
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.suptitle("Same DINOvol tracer, different training data: SS3D-zero (synthetic only) beats real ATLAS-15k labels alone; the mix (Prism) merges least", fontsize=22, weight="bold", x=0.01, ha="left", y=0.99)
fig.text(0.01, 0.02, "Whole slice of 6 scrolls (1545, 0191, 0257, 0343, 0358, 1203); these slices were never used for training, but ATLAS-15k has labels elsewhere on PHerc1545. Bar = mean of the 6 scrolls, dots = each scroll. Lines = skeleton above half each model's own median line response; merge = branching point.", color=GR, fontsize=13)
plt.subplots_adjust(0.17, 0.1, 0.99, 0.86, 0.12); plt.savefig(sys.argv[1], dpi=72); print("ok")
