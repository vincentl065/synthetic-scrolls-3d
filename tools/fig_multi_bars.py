"""Bar chart of the 6-scroll benchmark (Prism / ATLAS / WSM v2): merges, line length N50, line ends, grey in air pockets.    python fig_multi_bars.py -> post_images/6_multi_scroll_benchmark.png"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("slice_measures.json")); rs = ["PHerc1545", "PHerc0191", "PHerc0257", "PHerc0343", "PHerc0358", "PHerc1203"]
BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"; C = (("ours", "Prism (SS3D + ATLAS-15k labels)", "#009E73"), ("atlas", "ATLAS", "#E69F00"), ("wsm", "WSM v2 (phase lines)", "#CC79A7"))
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG, "xtick.color": FG, "ytick.color": GR, "axes.edgecolor": GR})
fig, ax = plt.subplots(2, 2, figsize=(24, 14)); ax = ax.ravel(); x = np.arange(len(rs)); w = 0.27
P = (("merges", "merges of two sheets per 1,000 px of line (lower is better)", "%.1f"), ("n50", "line length N50 in px: half of all line length sits in\nunbroken, unbranched pieces at least this long (higher is better)", "%.0f"),
     ("ends", "line ends per 1,000 px (lower is better)", "%.0f"), ("pockets", "grey in air pockets inside the scroll, 0-255 (lower is better)", "%.0f"))
for a, (k, t, f) in zip(ax, P):
    for j, (m, lab, col) in enumerate(C):
        v = [R[r][m][k] for r in rs]; a.bar(x + (j - 1) * w, v, w, color=col, label=lab)
        for i in range(len(rs)): a.text(x[i] + (j - 1) * w, v[i], f % v[i], ha="center", va="bottom", fontsize=11, color=FG)
    a.set_xticks(x); a.set_xticklabels([r.replace("PHerc", "") for r in rs], fontsize=14); a.set_title(t, fontsize=15, pad=10)
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=16, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.95))
fig.suptitle("Whole slice of 6 scrolls Prism never saw: Prism, ATLAS and WSM v2 (same overlapping tiles, same line extraction)", fontsize=20, weight="bold")
fig.text(0.5, 0.01, "Lines = skeleton of each model's map above half its own median line response. Merge = branching point of a line. No hand labels on these slices: these are counts on the predicted lines.", ha="center", color=GR, fontsize=13)
plt.subplots_adjust(0.03, 0.06, 0.99, 0.86, 0.12, 0.35); plt.savefig("post_images/6_multi_scroll_benchmark.png", dpi=68); print("ok")
