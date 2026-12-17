"""Benchmark score during training (checkpoints saved every 2,000 steps)."""
import numpy as np, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"; BL, OR, VE, GREY = "#56B4E9", "#E69F00", "#009E73", "#8c8c8c"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GR, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 14})
step_no = [2, 4, 6, 8, 10, 12]
A = {"DINOvol, ATLAS-15k labels only": ([0.812, 0.802, 0.814, 0.809, 0.808, 0.809], GREY, "s"), "DINOvol, ATLAS-15k labels + SS3D": ([0.822, 0.799, 0.820, 0.814, 0.812, 0.815], BL, "o")}
fig, ax = plt.subplots(figsize=(13, 7))
for n, (v, c, m) in A.items(): ax.plot(step_no, v, m + "-", color=c, lw=2.5, ms=9, label=n)
ax.plot([12, 20], [0.815, 0.819], "o--", color=VE, lw=2.5, ms=9, label="+ fine-tuning of the last 4 backbone blocks\n  and background lesson (final)")
ax.axhline(0.831, color=OR, ls="--", lw=2); ax.text(0.6, 0.8325, "ATLAS 0.831 (same code)", color=OR, fontsize=14, weight="bold")
ax.set_xlabel("training steps (thousands)"); ax.set_ylabel("hand-traced benchmark AUC"); ax.set_ylim(0.79, 0.84); ax.set_xlim(0, 21)
[ax.spines[s].set_visible(False) for s in ("top", "right")]; l = ax.legend(frameon=False, fontsize=13, loc="lower right")
ax.set_title("Training: the benchmark flattens after ~2,000 steps; checkpoint-to-checkpoint noise is about ±0.01", loc="left", fontsize=17, weight="bold", pad=12)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=90); print("ok")
