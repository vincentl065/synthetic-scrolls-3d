"""Overview figure of SS3D (dark background, Okabe-Ito colours, readable by colour-blind people)."""
import json, numpy as np, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1]; S = json.load(open(D + "/stats_blocks.json")); M = json.load(open(D + "/measures_1545.json"))
BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"; BL, OR, VE, GREY, MA, RO = "#56B4E9", "#E69F00", "#009E73", "#8c8c8c", "#0072B2", "#CC79A7"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GR, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 13})
fig = plt.figure(figsize=(26, 14.5)); gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.42, left=0.05, right=0.98, top=0.86, bottom=0.08)
fig.text(0.012, 0.955, "Synthetic Scrolls 3D (SS3D): synthetic 3D papyrus blocks with an exact sheet geometry", fontsize=27, weight="bold")
fig.text(0.012, 0.915, "480 painted blocks of 96\u00b3 voxels at ~9 \u00b5m, every sheet known exactly (position, orientation, winding). Prism, the sheet tracer, trained on SS3D + the public ATLAS-15k surface labels (MIT), no teacher model.", fontsize=16, color=GR)
def style_axis(ax, t):
    ax.set_title(t, loc="left", fontsize=18, weight="bold", pad=12); [ax.spines[s].set_visible(False) for s in ("top", "right")]
# 1. dataset
ax = fig.add_subplot(gs[0, 0]); style_axis(ax, "1. The dataset: 480 blocks")
L = [("tidy sheets", S["tidy"]["blocks"], BL), ("hard: fused", S["hard"]["classes"]["fused"], OR), ("hard: medium", S["hard"]["classes"]["medium"], OR), ("hard: loose", S["hard"]["classes"]["loose"], OR)]
b = ax.bar(range(4), [l[1] for l in L], color=[l[2] for l in L], width=0.65)
for r, l in zip(b, L): ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 6, str(l[1]), ha="center", fontsize=15, weight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels([l[0] for l in L], fontsize=13); ax.set_ylabel("blocks"); ax.set_ylim(0, 390)
f = S["hard"]["features"]; ft = S["tidy"]["features"]
ax.text(0.98, 0.97, "hard blocks also carry: folds %d, faults %d,\ncrushed zones %d, tears %d, pockets %d\n\nsheet spacing (median): %.1f vx tidy, %.1f vx hard\nvoid fraction (median): %.0f %% tidy, %.0f %% hard" % (f["fold"], f["fault"], f["crushed"], f["tear"], f["pocket"], S["tidy"]["sheet_spacing_vx"]["median"], S["hard"]["sheet_spacing_vx"]["median"], 100 * S["tidy"]["void_fraction"]["median"], 100 * S["hard"]["void_fraction"]["median"]), transform=ax.transAxes, ha="right", va="top", fontsize=12.5, color=GR)
# 2. line length, mean of the 6 whole slices
BV = json.load(open(D + "/slice_measures.json")); RS = ["PHerc1545", "PHerc0191", "PHerc0257", "PHerc0343", "PHerc0358", "PHerc1203"]
ax = fig.add_subplot(gs[0, 1]); style_axis(ax, "2. Whole slices of 6 scrolls: line length")
B = [("DINOvol,\nATLAS-15k labels only", "a15k", GREY), ("SS3D-zero: SS3D only\n(480 blocks, no real label)", "ss3d", MA), ("Prism:\nATLAS-15k labels + SS3D", "ours", VE), ("ATLAS", "atlas", OR), ("WSM v2\n(phase lines)", "wsm", RO)]
y = np.arange(len(B))[::-1]
for yy, (n, k, c) in zip(y, B):
    v = np.array([BV[r][k]["n50"] for r in RS]); ax.barh(yy, v.mean(), color=c, height=0.62); ax.scatter(v, np.full(6, yy), s=22, color=FG, zorder=3, edgecolor=BG)
    ax.text(v.max() + 10, yy, "%.0f" % v.mean(), va="center", fontsize=15, weight="bold")
ax.set_yticks(y); ax.set_yticklabels([x[0] for x in B], fontsize=13); ax.set_xlim(0, 560); ax.set_xlabel("N50 in px: half of all line length is in unbroken, unbranched pieces at least this long (higher is better)", fontsize=11.5)
ax.text(0.01, -0.2, "Bar = mean of the 6 scrolls, dots = each scroll. Same overlapping tiles and line\nextraction for every model; counts on the predicted lines, no hand labels.", transform=ax.transAxes, fontsize=11.5, color=GR)
# 3. breaks and merges (line length alone rewards merged sheets; the two defects are counted separately)
Q = json.load(open(D + "/measures_1545_v2.json")); BM = json.load(open(D + "/slice_measures.json")); Q["wsm"] = BM["PHerc1545"]["wsm"]
ax = fig.add_subplot(gs[0, 2]); style_axis(ax, "3. PHerc1545 slice: breaks and merges")
N3 = ["ss3d480", "ss3d1152", "ours", "atlas", "wsm"]; lab3 = ["SS3D-zero\n480 blocks", "SS3D only\n1,152 blocks", "Prism", "ATLAS", "WSM v2"]; col3 = [MA, MA, VE, OR, RO]; x3 = np.arange(5); w3 = 0.38
e = [Q[n]["ends"] for n in N3]; m = [Q[n]["merges"] for n in N3]
ax.bar(x3 - w3 / 2, e, w3, color=col3, label="line ends (a sheet stops)"); ax.bar(x3 + w3 / 2, m, w3, color=col3, hatch="xx", edgecolor=BG, label="merges (two sheets joined)")
for i in range(5): ax.text(x3[i] - w3 / 2, e[i] + 0.4, "%.0f" % e[i], ha="center", fontsize=14, weight="bold"); ax.text(x3[i] + w3 / 2, m[i] + 0.4, "%.1f" % m[i], ha="center", fontsize=14, weight="bold")
ax.set_xticks(x3); ax.set_xticklabels(lab3, fontsize=12.5); ax.set_ylabel("per 1,000 px of line, lower is better"); ax.set_ylim(0, 30)
l3 = ax.legend(frameon=False, fontsize=12.5, loc="upper right"); [h.set_color("#bbbbbb") for h in l3.legend_handles]
ax.text(0.0, -0.3, "each model thresholded at half its own line response; ATLAS and WSM v2\nrun with the same overlapping tiles as Prism (WSM: phase lines, same width)", transform=ax.transAxes, fontsize=11, color=GR)
# 4. background
N = ["small_a15k", "small_mix_old", "dino_a15k", "ours", "atlas", "wsm"]; lab = ["small,\nA15k", "small,\nA15k+SS3D\n(old)", "DINOvol,\nA15k", "Prism", "ATLAS", "WSM v2"]; col = [GREY, BL, GREY, VE, OR, RO]
ax = fig.add_subplot(gs[1, 0]); style_axis(ax, "4. Clean background (0 = black)")
x = np.arange(6); w = 0.38; g1 = [Q[n]["outside"] for n in N]; g2 = [Q[n]["pockets"] for n in N]
ax.bar(x - w / 2, g1, w, color=col, label="outside the scroll"); ax.bar(x + w / 2, g2, w, color=col, hatch="..", edgecolor=BG, label="air pockets inside")
for i in range(6): ax.text(x[i] - w / 2, g1[i] + 2, "%.0f" % g1[i], ha="center", fontsize=13); ax.text(x[i] + w / 2, g2[i] + 2, "%.0f" % g2[i], ha="center", fontsize=13)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=12); ax.set_ylabel("mean response (0-255), lower is better"); ax.set_ylim(0, 120)
l = ax.legend(frameon=False, fontsize=12.5, loc="upper right"); ax.text(0.01, -0.3, "A15k = public ATLAS-15k surface labels (MIT): partial real labels, no ATLAS weights used.", transform=ax.transAxes, fontsize=11.5, color=GR); [h.set_color("#bbbbbb") for h in l.legend_handles]
# 5. 6-scroll benchmark
ax = fig.add_subplot(gs[1, 1]); style_axis(ax, "5. Whole slices of 6 scrolls: merges")
RS = ["PHerc1545", "PHerc0191", "PHerc0257", "PHerc0343", "PHerc0358", "PHerc1203"]; xm = np.arange(6); wm = 0.27
for j, (n, lb, cl) in enumerate((("ours", "Prism", VE), ("atlas", "ATLAS", OR), ("wsm", "WSM v2", RO))):
    vv = [BM[r][n]["merges"] for r in RS]; ax.bar(xm + (j - 1) * wm, vv, wm, color=cl, label=lb)
    for i in range(6): ax.text(xm[i] + (j - 1) * wm, vv[i] + 0.3, "%.1f" % vv[i], ha="center", fontsize=10)
ax.set_xticks(xm); ax.set_xticklabels([r.replace("PHerc", "") for r in RS], fontsize=13); ax.set_ylabel("merges per 1,000 px of line, lower is better")
ax.legend(frameon=False, fontsize=12.5, loc="upper left"); ax.text(0.01, -0.22, "None of these scrolls seen by Prism; same overlapping tiles and line extraction for all.", transform=ax.transAxes, fontsize=11.5, color=GR)
# 6. orientation
ax = fig.add_subplot(gs[1, 2]); style_axis(ax, "6. Sheet orientation vs hand traces")
O = [("0191", 7, 6), ("0257", 15, 12), ("0343", 9, 7), ("0358", 7, 7), ("1203", 10, 8), ("0125", 6, 3)]
b = ax.bar(np.arange(6) - 0.2, [o[1] for o in O], color=VE, width=0.38, label="Prism"); b2 = ax.bar(np.arange(6) + 0.2, [o[2] for o in O], color=OR, width=0.38, label="ATLAS")
for r, o in zip(b, O): ax.text(r.get_x() + r.get_width() / 2, o[1] + 0.8, "%d\u00b0" % o[1], ha="center", fontsize=13, weight="bold")
for r, o in zip(b2, O): ax.text(r.get_x() + r.get_width() / 2, o[2] + 0.8, "%d\u00b0" % o[2], ha="center", fontsize=13)
ax.legend(frameon=False, fontsize=12.5, loc="upper left")
ax.axhline(60, color=GR, ls=":", lw=1.5); ax.text(4.2, 56.5, "random: 60\u00b0", color=GR, fontsize=12)
ax.set_xticks(range(6)); ax.set_xticklabels(["PHerc" + o[0] for o in O], fontsize=12); ax.set_ylabel("median angle error (degrees), lower is better"); ax.set_ylim(0, 66)
ax.text(0.01, -0.2, "All 48 cubes, median: Prism 8.7\u00b0 (86 % within 30\u00b0), ATLAS 7.0\u00b0 (93 %).", transform=ax.transAxes, fontsize=11.5, color=GR)
plt.savefig(D + "/figures/ss3d_overview.png", dpi=90); print("ok")
