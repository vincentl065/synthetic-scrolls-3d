"""Board of grown segments (segment_compare.py): flattened pages (fibres) of our tracer / ATLAS, map of the gap between the two surfaces, middle slice with both surfaces."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
F, OUT, A, B = sys.argv[1:5]; CM = sys.argv[5] if len(sys.argv) > 5 else "gray"; z = np.load(F); BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"; plt.rcParams.update({"figure.facecolor": BG, "text.color": FG})
gr = [int(k.split("_")[1]) for k in z.files if k.startswith("H_") and k.endswith(A)]; g = max(gr, key=lambda j: np.isfinite(z["H_%d_%s" % (j, A)]).mean() + np.isfinite(z["H_%d_%s" % (j, B)]).mean())
Ha, Hb = z["H_%d_%s" % (g, A)], z["H_%d_%s" % (g, B)]; Pa, Pb = z["page_%d_%s" % (g, A)], z["page_%d_%s" % (g, B)]; m = np.isfinite(Ha) & np.isfinite(Hb); e = np.where(m, np.abs(Ha - Hb), np.nan)
lo, hi = np.nanpercentile(np.concatenate([Pa[np.isfinite(Pa)], Pb[np.isfinite(Pb)]]), [1, 99])
fig, ax = plt.subplots(2, 2, figsize=(24, 13))
for a, p, t in ((ax[0, 0], Pa, "Prism: flattened sheet (%.0f %% of the page grown)" % (100 * np.isfinite(Ha).mean())), (ax[0, 1], Pb, "ATLAS: flattened sheet, same seed (%.0f %% grown)" % (100 * np.isfinite(Hb).mean()))):
    a.imshow(np.nan_to_num(p, nan=lo), cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos"); a.set_title(t, fontsize=18, pad=10)
im = ax[1, 0].imshow(e, cmap="inferno", vmin=0, vmax=12); ax[1, 0].set_title("distance between the two surfaces (vx): same sheet %.0f %%, neighbour sheets %.0f %%" % (100 * np.nanmean(e < 2), 100 * np.nanmean(e > 6)), fontsize=16, pad=10)
cb = plt.colorbar(im, ax=ax[1, 0], fraction=0.025); cb.ax.yaxis.set_tick_params(color=FG); plt.setp(cb.ax.get_yticklabels(), color=FG)
ct = z["ct_mid"]; zz = Ha.shape[0] // 2; ax[1, 1].imshow(ct, cmap="gray", vmin=40, vmax=200); xs = np.arange(Ha.shape[1])
if int(z["axe"]) == 1: ax[1, 1].plot(xs, Ha[zz], color="#56B4E9", lw=2.2, label="Prism"); ax[1, 1].plot(xs, Hb[zz], color="#E69F00", lw=2.2, ls="--", label="ATLAS")
else: ax[1, 1].plot(Ha[zz], xs, color="#56B4E9", lw=2.2, label="Prism"); ax[1, 1].plot(Hb[zz], xs, color="#E69F00", lw=2.2, ls="--", label="ATLAS")
ax[1, 1].set_title("middle slice of the block with both surfaces", fontsize=16, pad=10); l = ax[1, 1].legend(fontsize=14, loc="lower right", facecolor=BG, labelcolor=FG)
for a in ax.ravel(): a.axis("off")
fig.suptitle("Segment grown from the same seed with the same algorithm, %s (512 x 256 vx, ~4.8 x 2.4 mm)" % (sys.argv[6] if len(sys.argv) > 6 else ""), fontsize=21, y=0.995)
plt.subplots_adjust(0.01, 0.01, 0.97, 0.92, 0.05, 0.12); plt.savefig(OUT, dpi=70); print("ok seed", g)
