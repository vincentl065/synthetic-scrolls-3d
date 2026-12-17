"""Showcase images: (1) PHerc1545 scan / our tracer / ATLAS close-up, (2) whole Paris 4 scan / tracer, (3) from the exact field to the painted block (SS3D)."""
import numpy as np, json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = sys.argv[1]; CM = sys.argv[2] if len(sys.argv) > 2 else "gray"; SUF = "" if CM == "gray" else "_heat"; BG, FG, GR = "#0f0f11", "#e8e8e8", "#9a9a9a"
plt.rcParams.update({"figure.facecolor": BG, "text.color": FG})
d = np.load("pod_2605333/coupe_1545_d_dgf3.npz"); ct, us = d["ct"], d["d_dgf3"]; at = np.load("coupe_1545_atlas.npz")["atlas"]
for name, (sy, sx) in {"A": (slice(1450, 2050), slice(2150, 2950)), "B": (slice(880, 1480), slice(1180, 1980))}.items():
    fig, ax = plt.subplots(1, 3, figsize=(27, 7.6))
    for a, im, t, v in zip(ax, [ct[sy, sx], us[sy, sx], at[sy, sx]], ["CT scan (PHerc1545, never seen in training)", "Prism: DINOvol + SS3D + public ATLAS-15k labels, no teacher", "ATLAS (reference)"], [(40, 200), (0, 255), (0, 255)]):
        a.imshow(im, cmap="gray" if v[0] else CM, vmin=v[0], vmax=v[1], interpolation="lanczos"); a.set_title(t, fontsize=19, color=FG, pad=10); a.axis("off")
    fig.text(0.5, 0.015, "800 x 600 voxels (~7.5 x 5.6 mm) of a 9.4 um scan, one horizontal slice", ha="center", color=GR, fontsize=14)
    plt.subplots_adjust(0.005, 0.06, 0.995, 0.92, 0.02); plt.savefig(OUT + "/compare_1545_zoom%s%s.png" % (name, SUF), dpi=80); plt.close()
p = np.load("pod_2605333/coupe_paris4_d_dgf3.npz"); cp, up = p["ct"], p["d_dgf3"]
fig, ax = plt.subplots(1, 2, figsize=(26, 11.6))
ax[0].imshow(cp, cmap="gray", vmin=30, vmax=170); ax[0].set_title("PHerc Paris 4, whole slice (public 2.4 um scan, binned to 9.6 um)", fontsize=19, pad=10)
ax[1].imshow(up, cmap=CM, vmin=0, vmax=255); ax[1].set_title("our sheet tracer, never trained on Paris 4", fontsize=19, pad=10)
for a in ax: a.axis("off")
plt.subplots_adjust(0.005, 0.01, 0.995, 0.94, 0.02); plt.savefig(OUT + "/paris4_whole_slice%s.png" % SUF, dpi=80); plt.close()
sys.exit(print("ok"))
z = np.load("pod_2605333/jeu_v6/paquet_v6_4.npz"); fig, ax = plt.subplots(3, 5, figsize=(25, 15.6))
for j, i in enumerate([1, 5, 9, 14, 20]):
    f = z["frac"][i].astype(np.float32) / 254; L = np.unpackbits(z["traits"][i], axis=-1)[..., :96]
    ax[0, j].imshow(f[48], cmap="twilight", vmin=-0.5, vmax=0.5); ax[1, j].imshow(z["gen"][i][48], cmap="gray", vmin=30, vmax=220, interpolation="lanczos"); ax[2, j].imshow(z["gen"][i][48], cmap="gray", vmin=30, vmax=220); ax[2, j].contour(L[48], levels=[0.5], colors=["#E69F00"], linewidths=1.3)
for r, t in enumerate(["1. exact sheet phase (every sheet is an integer level)", "2. painted CT block (3D diffusion model)", "3. painted block with its exact sheet centres"]): ax[r, 0].set_title(t, loc="left", fontsize=19, pad=10)
for a in ax.ravel(): a.axis("off")
fig.suptitle("SS3D: from an exact geometry to a CT-looking block (96 x 96 slices of 96\u00b3 blocks)", fontsize=23, y=0.995)
plt.subplots_adjust(0.005, 0.005, 0.995, 0.93, 0.03, 0.12); plt.savefig(OUT + "/ss3d_geometry_to_block.png", dpi=75); plt.close(); print("ok")
