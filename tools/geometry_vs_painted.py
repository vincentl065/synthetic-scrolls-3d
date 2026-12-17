import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = [("jeu_w/paquet_w_7.npz", 3, 1), ("jeu_w/paquet_w_6.npz", 2, 4), ("jeu_w/paquet_w_7.npz", 11, 6), ("jeu_v4/paquet_v4_5.npz", 7, 7), ("jeu_v4/paquet_v4_2.npz", 21, 12), ("jeu_w/paquet_w_6.npz", 20, 9)]
fig, ax = plt.subplots(3, 6, figsize=(24, 12.6))
for j, (f, i, k) in enumerate(L):
    z = np.load(f); g, fr, rf = z["gen"][i], z["frac"][i], z["ref"][i]
    ax[0, j].imshow(fr[48], cmap="gray"); ax[0, j].set_title("Cube %d: simulator geometry" % k, fontsize=15)
    ax[1, j].imshow(g[48], cmap="gray", vmin=30, vmax=220); ax[1, j].set_title("painted (SS3D)", fontsize=15)
    ax[2, j].imshow(rf[48], cmap="gray", vmin=30, vmax=220); ax[2, j].set_title("'ref' array", fontsize=15)
    print(k, fr.min(), fr.max(), np.unique(fr).size)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig("ap/geometry_vs_painted.png", dpi=60)
