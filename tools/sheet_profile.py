"""Does the painter draw the sheets? Mean profile of the scan as a function of the 3D distance to the line (sheet centre), inside the material: real (painter maps) against painted SS3D."""
import numpy as np, sys
from scipy import ndimage as ndi
def profile(ct, D):
    m = ndi.gaussian_filter((ct > 70).astype(np.float32), 3.0) > 0.5; d = np.rint(D).astype(int); ok = m & (d <= 7); return np.bincount(d[ok], ct[ok].astype(float), 8), np.bincount(d[ok], minlength=8)
def summary(name, S, N):
    p = S / np.maximum(N, 1); print("%-34s" % name, " ".join("%5.1f" % v for v in p), "| dip (0-1 vx minus 5-6 vx) : %+.1f" % (p[:2].mean() - p[5:7].mean()), flush=True)
print("%-34s" % "distance to the line (vx)", " ".join("%5d" % v for v in range(8)))
for r in ("PHerc0306B", "PHerc0814"):
    z = np.load("data/jeu3_wsm/%s.npz" % r); S = np.zeros(8); N = np.zeros(8)
    for i in range(0, len(z["ct"]), max(1, len(z["ct"]) // 12))[:12]:
        s, n = profile(z["ct"][i], z["dist"][i].astype(np.float32) / 4); S += s; N += n
    summary("REAL " + r + " (WSM lines)", S, N)
for f in sys.argv[1:]:
    z = np.load(f); S = np.zeros(8); N = np.zeros(8)
    for i in range(0, len(z["gen"]), 2):
        L = np.unpackbits(z["traits"][i], axis=-1).astype(bool)[:, :, :z["gen"].shape[3]]; s, n = profile(z["gen"][i], ndi.distance_transform_edt(~L)); S += s; N += n
    summary("SS3D " + f, S, N)
