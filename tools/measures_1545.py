"""Common measures on the slice of PHerc1545 (z 13,376, never seen in training) for every tracer: continuity, line ends, branching points, background."""
import numpy as np, json, sys
from skimage.morphology import skeletonize; from scipy import ndimage as ndi
ct = np.load("coupe_1545_r_seul.npz")["ct"]; inside = ct > 0; smooth = ndi.gaussian_filter(ct.astype(np.float32), 2)
solid = ndi.binary_fill_holes(ndi.binary_opening(smooth > 70, iterations=8)); outside = inside & ~solid & (smooth < 60); pockets = ndi.binary_erosion(smooth < 60, iterations=2) & solid
M = {"small U-Net, ATLAS-15k labels only": ("coupe_1545_r_seul.npz", "r_seul"), "small U-Net, ATLAS-15k labels + SS3D (old blocks)": ("coupe_1545_r_ss3d.npz", "r_ss3d"), "small U-Net, SS3D only": ("coupe_1545_t_nuit.npz", "t_nuit"),
     "DINOvol, ATLAS-15k labels only": ("pod_2605333/coupe_1545_d_seul.npz", "d_seul"), "DINOvol + SS3D (tidy blocks)": ("pod_2605333/coupe_1545_d_ss3d2.npz", "d_ss3d2"), "DINOvol + SS3D, fine-tuned (final)": ("pod_2605333/coupe_1545_d_dgf3.npz", "d_dgf3"), "ATLAS (reference)": ("coupe_1545_atlas.npz", "atlas")}
K = np.ones((3, 3)); R = {}
for n, (f, k) in M.items():
    r = np.load(f)[k]; sq = skeletonize(r > 127); lab, nb = ndi.label(sq, K); t = np.bincount(lab.ravel())[1:]; neigh = ndi.convolve(sq.astype(np.uint8), K.astype(np.uint8), mode="constant") - 1
    R[n] = dict(line_px=int(sq.sum()), pieces=int(nb), share_ge200=float(t[t >= 200].sum() / t.sum()), share_ge500=float(t[t >= 500].sum() / t.sum()), ends_per_1000=float(1000 * (sq & (neigh == 1)).sum() / sq.sum()), junctions_per_1000=float(1000 * (sq & (neigh >= 3)).sum() / sq.sum()), grey_outside=float(r[outside].mean()), grey_pockets=float(r[pockets].mean()))
    print(n, {a: round(b, 3) for a, b in R[n].items()}, flush=True)
json.dump(R, open(sys.argv[1], "w"), indent=1)
