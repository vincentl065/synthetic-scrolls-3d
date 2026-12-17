"""FIBRE QUALITY: pieces of sheet are sampled and FLATTENED (the page seen from the front), to compare the papyrus texture rendered by SS3D with that of real segments.
Real: hand-traced surfaces (68 x 68 grids at ~2 vx, normals) -> mean of the scan over -1..+1 vx along the normal.
SS3D: sheet followed in the exact field (frac) from the centre of the block (region growing), same mean over 3 vx.    python fibre_pages.py <out.png> [seed]"""
import os, sys, glob, json, collections, numpy as np
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = sys.argv[1]; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
def page_ss3d(gen, fr, ref):
    f = fr.astype(np.float32) / 254; S, C = np.sin(2 * np.pi * f), np.cos(2 * np.pi * f); g = np.stack([(C * a - S * b) for a, b in zip(np.gradient(S), np.gradient(C))]); ax = int(np.argmax(np.abs(g.reshape(3, -1)).mean(1)))
    f, gen, ref = (np.moveaxis(q, ax, 0) for q in (f, gen, ref)); n = f.shape[0]; a, b = f[:-1], f[1:]; cr = (a <= 0) & (b > 0) & (b - a < 0.5); pos = np.where(cr, np.arange(n - 1)[:, None, None] + (-a) / np.maximum(b - a, 1e-6), np.nan)
    H, W = f.shape[1:]; P = np.full((H, W), np.nan); c0 = (H // 2, W // 2); col = pos[:, c0[0], c0[1]]
    if np.all(np.isnan(col)): return None
    P[c0] = col[np.nanargmin(np.abs(col - n / 2))]; Q = collections.deque([c0])
    while Q:
        y, x = Q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v, u = y + dy, x + dx
            if 0 <= v < H and 0 <= u < W and np.isnan(P[v, u]):
                c = pos[:, v, u]; ok = ~np.isnan(c)
                if ok.any():
                    k = np.nanargmin(np.abs(c - P[y, x]))
                    if abs(c[k] - P[y, x]) < 2.5: P[v, u] = c[k]; Q.append((v, u))
    if np.isnan(P).mean() > 0.25: return None
    yy, xx = np.mgrid[0:H, 0:W]; m = ~np.isnan(P); im = np.full((H, W), np.nan)
    im[m] = np.mean([ndi.map_coordinates(gen.astype(np.float32), [P[m] + d, yy[m], xx[m]], order=1) for d in (-1, 0, 1)], 0); return im
def page_reel(v, P, N):
    n = int(round(len(P) ** 0.5)); G = P.reshape(n, n, 3); Nn = N.reshape(n, n, 3)
    G2 = np.stack([ndi.zoom(G[..., k], 2, order=1) for k in range(3)], -1); N2 = np.stack([ndi.zoom(Nn[..., k], 2, order=1) for k in range(3)], -1)        # grid at ~1 vx
    return np.mean([ndi.map_coordinates(v.astype(np.float32), (G2 + d * N2).reshape(-1, 3).T, order=1).reshape(G2.shape[:2]) for d in (-1, 0, 1)], 0)
R = []
for d in sorted(glob.glob("cubes_seg/*")):
    F = sorted(glob.glob(d + "/*.npy")); step_no = np.linalg.norm(np.diff(np.load(F[0][:-4] + ".npz")["pts"].reshape(68, 68, 3), axis=0), axis=2).mean()
    if step_no < 1.5: continue                                                      # 0343: grid at 1 vx (page of only 68 vx) -> not comparable
    for f in rng.choice(F, 2, replace=False): z = np.load(f[:-4] + ".npz"); im = page_reel(np.load(f), z["pts"], z["normales"]); R.append((im[20:116, 20:116], "real, " + d.split("\\")[-1].split("/")[-1][:7]))
S = []; G = {k: v for k, v in json.load(open(os.environ.get("SS3D_KIND", "data/genre.json"))).items()}
cand = [k for k, v in G.items() if k.startswith("tidy") and not any(q in v for q in ("fault", "fold", "tear"))]; rng.shuffle(cand)
for k in cand:
    p, i = k.split("#"); z = np.load("pod_2605333/jeu_v6/" + p.split("/")[1]); im = page_ss3d(z["gen"][int(i)], z["frac"][int(i)], z["ref"][int(i)])
    if im is not None: S.append((im, "SS3D, " + p.split("_")[-1][:-4] + "#" + i))
    if len(S) == len(R): break
T = R + S; o = rng.permutation(len(T)); T = [T[j] for j in o]; nc = 5; nl = -(-len(T) // nc)
fig, ax = plt.subplots(nl, nc, figsize=(4.2 * nc, 4.5 * nl + 1.2)); fig.patch.set_facecolor("#0f0f11")
for a in ax.ravel(): a.axis("off")
for j, (im, t) in enumerate(T):
    a = ax.ravel()[j]; lo, hi = np.nanpercentile(im, [2, 98]); a.imshow(np.nan_to_num(im, nan=lo), cmap="gray", vmin=lo, vmax=hi, interpolation="bicubic"); a.set_title("Sheet %d" % (j + 1), color="#e8e8e8", fontsize=16)
fig.suptitle("Flattened sheet surfaces seen face-on (96 x 96 vx, ~0.9 mm): %d real (hand-traced segments), %d SS3D" % (len(R), len(S)), color="#e8e8e8", fontsize=19, y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.975)); plt.savefig(OUT, dpi=75, facecolor="#0f0f11"); json.dump({str(j + 1): t for j, (im, t) in enumerate(T)}, open(OUT[:-4] + "_REPONSES.json", "w"), indent=0); print("ok", len(R), len(S))
