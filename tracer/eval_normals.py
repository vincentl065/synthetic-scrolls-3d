"""Is the predicted ORIENTATION right? On the 48 benchmark cubes, compares the predicted sheet normal with the normal of the hand-traced
segments, at the traced points: mean |cos| (1 = perfect, 0.5 = random in 3D), share of points within 15 and 30 degrees, median angle.
    python eval_normals.py <model1> [model2 ...]"""
import sys, glob, os, numpy as np, torch
from scipy import ndimage as ndi
from dino_model import load_tracer
for name in sys.argv[1:]:
    M = load_tracer(f"models/{name}.pt"); R = {}; T = []
    for d in sorted(glob.glob("segment_cubes/*")):
        C = []
        for f in sorted(glob.glob(d + "/*.npy")):
            v = np.load(f); z = np.load(f[:-4] + ".npz"); P, Nn = z["pts"], z["normales"]; Nr = np.zeros((3,) + v.shape, np.float32); W = np.zeros(v.shape, np.float32); Cc, Mg = 96, 16
            x = torch.from_numpy(v.astype(np.float32))
            for a in range(0, v.shape[0], Cc):
                for b in range(0, v.shape[1], Cc):
                    for c in range(0, v.shape[2], Cc):
                        sl = tuple(slice(max(u - Mg, 0), min(u + Cc + Mg, n)) for u, n in zip((a, b, c), v.shape))
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): _, n = M(x[sl][None, None].cuda(), True)
                        i = tuple(slice(u - s.start, u - s.start + min(Cc, nn - u)) for u, s, nn in zip((a, b, c), sl, v.shape)); o = tuple(slice(u, u + Cc) for u in (a, b, c))
                        Nr[(slice(None),) + o] = n[0].float().cpu().numpy()[(slice(None),) + i]
            pr = np.stack([ndi.map_coordinates(Nr[k], P.T, order=1, mode="nearest") for k in (2, 1, 0)], 1); pr /= np.linalg.norm(pr, axis=1, keepdims=True) + 1e-6      # head in x, y, z -> z, y, x like the traces
            C.append(np.abs((pr * Nn).sum(1)))
        c = np.concatenate(C); R[os.path.basename(d)] = c; T.append(c)
    t = np.concatenate(T); ang = np.degrees(np.arccos(np.clip(t, 0, 1)))
    print(f"ORIENTATION {name} | mean |cos| {t.mean():.3f} | < 15 deg : {100 * (ang < 15).mean():.1f} % | < 30 deg : {100 * (ang < 30).mean():.1f} % | median angle {np.median(ang):.1f} deg | " + " ".join(f"{k} {np.median(np.degrees(np.arccos(np.clip(v, 0, 1)))):.0f}deg" for k, v in R.items()), flush=True)
