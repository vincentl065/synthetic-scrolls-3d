"""HAND-TRACED BENCHMARK: 48 real cubes around 6 segments traced by hand on 6 scrolls (no model saw these scrolls in training).
AUC of the response on the traced surface (+-1 vx) against 4-6 vx beside it along the normal, strict and with a 2 vx tolerance,
plus the mean response profile along the normal (-8..+8 vx) per segment.    python segment_profile.py <model1> [model2 ...]"""
import sys, os, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy import ndimage as ndi
src = open("small_unet_base.py", encoding="utf-8").read(); dev = "cuda"; exec(src[src.index("def block(a, b)"):src.index("def target(L)")]); D = np.arange(-8, 9)
@torch.no_grad()
def predicted(M, v, Cc=96, Mg=16):
    x = (v.astype(np.float32) - 105) / 40; Sx = np.zeros(v.shape, np.float32)
    for a in range(0, v.shape[0], Cc):
        for b in range(0, v.shape[1], Cc):
            for c in range(0, v.shape[2], Cc):
                sl = [slice(max(u - Mg, 0), min(u + Cc + Mg, n)) for u, n in zip((a, b, c), v.shape)]; t = torch.from_numpy(x[tuple(sl)])[None, None].to(dev); pd = [(-s) % 8 for s in t.shape[2:]]; t = Fn.pad(t, (0, pd[2], 0, pd[1], 0, pd[0]), mode="replicate")
                with torch.autocast("cuda", torch.bfloat16): y = M(t).float()[0, 0, :sl[0].stop - sl[0].start, :sl[1].stop - sl[1].start, :sl[2].stop - sl[2].start]
                i = [slice(u - s.start, u - s.start + min(Cc, n - u)) for u, s, n in zip((a, b, c), sl, v.shape)]; Sx[a:a + Cc, b:b + Cc, c:c + Cc] = torch.sigmoid(y).cpu().numpy()[tuple(i)]
    return Sx
def auc(p, n): r = np.argsort(np.argsort(np.concatenate([p, n]))); return float((r[:len(p)].mean() - (len(p) - 1) / 2) / len(n))
for name in sys.argv[1:]:
    _c = torch.load(f"models/{name}.pt", map_location="cpu"); M = __import__("dino_model").load_tracer(f"models/{name}.pt", dev) if any(k.startswith("a.decoder.") for k in _c) else Det().to(dev); M.load_state_dict(_c, strict=False); M.eval(); PR = {}; A1, A2 = [], []
    for d in sorted(glob.glob("segment_cubes/*")):
        acc = []
        for f in sorted(glob.glob(d + "/*.npy")):
            v = np.load(f); z = np.load(f[:-4] + ".npz"); P, N = z["pts"], z["normales"]; lo = np.zeros(3, int); a = predicted(M, v)
            L = np.stack([ndi.map_coordinates(a, (P - lo + dd * N).T, order=1, mode="nearest") for dd in D]); acc.append(L.mean(1))
            m = L[np.abs(D) <= 2].max(0)                                                    # tolerance: best of the 5 points around the surface
            A1.append(auc(np.concatenate([L[D == k][0] for k in (-1, 0, 1)]), np.concatenate([L[D == k][0] for k in (-6, -5, -4, 4, 5, 6)]))); A2.append(auc(m, np.concatenate([L[D == k][0] for k in (-6, -5, -4, 4, 5, 6)])))
        if acc: PR[os.path.basename(d)] = np.mean(acc, 0)
    print(f"== {name} | benchmark AUC (recomputed here) {np.mean(A1):.3f} | AUC with 2 vx tolerance {np.mean(A2):.3f}")
    for k, p in PR.items(): print(f"  {k:8s} peak at {D[int(np.argmax(p))]:+d} | " + " ".join(f"{x:.2f}" for x in p))
