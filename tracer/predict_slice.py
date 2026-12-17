"""Run a tracer on ONE WHOLE SLICE of a public scroll: downloads a layer of chunks (64 slices), predicts by overlapping tiles, keeps the
middle slice. Env FEN=z0,z1,y0,y1 to restrict to a window of chunks; HFILTER=0 skips the height-continuity filter (saves memory).
    python predict_slice.py <scroll> <z chunk> <out.npz> <model1> [model2 ...]"""
import sys, json, time, urllib.request, numpy as np, numcodecs, torch, torch.nn as nn, torch.nn.functional as Fn
from concurrent.futures import ThreadPoolExecutor
def block(a, b): return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())
class Det(nn.Module):
    def __init__(s, w=int(__import__('os').environ.get('WIDTH', 32))):
        super().__init__(); s.e1, s.e2, s.e3, s.e4 = block(1, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w); s.d3, s.d2, s.d1 = block(12 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w); s.o = nn.Conv3d(w, 1, 1)
    def forward(s, x):
        a = s.e1(x); b = s.e2(Fn.avg_pool3d(a, 2)); c = s.e3(Fn.avg_pool3d(b, 2)); d = s.e4(Fn.avg_pool3d(c, 2))
        u = s.d3(torch.cat([Fn.interpolate(d, size=c.shape[2:], mode="trilinear"), c], 1)); u = s.d2(torch.cat([Fn.interpolate(u, size=b.shape[2:], mode="trilinear"), b], 1))
        return s.o(s.d1(torch.cat([Fn.interpolate(u, size=a.shape[2:], mode="trilinear"), a], 1)))
SCROLL, ZB, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]; dev = "cuda"; t0 = time.time()
R = [r for r in json.load(open("scrolls.json"))["scrolls"] if r["name"] == SCROLL][0]; B = R["url"]
def fetch(u):
    for e in range(5):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except urllib.error.HTTPError as ex:
            if ex.code in (403, 404): return None
            time.sleep(1 + e)
        except Exception: time.sleep(1 + e)
    return None
za = json.loads(fetch(B + ".zarray")); sep = za.get("dimension_separator", "."); codec = numcodecs.get_codec(za["compressor"]) if za["compressor"] else None; sh = za["shape"]; ny, nx = -(-sh[1] // 128), -(-sh[2] // 128)
assert R["lim"] is None or (ZB + 1) * 128 < R["lim"] - 256, "zone du jury"
import os; CACHE = f"coupe_{SCROLL}_{ZB}.npz"
if os.path.exists(CACHE): c = np.load(CACHE); V, y0, x0 = c["V"], int(c["y0"]), int(c["x0"])
else:
    V = np.zeros((64, ny * 128, nx * 128), np.uint8)
    def one(c):
        b = fetch(B + sep.join(map(str, (ZB,) + c)))
        if b is not None: V[:, c[0] * 128:c[0] * 128 + 128, c[1] * 128:c[1] * 128 + 128] = np.frombuffer(codec.decode(b) if codec else b, np.uint8).reshape(128, 128, 128)[32:96]
    with ThreadPoolExecutor(48) as ex: WINDOW = [int(v) for v in os.environ.get('WINDOW', '0,%d,0,%d' % (ny, nx)).split(',')]; list(ex.map(one, [(a, b) for a in range(WINDOW[0], WINDOW[1]) for b in range(WINDOW[2], WINDOW[3])]))
    ys, xs = np.nonzero(V[32] > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; V = V[:, y0:y1, x0:x1]; print("slice", V.shape, "z", ZB * 128 + 64, round(time.time() - t0), "s of download", flush=True)
    np.savez(CACHE, V=V, y0=y0, x0=x0)
print("layer ready", V.shape, flush=True)
if len(sys.argv) < 5: sys.exit()
import os; HFILTER = os.environ.get("HFILTER", "1") == "1"; FTHRESH, HMIN, VMIN = float(os.environ.get("FTHRESH", 0.3)), int(os.environ.get("HMIN", 40)), int(os.environ.get("VMIN", 3000))
S = dict(ct=V[32], z=ZB * 128 + 64, y0=y0, x0=x0); T, STEPS = 192, 128                                      # 192 px tiles every 128 px, bell blending: no more square seams
from scipy import ndimage as ndi
w1 = np.sin(np.pi * (np.arange(T) + 0.5) / T) ** 2 + 1e-3; WT = np.outer(w1, w1).astype(np.float32); INSIDE = ndi.binary_erosion(V[32] > 0, iterations=2)
for n in sys.argv[4:]:
    _c = torch.load(f"models/{n}.pt", map_location="cpu"); M = __import__("dino_model").load_tracer(f"models/{n}.pt", dev) if any(k.startswith("a.decoder.") for k in _c) else Det().to(dev); M.load_state_dict(_c, strict=False); M.eval(); H, W = V.shape[1:]; A = np.zeros((H, W), np.float32); Wt = np.zeros((H, W), np.float32); A3 = np.zeros((64, H, W), np.float16) if HFILTER else None; t1 = time.time()
    L = [(a, b) for a in range(-STEPS // 2, H, STEPS) for b in range(-STEPS // 2, W, STEPS) if (V[32, max(a, 0):a + T, max(b, 0):b + T] > 0).mean() > 0.01]
    with torch.no_grad():
        for i in range(0, len(L), 4):
            X = []
            for a, b in L[i:i + 4]:
                c = np.zeros((64, T, T), np.float32); ya, xa = max(a, 0), max(b, 0); s = V[:, ya:a + T, xa:b + T]; c[:, ya - a:ya - a + s.shape[1], xa - b:xa - b + s.shape[2]] = s; X.append((c - 105) / 40)
            with torch.autocast("cuda", torch.bfloat16): y3 = torch.sigmoid(M(torch.from_numpy(np.stack(X))[:, None].to(dev)).float())[:, 0]; y = y3[:, 32].cpu().numpy(); y3 = y3.cpu().numpy() if HFILTER else [None] * len(y)
            for (a, b), p, p3 in zip(L[i:i + 4], y, y3):
                ya, xa = max(a, 0), max(b, 0); yb, xb = min(a + T, H), min(b + T, W); A[ya:yb, xa:xb] += (p * WT)[ya - a:yb - a, xa - b:xb - b]; Wt[ya:yb, xa:xb] += WT[ya - a:yb - a, xa - b:xb - b]
                if HFILTER: A3[:, ya:yb, xa:xb] += (p3 * WT[None])[:, ya - a:yb - a, xa - b:xb - b].astype(np.float16)
    S[n] = (np.clip(A / np.maximum(Wt, 1e-6), 0, 1) * 255 * INSIDE).astype(np.uint8); print(n, len(L), "tiles", round(time.time() - t1), "s of compute", flush=True)
    if HFILTER:                                                                 # HEIGHT-CONTINUITY FILTER: a real sheet is a surface that holds over many slices;
        t2 = time.time(); Bv = np.zeros((64, H, W), bool)                      # a piece of response that spans only a few slices, or is tiny, is noise -> removed
        for zz in range(64): Bv[zz] = (A3[zz].astype(np.float32) / np.maximum(Wt, 1e-6)) > FTHRESH
        lab, nb = ndi.label(Bv, np.ones((3, 3, 3))); obj = ndi.find_objects(lab); sizes = np.bincount(lab.ravel()); kept = np.zeros(nb + 1, bool)
        for k, o in enumerate(obj, 1): kept[k] = o is not None and (o[0].stop - o[0].start) >= HMIN and sizes[k] >= VMIN
        m = ndi.binary_dilation(kept[lab[32]], iterations=2); S[n + "_filter"] = (S[n] * m).astype(np.uint8); taken = Bv[32].sum()
        print(n, "height filter:", nb, "pieces,", int(kept.sum()), "kept | share of the trace removed in the middle slice: %.3f" % (1 - (Bv[32] & m).sum() / max(taken, 1)), "|", round(time.time() - t2), "s", flush=True); del A3, Bv, lab   # outside the scroll: nothing
np.savez_compressed(OUT, **S); print("SLICE_DONE", round(time.time() - t0), "s", flush=True)
