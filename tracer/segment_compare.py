"""GROW A SEGMENT with two tracers from the same seed and the same algorithm, then flatten the pages (fibre view) and compare.
1. block of a public scan (z, y, x), 2. sheet probability from both models (overlapping 128^3 tiles, bell blending), 3. dominant sheet direction (mean normal),
4. in each column along that direction: probability peaks (> 0.5, sub-voxel); growth from the seed, taking the peak nearest to the height predicted
by already accepted neighbours (< 2.5 vx) (CROISS=prio: best-first growth, experimental), 5. flattened page = mean of the scan over -1..+1 vx around the surface.
    python segment_compare.py <scroll> <z0> <y0> <x0> <dz> <dy> <dx> <out.npz> <model1> <model2> [seeds a,b,h ...]"""
import sys, json, time, collections, urllib.request, numpy as np, torch, numcodecs
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
from dino_model import load_tracer
SCROLL = sys.argv[1]; z0, y0, x0, DZ, DY, DX = map(int, sys.argv[2:8]); OUT = sys.argv[8]; MOD = sys.argv[9:11]; t0 = time.time()
R = [r for r in json.load(open("scrolls.json"))["scrolls"] if r["name"] == SCROLL][0]; B = R["url"]
assert R["lim"] is None or z0 + DZ < R["lim"] - 256, "zone du jury"
def fetch(u):
    for e in range(5):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except Exception: time.sleep(1 + e)
za = json.loads(fetch(B + ".zarray")); sep = za.get("dimension_separator", "."); codec = numcodecs.get_codec(za["compressor"]) if za["compressor"] else None
V = np.zeros((DZ, DY, DX), np.uint8)
def one(c):
    b = fetch(B + sep.join(map(str, c)))
    if b is None: return
    v = np.frombuffer(codec.decode(b) if codec else b, np.uint8).reshape(128, 128, 128); V[c[0] * 128 - z0:c[0] * 128 - z0 + 128, c[1] * 128 - y0:c[1] * 128 - y0 + 128, c[2] * 128 - x0:c[2] * 128 - x0 + 128] = v
with ThreadPoolExecutor(32) as ex: list(ex.map(one, [(a, b, c) for a in range(z0 // 128, (z0 + DZ) // 128) for b in range(y0 // 128, (y0 + DY) // 128) for c in range(x0 // 128, (x0 + DX) // 128)]))
print("block", V.shape, "downloaded in", round(time.time() - t0), "s", flush=True)
T, P = 128, 96; w1 = np.sin(np.pi * (np.arange(T) + 0.5) / T) ** 2 + 1e-3; W = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).astype(np.float32)
def predict(name):
    M = load_tracer(f"models/{name}.pt"); A = np.zeros(V.shape, np.float32); N = np.zeros((3,) + V.shape, np.float32); S = np.zeros(V.shape, np.float32)
    pos = lambda n: sorted(set(list(range(0, n - T + 1, P)) + [n - T]))
    for a in pos(DZ):
        for b in pos(DY):
            for c in pos(DX):
                x = torch.from_numpy(V[a:a + T, b:b + T, c:c + T].astype(np.float32))[None, None].cuda()
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): p, n = M(x, True)
                p = torch.sigmoid(p.float())[0, 0].cpu().numpy(); n = n.float()[0].cpu().numpy(); n = n * np.sign(n[np.argmax(np.abs(n.reshape(3, -1)).mean(1))] + 1e-9)[None]
                sl = (slice(a, a + T), slice(b, b + T), slice(c, c + T)); A[sl] += p * W; N[(slice(None),) + sl] += n * W[None]; S[sl] += W
    del M; torch.cuda.empty_cache(); return A / S, N / S[None]
def peaks(A, ax):
    A = np.moveaxis(A, ax, 0); g = (A[1:-1] > 0.5) & (A[1:-1] >= A[:-2]) & (A[1:-1] > A[2:]); i, u, v = np.nonzero(g); i = i + 1
    d = A[i - 1, u, v] - 2 * A[i, u, v] + A[i + 1, u, v]; off = np.where(d < 0, 0.5 * (A[i - 1, u, v] - A[i + 1, u, v]) / np.minimum(d, -1e-6), 0); K = collections.defaultdict(list)
    for a, b, h, p in zip(u, v, i + off, A[i, u, v]): K[(a, b)].append((h, p))
    return K
def grow(K, shape, seed, h0):
    H = np.full(shape, np.nan, np.float32); Pr = np.zeros(shape, np.float32); c = K.get(seed, [])
    if not c: return H, Pr
    h, p = min(c, key=lambda q: abs(q[0] - h0)); H[seed] = h; Pr[seed] = p; Q = collections.deque([seed])
    while Q:
        a, b = Q.popleft()
        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            u, v = a + da, b + db
            if not (0 <= u < shape[0] and 0 <= v < shape[1]) or not np.isnan(H[u, v]): continue
            vo = H[max(u - 2, 0):u + 3, max(v - 2, 0):v + 3]; ref = np.nanmedian(vo) if np.isfinite(vo).any() else H[a, b]; c = K.get((u, v), [])
            if not c: continue
            h, p = min(c, key=lambda q: abs(q[0] - ref))
            if abs(h - ref) < 2.5: H[u, v] = h; Pr[u, v] = p; Q.append((u, v))
    return H, Pr
def grow_best_first(K, shape, seed, h0, tol=1.8):
    """best-first growth: always advance through the surest point (highest probability); predicted height = plane fitted on the accepted neighbours (3 x 3 to 5 x 5)"""
    import heapq
    H = np.full(shape, np.nan, np.float32); Pr = np.zeros(shape, np.float32); c = K.get(seed, [])
    if not c: return H, Pr
    h, p = min(c, key=lambda q: abs(q[0] - h0)); H[seed] = h; Pr[seed] = p; F = []
    def candidates(a, b):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                u, v = a + da, b + db
                if (da or db) and 0 <= u < shape[0] and 0 <= v < shape[1] and np.isnan(H[u, v]) and K.get((u, v)):
                    u0, u1, v0, v1 = max(u - 2, 0), min(u + 3, shape[0]), max(v - 2, 0), min(v + 3, shape[1]); yy, xx = np.mgrid[u0:u1, v0:v1]; hv = H[u0:u1, v0:v1]; ok = np.isfinite(hv)
                    if ok.sum() >= 3: A = np.c_[yy[ok] - u, xx[ok] - v, np.ones(ok.sum())]; ref = float(np.linalg.lstsq(A, hv[ok], rcond=None)[0][2])
                    else: ref = float(np.nanmean(hv))
                    h, p = min(K[(u, v)], key=lambda q: abs(q[0] - ref))
                    if abs(h - ref) < tol: heapq.heappush(F, (-p, u, v, h))
    candidates(*seed)
    while F:
        mp, u, v, h = heapq.heappop(F)
        if not np.isnan(H[u, v]): continue
        H[u, v] = h; Pr[u, v] = -mp; candidates(u, v)
    return H, Pr
def page(H, ax):
    Vm = np.moveaxis(V, ax, 0).astype(np.float32); uu, vv = np.mgrid[0:H.shape[0], 0:H.shape[1]]; m = np.isfinite(H); im = np.full(H.shape, np.nan, np.float32)
    im[m] = np.mean([ndi.map_coordinates(Vm, [H[m] + d, uu[m], vv[m]], order=1) for d in (-1, 0, 1)], 0); return im
O = {"ct_mid": V[DZ // 2]}; Pm = {}
for name in MOD:
    A, N = predict(name); Pm[name] = (A, N); O[name + "_slice"] = (A[DZ // 2] * 255).astype(np.uint8); print(name, "predicted", round(time.time() - t0), "s", flush=True)
A0, N0 = Pm[MOD[0]]; ax = int(np.argmax(np.abs(N0[:, A0 > 0.7]).mean(1))); ax = 2 - ax                               # normal in x, y, z -> array axes z, y, x
print("dominant direction of the normal: axis", "zyx"[ax], flush=True); sh = tuple(n for i, n in enumerate(V.shape) if i != ax); O["axe"] = ax
G = [tuple(map(int, g.split(","))) for g in sys.argv[11:]] or [(sh[0] // 2, sh[1] // 2, V.shape[ax] // f) for f in (4, 2)] ; R = {}
for j, (a, b, h0) in enumerate(G):
    for name in MOD:
        K = peaks(Pm[name][0], ax); H, Pr = (grow_best_first if __import__('os').environ.get('GROWTH') == 'best' else grow)(K, sh, (a, b), h0 if name == MOD[0] else float(O["H_%d_%s" % (j, MOD[0])][a, b]) if np.isfinite(O["H_%d_%s" % (j, MOD[0])][a, b]) else h0)
        O["H_%d_%s" % (j, name)] = H; O["P_%d_%s" % (j, name)] = Pr; O["page_%d_%s" % (j, name)] = page(H, ax); R[(j, name)] = float(np.isfinite(H).mean()); print("seed", j, name, "grown surface: %.1f %% of the page" % (100 * R[(j, name)]), flush=True)
    Ha, Hb = O["H_%d_%s" % (j, MOD[0])], O["H_%d_%s" % (j, MOD[1])]; m = np.isfinite(Ha) & np.isfinite(Hb)
    if m.any(): e = np.abs(Ha[m] - Hb[m]); print("seed", j, "| the two surfaces overlap on %.1f %% | median gap %.2f vx | same sheet (< 2 vx): %.1f %% | neighbour sheets (> 6 vx): %.1f %%" % (100 * m.mean(), np.median(e), 100 * (e < 2).mean(), 100 * (e > 6).mean()), flush=True)
np.savez_compressed(OUT, **O); print("SEGMENT_DONE", round(time.time() - t0), "s", flush=True)
