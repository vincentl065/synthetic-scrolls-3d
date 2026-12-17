"""REAL TRAINING CUBES from the public ATLAS-15k surface labels (MIT). For each scroll (benchmark scrolls excluded), only surfaces marked
3DINK_PRIZE_ALLOWED: 128^3 chunks well crossed by labelled surfaces are picked (up to NPAR per scroll), the scan chunk is downloaded, every labelled
surface crossing it is drawn (grids at 2 vx refined x4), and the 3D distance to the nearest labelled surface is stored (x 4, 255 = far).
    python prep_a15k.py [NPAR=160]   -> data/a15k/<scroll>.npz : ct (n,128,128,128) uint8, dist (n,128,128,128) uint8, pos (n,3)"""
import sys, os, glob, json, time, urllib.request, collections, numpy as np, numcodecs, pyarrow.parquet as pq, pyarrow.compute as pc
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
NPAR = int(sys.argv[1]) if len(sys.argv) > 1 else 160; BENCH = "PHerc0125 PHerc0191 PHerc0257 PHerc0343 PHerc0358 PHerc1203".split(); OUT = os.environ.get("A15K", "data/a15k"); os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(16)
FS = sorted(glob.glob(os.environ.get("A15K_SET", "data/atlas15k") + "/data/*.parquet"))
def fetch(u):
    for e in range(5):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except urllib.error.HTTPError as ex:
            if ex.code in (403, 404): return None
            time.sleep(1 + e)
        except Exception: time.sleep(1 + e)
    return None
def refine(g):
    """grid (h, w) with -1 = absent -> points x4 by bilinear interpolation, only in cells whose 4 corners exist"""
    return g
def points(r, k=4):
    X, Y, Z = (np.asarray(r[c], np.float32) for c in "xyz"); ok = (X >= 0) & (Y >= 0) & (Z >= 0); m = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:] & ok[1:, 1:]; ii, jj = np.nonzero(m)
    if len(ii) == 0: return np.zeros((0, 3), np.float32)
    t = (np.arange(k, dtype=np.float32) + 0.5) / k; a, b = np.meshgrid(t, t, indexing="ij"); a, b = a.ravel()[None], b.ravel()[None]; P = []
    for G in (Z, Y, X): P.append(((1 - a) * (1 - b) * G[ii, jj][:, None] + a * (1 - b) * G[ii + 1, jj][:, None] + (1 - a) * b * G[ii, jj + 1][:, None] + a * b * G[ii + 1, jj + 1][:, None]).ravel())
    return np.stack(P, 1)
NB = collections.Counter()
for f in FS:
    t = pq.read_table(f, columns=["scroll", "3DINK_PRIZE_ALLOWED"])
    for sc, ok in zip(t.column(0).to_pylist(), t.column(1).to_pylist()):
        if ok and sc not in BENCH: NB[sc] += 1
print(dict(NB), flush=True)
def load_tracer(name):
    """the allowed pieces of ONE scroll, grids kept as numpy float32 (never as Python lists: 14,678 pieces as lists = tens of GB of memory)"""
    R = []
    for f in FS:
        t = pq.read_table(f, columns=["scan", "x", "y", "z"], filters=[("scroll", "=", name), ("3DINK_PRIZE_ALLOWED", "=", True)])
        for i in range(t.num_rows): R.append({"scan": t.column("scan")[i].as_py(), **{c: np.array(t.column(c)[i].as_py(), np.float32) for c in "xyz"}})
        del t
    return R
for name in sorted(NB):
    if NB[name] < 20: continue
    if os.path.exists(f"{OUT}/{name}.npz"): continue
    rows = load_tracer(name)

    s = f"{OUT}/{name}.npz"
    B = rows[0]["scan"].rstrip("/") + "/"; za = fetch(B + ".zarray")
    if za is None: print(name, "scan not found", flush=True); continue
    za = json.loads(za); sep = za.get("dimension_separator", "."); codec = numcodecs.get_codec(za["compressor"]) if za["compressor"] else None
    if list(za["chunks"]) != [128, 128, 128] or za["dtype"] not in ("|u1", "<u1"): print(name, "unexpected format", za["chunks"], za["dtype"], flush=True); continue
    counter = collections.Counter(); par = collections.defaultdict(list)
    for i, r in enumerate(rows):
        X, Y, Z = (np.asarray(r[c], np.float32) for c in "xyz"); ok = (X >= 0) & (Y >= 0) & (Z >= 0); cl = np.stack([Z[ok] // 128, Y[ok] // 128, X[ok] // 128], 1).astype(np.int32); u, n = np.unique(cl, axis=0, return_counts=True)
        for q, m in zip(map(tuple, u), n): counter[q] += int(m); par[q].append(i)
    good = [q for q, n in counter.items() if n >= 2500]; rng.shuffle(good); good = good[:NPAR]; CT, DS, PO = [], [], []
    def one(q):
        b = fetch(B + sep.join(map(str, q)))
        if b is None: return None
        v = np.frombuffer(codec.decode(b) if codec else b, np.uint8).reshape(128, 128, 128)
        if (v == 0).mean() > 0.02: return None
        L = np.zeros((128, 128, 128), bool); o = np.array(q, np.float32) * 128
        for i in par[q]:
            p = np.rint(points(rows[i]) - o).astype(np.int32); p = p[((p >= 0) & (p < 128)).all(1)]; L[p[:, 0], p[:, 1], p[:, 2]] = True
        if L.sum() < 6000: return None
        return v, np.minimum(ndi.distance_transform_edt(~L) * 4, 255).astype(np.uint8), q
    with ThreadPoolExecutor(10) as ex:
        for res in ex.map(one, good):
            if res is not None: CT.append(res[0]); DS.append(res[1]); PO.append(res[2])
    if CT: np.savez(s, ct=np.stack(CT), dist=np.stack(DS), pos=np.array(PO, np.int32))
    print(name, "| allowed pieces", len(rows), "| well-crossed chunks", sum(n >= 2500 for n in counter.values()), "| kept", len(CT), flush=True)
print("A15K_DONE", flush=True)
