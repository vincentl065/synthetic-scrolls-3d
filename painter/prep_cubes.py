"""Real 128^3 cubes (whole chunks of the public scans) to train the painter, JURY ZONE EXCLUDED: top of the chunk < limit - 256 for scrolls that have a limit.
The "judge" scroll keeps its 4 highest allowed rows of chunks apart (cubes/<name>_juge), never used for training.
Set PYTHONHASHSEED for a repeatable chunk choice.
    python prep_cubes.py   (reads painter_scrolls.json) -> cubes/<name>/<z>_<y>_<x>.npy + cube_index.tsv"""
import json, os, time, urllib.request, numpy as np, numcodecs
from concurrent.futures import ThreadPoolExecutor
C = json.load(open("painter_scrolls.json")); TAB = "\t"
def fetch(u):
    for e in range(5):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except urllib.error.HTTPError as ex:
            if ex.code in (403, 404): return None
            time.sleep(1 + e)
        except Exception: time.sleep(1 + e)
    return None
for R in C["scrolls"]:
    name, B = R["name"], R["url"]; za = json.loads(fetch(B + ".zarray")); sep = za.get("dimension_separator", "."); codec = numcodecs.get_codec(za["compressor"]) if za["compressor"] else None; sh, ch = za["shape"], za["chunks"]
    assert ch == [128, 128, 128] and za["dtype"] in ("|u1", "uint8"), (name, ch, za["dtype"])
    zmax = (R["lim"] - 256) // 128 - 1 if R["lim"] else int(sh[0] * 0.85) // 128; zmin = max(8, int(sh[0] * 0.15) // 128); rng = np.random.default_rng(abs(hash(name)) % 2 ** 31)
    batches = [(name, list(range(zmin, zmax + 1)), R["n"])]
    if name == C["judge"]: batches = [(name, list(range(zmin, zmax - 3)), R["n"]), (name + "_judge", list(range(zmax - 3, zmax + 1)), 280)]
    for back, ZS, N in batches:
        os.makedirs("cubes/" + back, exist_ok=True); ok = len(os.listdir("cubes/" + back)); seen = set(); t = time.time(); tries = 0
        def one(c):
            b = fetch(B + sep.join(map(str, c)))
            if b is None: return 0
            a = np.frombuffer(codec.decode(b) if codec else b, np.uint8).reshape(128, 128, 128)
            if (a == 0).mean() > 0.01 or (a < 70).mean() > 0.45: return 0
            np.save(f"cubes/{back}/{c[0]}_{c[1]}_{c[2]}.npy", a); open("cube_index.tsv", "a").write(TAB.join(map(str, [back, c[0], c[1], c[2], (c[0] + 1) * 128, R["lim"]])) + "\n"); return 1
        while ok < N and tries < 40 * N:
            batch = []
            while len(batch) < 32:
                c = (int(rng.choice(ZS)), int(rng.integers(6, sh[1] // 128 - 6)), int(rng.integers(6, sh[2] // 128 - 6)))
                if c not in seen: seen.add(c); batch.append(c)
            tries += 32
            with ThreadPoolExecutor(32) as ex: ok += sum(ex.map(one, batch))
        print(back, ok, "cubes; z chunks", ZS[0], "-", ZS[-1], "; limit", R["lim"], ";", round(time.time() - t), "s", flush=True)
print("CUBES_DONE", flush=True)
