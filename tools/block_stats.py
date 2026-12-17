import numpy as np, json, collections, sys
out = {}
for name, maps, packs in [("tidy", ["cv7_%d.npz" % k for k in range(14)], ["pod_2605333/jeu_v6/paquet_v6_%d.npz" % k for k in range(14)]), ("hard", ["cv4_%d.npz" % k for k in range(6)], ["jeu_v4/paquet_v4_%d.npz" % k for k in range(6)])]:
    G = collections.Counter(); void = []; spacing = []; avg = []; n = 0; feat = collections.Counter()
    for c, p in zip(maps, packs):
        zc = np.load(c); zp = np.load(p); ge = [str(g) for g in zc["genre"]]; gen, fr, ref = zp["gen"], zp["frac"], zp["ref"]; assert len(ge) == len(gen), (c, len(ge), len(gen))
        for i in range(len(gen)):
            n += 1; parts = ge[i].split("+"); G[parts[0]] += 1
            for q in parts[1:]: feat[q] += 1
            void.append(float((ref[i] < 70).mean())); avg.append(float(gen[i].mean()))
            f = fr[i].astype(np.float32) / 254; S, C = np.sin(2 * np.pi * f), np.cos(2 * np.pi * f); g = np.stack([(C * a - S * b) / (2 * np.pi) for a, b in zip(np.gradient(S), np.gradient(C))]); ng = np.sqrt((g ** 2).sum(0)); ok = (ng > 0.02) & (ng < 0.6) & (ref[i] > 70); spacing.append(float(np.median(1 / ng[ok])) if ok.any() else np.nan)
    out[name] = dict(blocks=n, classes=dict(G), features=dict(feat), void_fraction=dict(median=float(np.median(void)), p10=float(np.percentile(void, 10)), p90=float(np.percentile(void, 90))), sheet_spacing_vx=dict(median=float(np.nanmedian(spacing)), p10=float(np.nanpercentile(spacing, 10)), p90=float(np.nanpercentile(spacing, 90))), mean_intensity=float(np.mean(avg)))
json.dump(out, open(sys.argv[1], "w"), indent=1); print(json.dumps(out, indent=1))
