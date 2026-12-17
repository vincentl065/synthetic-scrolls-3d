"""3D SHEET GEOMETRY with difficult zones. A smooth field Phi(z, y, x) whose integer level sets are the sheets: the labels stay exact by
construction, and every difficulty is a deformation of the field (or a hole in the material):
  dense   : local spacing down to 9-11 voxels                   fold    : hairpin, the same sheet turns back around an axis
  fault   : fault crossing the sheets, both sides shifted + a thin void slit     pocket: delamination, a pocket opens between two sheets
  tear    : a piece of sheet is missing                  crushed: sheets broken into small shifted pieces, dry folds, chevrons
Classes: fused (compact: most gaps between sheets stay closed), medium, loose (packets of sheets separated by large voids),
tidy (continuous sheets with thin slits; difficulties rare). Spacings and openings calibrated on PHerc1545 (ATLAS-15k lines).
Env VARIED=1: mixed classes, wider spread of spacing, curvature and undulation.
Output in the block format: ct (material 150 / air 30), frac = (Phi - rint(Phi)) x 254, winding = rint(Phi) (the sheet number, so the full winding phase is winding + frac / 254), genre (class + difficulties of each block).
    python make_geometry.py <out.npz> [n=8] [side=96] [seed=0] [force=list of difficulties, e.g. fold,fault | -] [class]"""
import sys, numpy as np
from scipy import ndimage as ndi
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 8; C = int(sys.argv[3]) if len(sys.argv) > 3 else 96; G = int(sys.argv[4]) if len(sys.argv) > 4 else 0; FORCE = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "-" else None; BLOCK_CLASS = sys.argv[6] if len(sys.argv) > 6 else None; BLOCK_CLASS = {"tidy": "tidy", "medium": "medium", "loose": "loose", "fused": "fused"}.get(BLOCK_CLASS, BLOCK_CLASS); rng = np.random.default_rng(G); F3 = (C, C, C)
def smooth(sig, amp):
    b = ndi.gaussian_filter(rng.normal(size=F3).astype(np.float32), sig, mode="reflect"); return b / (b.std() + 1e-9) * amp
def blob(sig, part):                                                             # smooth region covering about `part` of the block, soft edges (0..1)
    b = smooth(sig, 1); s = np.quantile(b, 1 - part); return np.clip((b - s) / 0.35 + 0.5, 0, 1)
def block_map():
    z, y, x = np.meshgrid(*[np.arange(C, dtype=np.float32)] * 3, indexing="ij"); P = np.stack([z, y, x]); ctr = np.array([C / 2] * 3, np.float32)[:, None, None, None]
    draw = lambda p: rng.random() < p; genre = []
    picks = dict(fold=draw(0.25), dense=draw(0.08), fault=draw(0.4), pocket=draw(0.5), tear=draw(0.4), crushed=draw(0.3))
    if FORCE: picks = {k: (k in FORCE) for k in picks}
    # OBSERVED on the real PHerc1545 (896 windows, ATLAS lines): the compact zones are NOT tighter (spacing 12.7 px [11.1-15.5], as elsewhere), they are FUSED: material everywhere (4-8 % void),
    # almost straight sheets (sinuosity 7 deg against 12 in loose zones), only short thin slits between some sheets. Medium: long slits, sheets stuck in pairs. Loose: PACKETS of 2-5
    # stuck sheets, separated by large voids. -> the opening of each INTERFACE between two sheets = block base + a draw per interface + a smooth field. Target shares (real: 0.24 / 0.44 / 0.33; compact is over-sampled).
    VARIED = __import__("os").environ.get("VARIED") == "1"          # VARIED: mixed classes, wider spread of spacing, curvature and undulation
    cl = BLOCK_CLASS or (str(rng.choice(["tidy", "medium", "loose", "fused"], p=[0.5, 0.2, 0.15, 0.15])) if VARIED else str(rng.choice(["fused", "medium", "loose"], p=[0.38, 0.37, 0.25]))); genre.append(cl)
    # class `range` (tidy): real cubes are tidy, so almost every interface is opened by a long thin slit, sheets are continuous, difficulties are rare.
    if cl == "tidy" and not FORCE: picks = dict(fold=draw(0.2 if VARIED else 0.08), dense=False, fault=draw(0.1 if VARIED else 0.06), pocket=draw(0.35 if VARIED else 0.25), tear=draw(0.06 if VARIED else 0.04), crushed=draw(0.12) if VARIED else False)
    if cl == "loose" and not FORCE: picks["pocket"] = draw(0.85)
    if cl == "fused" and not FORCE: picks = dict(fold=draw(0.1), dense=draw(0.05), fault=draw(0.25), pocket=draw(0.2), tear=draw(0.12), crushed=draw(0.25))      # real compact zones: few large holes
    # p_open: share of OPEN interfaces (the others are stuck: packets of sheets); opening of an open interface (half-width, px); smooth field along the sheets (LONG slits); wide undulation; micro-undulation
    p_open, opening_lo, opening_hi, ampB, amp_wave, amp_mic = dict(fused=(rng.uniform(0.08, 0.32), 0.4, 1.6, rng.uniform(0.5, 0.9), rng.uniform(0.5, 1.6), rng.uniform(0.4, 0.9)), medium=(rng.uniform(0.25, 0.55), 0.6, 2.2, rng.uniform(0.6, 1.2), rng.uniform(0.8, 2.0), rng.uniform(0.5, 1.1)), loose=(rng.uniform(0.25, 0.5), 1.2, 4.5, rng.uniform(0.8, 1.8), rng.uniform(1.2, 2.8), rng.uniform(0.6, 1.4)), tidy=(rng.uniform(0.7, 1.0), 1.1, 3.4, rng.uniform(0.3, 0.7), rng.uniform(0.6, 2.0), rng.uniform(0.3, 0.8)))[cl]
    a = rng.uniform(0, 2 * np.pi); e1 = np.array([rng.normal(0, 0.55 if picks["crushed"] else 0.2) if rng.random() > 0.06 else rng.normal(0, 3.0), np.sin(a), np.cos(a)], np.float32); e1 /= np.linalg.norm(e1)          # direction across the sheets      # OBSERVED on PHerc0814 (very crushed scroll): in crushed zones the sheets are often TILTED, sometimes seen flat in the slice
    t = np.cross(e1, np.array([1, 0, 0], np.float32) + rng.normal(0, 0.3, 3).astype(np.float32)); t /= np.linalg.norm(t); e2 = np.cross(t, e1)        # e2: along the sheets (flat), t: height
    if VARIED: amp_wave, amp_mic = amp_wave * rng.uniform(1.0, 2.2), amp_mic * rng.uniform(0.8, 1.6)
    wave = smooth(rng.uniform(18, 30), amp_wave) + smooth(rng.uniform(5, 8), amp_mic)
    if picks["fold"]:                                                              # hairpin: distance to a half-plane whose edge is roughly vertical
        genre.append("fold"); p0 = ctr + (rng.uniform(-0.25, 0.25, 3) * C).astype(np.float32)[:, None, None, None]; d = P - p0
        ac = np.tensordot(e1, d, 1) + wave; al = np.tensordot(e2, d, 1) + smooth(20, 3.0); u = np.sqrt(ac ** 2 + np.maximum(al, 0) ** 2 + 1.0)
    else:
        R = float(np.exp(rng.uniform(np.log(110), np.log(2500)))) if VARIED else rng.uniform(250, 2500); c0 = ctr - R * e1[:, None, None, None]; d = P - c0; u = np.sqrt(np.tensordot(e1, d, 1) ** 2 + np.tensordot(e2, d, 1) ** 2) - R + wave
    void = np.zeros(F3, bool)
    if picks["fault"]:                                                           # plane roughly perpendicular to the sheets
        genre.append("fault")
        for _ in range(int(rng.integers(1, 3))):
            nf = e2 * rng.uniform(0.7, 1) + t * rng.normal(0, 0.5) + e1 * rng.normal(0, 0.25); nf /= np.linalg.norm(nf); pf = ctr + (rng.uniform(-0.3, 0.3, 3) * C).astype(np.float32)[:, None, None, None]
            s = np.tensordot(nf.astype(np.float32), P - pf, 1) + smooth(9, 3.5); u = u + rng.choice([-1, 1]) * rng.uniform(4, 12) * (s > 0); void |= np.abs(s) < np.clip(rng.uniform(0.5, 1.3) + smooth(8, 0.5), 0.45, 2.5)
    s0 = rng.uniform(9.5, 11.0) if picks["dense"] else float(np.clip(np.exp(rng.normal(np.log(12.6 if cl == "loose" else 11.0), 0.22 if VARIED else (0.2 if cl == "loose" else 0.12))), 8.5 if VARIED else 9.0, 20.0))      # calibrated with the SAME measure as the real scan (12.7 px in compact and medium, 14.9 in loose)      # ATLAS lines on a slice of PHerc1545 = 12.2 / 14.1 / 17.0 px (5 / 50 / 95 %); Synthetic-Slices: 9.5 / 15.5 / 32 px at 9.36 um
    if picks["crushed"]:                                                         # crushed papyrus: sheets BROKEN into small shifted pieces (micro-faults in every direction), slightly crumpled, crumbs of void
        genre.append("crushed"); m = blob(rng.uniform(10, 16), rng.uniform(0.3, 0.6)); mb = m > 0.5
        # OBSERVED on PHerc0814: real crushed zones = DOMAINS of still parallel sheets that change direction abruptly (dry folds, chevrons), tight undulations, holes at the junctions; the sheets stay continuous.
        dk = np.zeros(F3, np.float32)
        for _ in range(int(rng.integers(2, 6))):                                  # dry fold: the depth takes a slope on each side of a line (radius of curvature 2-5 px), with no shift
            nf = e2 * rng.normal(0, 1) + t * rng.normal(0, 0.7) + e1 * rng.normal(0, 0.15); nf /= np.linalg.norm(nf); pf = ctr + (rng.uniform(-0.4, 0.4, 3) * C).astype(np.float32)[:, None, None, None]
            sf = np.tensordot(nf.astype(np.float32), P - pf, 1) + smooth(12, 3.0); dk += rng.choice([-1, 1]) * rng.uniform(0.2, 0.7) * np.sqrt(sf ** 2 + rng.uniform(2, 5) ** 2)
            if rng.random() < 0.5: void |= (np.abs(sf) < rng.uniform(1.0, 3.0)) & mb & (smooth(7, 1) > 0.9)                # irregular hole at the junction
        dk = dk + smooth(rng.uniform(8, 12), rng.uniform(1.5, 4.0)); pk = float(np.percentile(np.sqrt(sum(q * q for q in np.gradient(dk))), 99)); ms = ndi.gaussian_filter(m, 5.0)      # + tight undulations; soft edge of the zone (otherwise a step)
        u = u + (dk - float(np.median(dk))) * ms * min(1.0, rng.uniform(0.6, 0.95) / (pk + 1e-6))                                                 # bounded slope: the gap between sheets never falls below ~0.7 times that of the scroll (otherwise a moire of sheets 2-3 px apart)
        for _ in range(int(rng.integers(3, 8))):
            nf = rng.normal(size=3).astype(np.float32); nf /= np.linalg.norm(nf); pf = ctr + (rng.uniform(-0.45, 0.45, 3) * C).astype(np.float32)[:, None, None, None]
            sf = np.tensordot(nf, P - pf, 1) + smooth(6, 2.0); u = u + rng.choice([-1, 1]) * rng.uniform(0.25, 0.7) * s0 * (sf > 0) * m
            if rng.random() < 0.5: void |= (np.abs(sf) < rng.uniform(0.5, 1.1)) & mb
        u = u + m * s0 * smooth(rng.uniform(3, 4.5), rng.uniform(0.12, 0.2)); void |= mb & (smooth(2.2, 1) > 1.7)
    spacing_l = s0 * np.exp(smooth(rng.uniform(20, 34), rng.uniform(0.05, 0.14) if cl == "fused" else rng.uniform(0.12, 0.3)))
    if picks["dense"]: genre.append("dense")
    dec = rng.uniform(0, 1); hole = np.zeros(F3, bool)
    if picks["pocket"]:                                                         # the depth is 'stretched' at an interface: everything beyond it moves back by g
        genre.append("pocket")
        for _ in range(int(rng.integers(3, 7)) if cl == "loose" else int(rng.integers(1, 4))):
            k = np.rint(np.quantile(u / spacing_l + dec, rng.uniform(0.2, 0.8))) + 0.5; b = smooth(rng.uniform(11, 18), 1); g = ndi.gaussian_filter(np.clip(b - np.quantile(b, 1 - (rng.uniform(0.35, 0.8) if cl == "loose" else rng.uniform(0.15, 0.4))), 0, None), 1.5); g = g / (g.max() + 1e-6) * (rng.uniform(3, 8) if cl == "fused" else rng.uniform(8, 30) if cl == "loose" else rng.uniform(5, 16)); uk = (k - dec) * spacing_l; e = np.clip(u - uk, 0, g); hole |= (e > 1.0) & (e < g - 1.0); u = u - e
    Phi = u / spacing_l + dec; f = Phi - np.rint(Phi); gr = np.gradient(Phi); spacing = 1 / (np.sqrt(sum(q * q for q in gr)) + 1e-6); ep = rng.uniform(4.2, 6.2)                                                    # half-thickness of a sheet: at 12-14 px spacing the sheets touch (compact with NO void, like the real scan)
    Ki = np.floor(Phi).astype(np.int64); Ki -= Ki.min(); nK = int(Ki.max()) + 1; aK = np.where(rng.random(nK) < p_open, rng.uniform(opening_lo, opening_hi, nK), -rng.uniform(0.5, 2.5, nK)).astype(np.float32)
    opening = aK[Ki] + smooth(rng.uniform(12, 24), ampB)                                  # half-opening (px) of the interface between sheets K and K+1
    opening = np.minimum(opening, spacing / 2 - rng.uniform(2.6, 4.0)); mat = (0.5 - np.abs(f)) * spacing > opening                                                                   # a sheet keeps at least 2.6-4 px of half-thickness
    if picks["tear"]:
        genre.append("tear"); K = np.rint(Phi)
        for k in rng.choice(np.unique(K[::8, ::8, ::8]), size=min(4, len(np.unique(K[::8, ::8, ::8]))), replace=False): void |= (K == k) & (blob(rng.uniform(8, 14), rng.uniform(0.15, 0.4)) > 0.5)
    mat = (mat | (np.abs(f) * spacing < 2.0)) & ~void & ~hole
    f = np.where(hole, 0.5, f)                                                    # inside a pocket: no sheet
    return np.where(mat, 150, 30).astype(np.uint8), np.clip(np.rint(f * 254), -127, 127).astype(np.int8), "+".join(EN.get(g, g) for g in genre) or "simple", float(np.median(spacing)), float(1 - mat.mean()), np.rint(Phi).astype(np.int16)
EN = {"tidy": "tidy", "medium": "medium", "loose": "loose", "fused": "fused", "fold": "fold", "fault": "fault", "pocket": "pocket", "tear": "tear", "crushed": "crushed", "dense": "dense", "simple": "simple"}                                  # English names of the class and difficulties written to the output
CT, FR, GE, WI = [], [], [], []
for k in range(N):
    ct, fr, ge, es, vi, wi = block_map(); CT.append(ct); FR.append(fr); GE.append(ge); WI.append(wi); print(k, ge, "| median spacing", round(es, 1), "| void", round(vi, 2), flush=True)
np.savez_compressed(OUT, ct=np.stack(CT), frac=np.stack(FR), genre=np.array(GE), winding=np.stack(WI))            # winding = sheet number (integer part of the phase): phase = winding + frac / 254
