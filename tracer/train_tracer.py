"""TRAIN THE SHEET TRACER (DINOvol backbone, dino_model.py) and score it on the hand-traced benchmark.
Sources, drawn in equal parts: `ss3d` = SS3D blocks (BLOCKS=glob of block folders; exact target everywhere), `a15k` = real cubes from prep_a15k.py
(only part of the sheets are labelled: the loss counts only within DMAX=4 vx of a labelled surface).
Target: a narrow bell around the sheet; loss = weighted BCE + Dice + continuity along the sheet (LCONT) + anti-blob terms (LMASS, LFALSE),
augmentations: flips, transposition, contrast, blur, 'compact' look (PCOMPACT).
Options: LSEP (weight of voxels 3-7 vx beside a sheet, v2 recipe: 10), CROP (crop side, max 96 with SS3D blocks), LBG (background lesson: on real cubes, dark areas far from any labelled sheet must stay black; BG_THRESH, BG_DIST, BG_EROSION),
START=<weights> + UNFREEZE0=1 (fine-tune the last 4 backbone blocks; LR, LR_BACKBONE), LNORM (orientation loss 1 - |cos|), HEAD_ONLY=1 (train only the
orientation head). Checkpoint every 500 steps (resumable), weights kept every 2,000 steps.
    python train_tracer.py <name> <sources> [steps=6000] [seed=0]"""
import sys, os, glob, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy import ndimage as ndi
NAME, SRC = sys.argv[1:3]
if os.path.exists("SKIP_" + NAME): print("skipped", NAME); sys.exit()
N = int(sys.argv[3]) if len(sys.argv) > 3 else 6000; G = int(sys.argv[4]) if len(sys.argv) > 4 else 0; dev = "cuda"; torch.manual_seed(G); rng = np.random.default_rng(G); C = int(os.environ.get("CROP", 80)); BATCH = int(os.environ.get("BATCH", 4)); BLOCKS = os.environ.get("BLOCKS", "synth_set"); SIG = float(os.environ.get("SIG", 0.9)); LCONT = float(os.environ.get("LCONT", 2.0)); LMASS = float(os.environ.get("LMASS", 10.0)); LFALSE = float(os.environ.get("LFALSE", 1.0)); LCONT = LCONT * (float(os.environ.get("FCONT", 2.0)) if "real" in SRC else 1.0); MARGIN = float(os.environ.get("MARGIN", 0.12))      # LONG lines: continuity doubled when real cubes are present
def block(a, b): return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv3d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())
class Det(nn.Module):
    def __init__(s, w=int(__import__('os').environ.get('WIDTH', 32))):
        super().__init__(); s.e1, s.e2, s.e3, s.e4 = block(1, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w); s.d3, s.d2, s.d1 = block(12 * w, 4 * w), block(6 * w, 2 * w), block(3 * w, w); s.o = nn.Conv3d(w, 1, 1)
    def forward(s, x):
        a = s.e1(x); b = s.e2(Fn.avg_pool3d(a, 2)); c = s.e3(Fn.avg_pool3d(b, 2)); d = s.e4(Fn.avg_pool3d(c, 2))
        u = s.d3(torch.cat([Fn.interpolate(d, size=c.shape[2:], mode="trilinear"), c], 1)); u = s.d2(torch.cat([Fn.interpolate(u, size=b.shape[2:], mode="trilinear"), b], 1))
        return s.o(s.d1(torch.cat([Fn.interpolate(u, size=a.shape[2:], mode="trilinear"), a], 1)))
def target(L): return (ndi.distance_transform_edt(~L) <= 1.5)                                              # L (Z,Y,X) bool: 1 px lines per slice -> 3D band
S = {}; PW = {}                                                                                                  # source -> (list of uint8 volumes, list of bool lines)
for s in SRC.split(","):
    V, T = [], []
    if s in ("old", "ss3d"):
        seen = set()
        for f in sorted(glob.glob(BLOCKS + "/*.npz")):
            z = np.load(f); L = z["traits"]; pq = os.path.basename(f)[:10]                                            # lines kept as bits (memory)
            if s == "ss3d": V += list(z["gen"]); T += [(f, r) for f, r in zip(z["frac"], z["ref"])]
            elif pq not in seen: seen.add(pq); V += list(z["ref"]); T += list(L)                           # the old pipeline has only ONE texture per map
    elif s.startswith("a15k"):
        nmax = int(s.split(":")[1]) if ":" in s else 10 ** 9; EXCL = os.environ.get("A15K_EXCLUDE", "PHerc1545").split(",")
        for f in sorted(glob.glob(os.environ.get("A15K", "data/a15k") + "/*.npz")):
            if os.path.basename(f)[:-4] in EXCL: continue
            if os.path.exists(f[:-4] + "_ct.npy"):                                       # cubes as .npy read on demand (memmap) -> many more cubes without filling the RAM, cache shared between trainings
                ct, dist = np.load(f[:-4] + "_ct.npy", mmap_mode="r"), np.load(f[:-4] + "_dist.npy", mmap_mode="r")
                for i in range(len(ct)): V.append(ct[i]); T.append((dist[i], None))
                continue
            z = np.load(f); ct, dist = z["ct"], z["dist"]
            for i in range(len(ct)): V.append(ct[i].copy()); T.append((dist[i].copy(), None))
            del ct, dist
        if nmax < len(V): k = np.random.default_rng(123).permutation(len(V))[:nmax]; V = [V[i] for i in k]; T = [T[i] for i in k]
    else:
        nmax = int(s.split(":")[1]) if ":" in s else 10 ** 9
        for f in sorted(glob.glob("maps/*.npz")):
            if f.endswith("_juge.npz"): continue
            z = np.load(f); q, ct, lig = z["q"], z["ct"], z["lig"]; ok = np.nonzero((q[:, 0] < 0.15) & (q[:, 1] < 0.25))[0]      # ONE read per file (z["ct"][i] re-reads everything and keeps it all in memory)
            if nmax < 10 ** 9: ok = ok[:max(2, nmax // 4)]
            dist = z["dist"]
            for i in ok: V.append(ct[i].copy()); T.append((dist[i].copy(), None))
            del ct, lig, dist
        if nmax < len(V): k = np.random.default_rng(123).permutation(len(V))[:nmax]; V = [V[i] for i in k]; T = [T[i] for i in k]
    S[s] = (V, T); PW[s] = None
    if s.startswith("real"):                                                   # favour REAL cubes in COMPACT zones (little void), where synthetic blocks struggle
        vd = np.array([float((v[::4, ::4, ::4] < 70).mean()) for v in V]); w = 1.0 + 3.0 * (vd < 0.08) + 1.0 * ((vd >= 0.08) & (vd < 0.15)); PW[s] = w / w.sum()
        print(NAME, "real cubes: void < 8 %:", int((vd < 0.08).sum()), "| 8-15 % :", int(((vd >= 0.08) & (vd < 0.15)).sum()), "| share of draws in compact zones: %.2f" % float(PW[s][vd < 0.08].sum()), flush=True)
    print(NAME, "source", s, ":", len(V), "blocks", flush=True)
def draw_batch(s):
    V, T = S[s]; i = int(rng.integers(len(V))) if PW.get(s) is None else int(rng.choice(len(V), p=PW[s])); v = V[i]; fr, rf = T[i]; o = [int(rng.integers(0, n - C + 1)) for n in v.shape]; sl = tuple(slice(a, a + C) for a in o); a = [v[sl], fr[sl], (v if rf is None else rf)[sl]]
    if rng.random() < 0.5: a = [q[::-1] for q in a]
    if rng.random() < 0.5: a = [q[:, ::-1] for q in a]
    if rng.random() < 0.5: a = [q[:, :, ::-1] for q in a]
    if rng.random() < 0.5: a = [q.transpose(0, 2, 1) for q in a]
    x = (a[0].astype(np.float32) - 105) / 40; x = x * float(rng.uniform(0.8, 1.25)) + float(rng.uniform(-0.25, 0.25))
    if rng.random() < 0.3: x = ndi.gaussian_filter(x, float(rng.uniform(0.3, 0.9)))
    if rng.random() < float(os.environ.get("PCOMPACT", 0.35)): al = float(rng.uniform(0.3, 0.75)); x = al * x + (1 - al) * ndi.gaussian_filter(x, float(rng.uniform(1.5, 3.0)))      # compact look: hollows filled
    return x + rng.normal(0, float(rng.uniform(0, 0.08)), x.shape).astype(np.float32), np.ascontiguousarray(a[1]), np.ascontiguousarray(a[2]), (1 if s.startswith("real") else 2 if s.startswith("a15k") else 0)
def exact_target(fr, rf):
    """fr (B,1,C,C,C) int8 -> bell around the exact surface (sub-voxel distance), unit normal of the sheet, zone where continuity is required"""
    f = fr.float() / 254; Sn, Cs = torch.sin(2 * np.pi * f), torch.cos(2 * np.pi * f); gS = torch.gradient(Sn, dim=(2, 3, 4)); gC = torch.gradient(Cs, dim=(2, 3, 4))
    g = torch.cat([(Cs * a - Sn * b) / (2 * np.pi) for a, b in zip(gS, gC)], 1); ng = g.norm(dim=1, keepdim=True) + 1e-6; d = f.abs() / ng     # distance to the sheet in voxels
    mat = Fn.max_pool3d((rf.float() > 70).float(), 3, 1, 1); y = torch.exp(-d ** 2 / (2 * SIG ** 2)) * mat * (ng < 0.6)                          # huge ng = jump across a fault: no target
    return y, g / ng, (d < 2.5).float() * mat
def real_target(ds):
    """ds (B,1,C,C,C) uint8 = 3D distance to the ATLAS-15k label x 4 -> same bell, normal = gradient of the smoothed distance, continuity required around the sheet (not on its axis, where the gradient vanishes)"""
    d = ds.float() / 4; g = torch.cat(torch.gradient(Fn.avg_pool3d(d, 3, 1, 1), dim=(2, 3, 4)), 1); ng = g.norm(dim=1, keepdim=True) + 1e-6
    return torch.exp(-d ** 2 / (2 * SIG ** 2)), g / ng, ((d >= 0.75) & (d < 2.5) & (ng > 0.3)).float()
PREVIEW = np.load("preview_1545.npy") if os.path.exists("preview_1545.npy") else None                       # compact zone of a REAL scroll: a preview at each checkpoint
def preview(it):
    if PREVIEW is None: return
    M.eval(); o = np.zeros(PREVIEW.shape[1:], np.uint8)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for a0 in range(0, PREVIEW.shape[1], 160):
            for b0 in range(0, PREVIEW.shape[2], 160): o[a0:a0 + 160, b0:b0 + 160] = (torch.sigmoid(M(torch.from_numpy((PREVIEW[:, a0:a0 + 160, b0:b0 + 160].astype(np.float32) - 105) / 40)[None, None].to(dev)).float())[0, 0, PREVIEW.shape[0] // 2] * 255).byte().cpu().numpy()
    torch.cuda.empty_cache(); M.train(); os.makedirs("previews", exist_ok=True); np.save(f"previews/{NAME}_{it:05d}.npy", o)
from dino_model import Dino
LR, UNFREEZE, LRS = float(os.environ.get("LR", 1.5e-3)), int(os.environ.get("UNFREEZE", 0)), float(os.environ.get("LR_BACKBONE", 1e-4))
def optimizer(): return torch.optim.AdamW([dict(params=list(M.a.decoder.parameters()), lr=LR, base=LR)] + ([dict(params=[p for p in M.a.backbone.parameters() if p.requires_grad], lr=LRS, base=LRS)] if any(p.requires_grad for p in M.a.backbone.parameters()) else []), weight_decay=1e-4)
M = Dino().to(dev)
if os.environ.get("START"): _d = torch.load(os.environ["START"], map_location=dev); _r = M.load_state_dict(_d, strict=False); assert not _r.unexpected_keys; M.keep_keys |= set(_d); print(NAME, "start:", os.environ["START"], len(_d), "tensors", flush=True)
if os.environ.get("HEAD_ONLY") == "1":                                                # train ONLY the orientation head (everything else frozen: the sheet trace does not change)
    for _k, _p in M.named_parameters(): _p.requires_grad_(_k.startswith("a.decoder.normal."))
    print(NAME, "only the orientation head is trained:", sum(p.numel() for p in M.parameters() if p.requires_grad), "parameters", flush=True)      # phase 2: start from an already trained decoder
if os.environ.get("UNFREEZE0") == "1": M.do_unfreeze(4); print(NAME, "last 4 backbone blocks unfrozen from the start", flush=True)
op = optimizer(); key_list = list(S); t0 = time.time(); H = []
REP = f"models/{NAME}_resume.pt"; IT0 = 0; os.makedirs("models", exist_ok=True)
if os.path.exists(REP):
    _c = torch.load(REP, map_location=dev)
    if UNFREEZE and _c["it"] >= UNFREEZE: M.do_unfreeze(4); op = optimizer()
    M.load_state_dict(_c["m"], strict=False); op.load_state_dict(_c["o"]); IT0 = _c["it"]; H = list(_c["h"]); print(NAME, "resuming at step", IT0, flush=True)
for it in range(IT0, N):
    while __import__('os').path.exists(__import__('os').environ.get('PAUSE_FILE', 'PAUSE')): M.cpu(); torch.cuda.empty_cache(); __import__('time').sleep(20)
    if next(M.parameters()).device.type == 'cpu': M.to(dev)
    if UNFREEZE and it == UNFREEZE: M.do_unfreeze(4); op = optimizer(); print(NAME, 'unfreezing the last 4 backbone blocks at step', it, flush=True)
    for g in op.param_groups: g["lr"] = g["base"] * min(1, (it + 1) / 300) * (0.5 * (1 + np.cos(np.pi * it / N)) * 0.98 + 0.02)
    B = [draw_batch(key_list[(it * BATCH + j) % len(key_list)]) for j in range(BATCH)]; x = torch.from_numpy(np.stack([b[0] for b in B]))[:, None].to(dev); Y = [real_target(torch.from_numpy(b[1])[None, None].to(dev)) if b[3] else exact_target(torch.from_numpy(b[1])[None, None].to(dev), torch.from_numpy(b[2])[None, None].to(dev)) for b in B]; y, nrm, zc = (torch.cat([q[k] for q in Y]) for k in range(3)); DM = float(os.environ.get("DMAX", 4.0)); m = torch.cat([(torch.from_numpy(b[1])[None, None].to(dev).float() / 4 < DM).float() if b[3] == 2 else torch.ones((1, 1, C, C, C), device=dev) for b in B]); sm = m.sum() + 1
    LNORM = float(os.environ.get("LNORM", 0))                                   # also learn the ORIENTATION of the sheet (normal head of atlas-mini-h, loss 1 - |cos|), on the band around the sheet
    with torch.autocast("cuda", torch.bfloat16): p, nr = M(x, True) if LNORM > 0 else (M(x), None)
    p = p.float()
    pr = torch.sigmoid(p); gp = torch.cat(torch.gradient(pr, dim=(2, 3, 4)), 1); gt = gp - (gp * nrm).sum(1, keepdim=True) * nrm; lc = ((gt ** 2).sum(1, keepdim=True) * zc).sum() / (zc.sum() + 1)
    LSEP = float(os.environ.get("LSEP", 1)); band_strip = ((y < 0.05) & (Fn.max_pool3d(y, 13, 1, 6) > 0.5)).float() if LSEP != 1 else 0      # (v2 recipe, idea from ATLAS) voxels RIGHT BESIDE a sheet (2.5 to 6 vx) weigh LSEP times more -> thinner peak, neighbouring sheets better separated
    l = Fn.binary_cross_entropy_with_logits(p, y, weight=(1 + float(os.environ.get('PPOS', 5)) * y) * m * (1 + (LSEP - 1) * band_strip), reduction="sum") / sm + 1 - (2 * (pr * y * m).sum() + 1) / ((pr * m).sum() + (y * m).sum() + 1) + LCONT * lc + LMASS * (Fn.relu(Fn.avg_pool3d(pr * m, 5, 1, 2) - Fn.avg_pool3d(y * m, 5, 1, 2) - MARGIN) ** 2 * m).sum() / sm + LFALSE * (pr ** 2 * (y < 0.05) * m).sum() / sm      # white is punished only FAR from any sheet (before: also on its edges -> pale lines)
    LBG = float(os.environ.get("LBG", 0))                                   # background lesson: on real cubes the papyrus is only partly labelled, so the
    if LBG > 0:                                                                # model was never punished far from the labels -> grey in the voids and around the scroll. Lesson from ATLAS (code 3 of its train.py): where the scan is DARK
        def background_of(b):                                                          # (< half the median intensity ON the labelled sheets) and FAR from any labelled sheet (> 6 vx), the response must be 0.
            z0 = torch.zeros((1, 1, C, C, C), device=dev)
            if b[3] != 2: return z0
            d = torch.from_numpy(b[1])[None, None].to(dev).float() / 4; ct = torch.from_numpy(b[2].astype(np.float32))[None, None].to(dev); sv = ct[d <= 1]
            if sv.numel() < 50: return z0
            f = ((ct < float(os.environ.get("BG_THRESH", 0.5)) * sv.median()) & (d > float(os.environ.get("BG_DIST", 6)))).float(); e = int(os.environ.get("BG_EROSION", 0))      # erosion = only the LARGE voids (edge, pockets), not the thin slits nor the pale unlabelled sheets
            return 1 - Fn.max_pool3d(1 - f, 2 * e + 1, 1, e) if e else f
        fd = torch.cat([background_of(b) for b in B]); l = l + LBG * Fn.binary_cross_entropy_with_logits(p, torch.zeros_like(p), weight=fd, reduction="sum") / (fd.sum() + 1)
        if it == IT0: print(NAME, "background lesson: share of real-cube voxels concerned in the first batch: %.3f" % float(fd.sum() / max(1, sum(b[3] == 2 for b in B)) / C ** 3), flush=True)
    if LNORM > 0: wn = zc * m; l = l + LNORM * 0.5 * ((1 - (nr.float() * nrm[:, [2, 1, 0]]).sum(1, keepdim=True).abs().clamp(0, 1)) * wn).sum() / (wn.sum() + 1)      # nrm is in z, y, x; the head outputs x, y, z
    op.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_([p for p in M.parameters() if p.requires_grad], 1.0); op.step(); H.append(float(l))
    if (it + 1) in (250, 500) or (it + 1) % 1000 == 0: preview(it + 1)
    if (it + 1) % 1000 == 0 or (it + 1) in (20, 100): print(NAME, it + 1, "loss", round(float(np.mean(H[-500:])), 4), round(time.time() - t0), "s", flush=True)
    if (it + 1) % 500 == 0: torch.save({"m": M.learned(), "o": op.state_dict(), "it": it + 1, "h": H[-500:]}, REP + ".tmp"); os.replace(REP + ".tmp", REP); torch.save(M.learned(), f"models/{NAME}_pas{it + 1 if (it + 1) % 2000 == 0 else 0:05d}.pt") if (it + 1) % 2000 == 0 else None
os.makedirs("models", exist_ok=True); torch.save(M.learned(), f"models/{NAME}.pt")
# ---- evaluation on the hand-traced benchmark
def auc(p, n): r = np.argsort(np.argsort(np.concatenate([p, n]))); return float((r[:len(p)].mean() - (len(p) - 1) / 2) / len(n))
@torch.no_grad()
def predicted(v, Cc=96, Mg=16):
    x = (v.astype(np.float32) - 105) / 40; Sx = np.zeros(v.shape, np.float32)
    for a in range(0, v.shape[0], Cc):
        for b in range(0, v.shape[1], Cc):
            for c in range(0, v.shape[2], Cc):
                sl = [slice(max(u - Mg, 0), min(u + Cc + Mg, n)) for u, n in zip((a, b, c), v.shape)]; t = torch.from_numpy(x[tuple(sl)])[None, None].to(dev); pd = [(-s) % 8 for s in t.shape[2:]]; t = Fn.pad(t, (0, pd[2], 0, pd[1], 0, pd[0]), mode="replicate")
                with torch.autocast("cuda", torch.bfloat16): y = M(t).float()[0, 0, :sl[0].stop - sl[0].start, :sl[1].stop - sl[1].start, :sl[2].stop - sl[2].start]
                i = [slice(u - s.start, u - s.start + min(Cc, n - u)) for u, s, n in zip((a, b, c), sl, v.shape)]; Sx[a:a + Cc, b:b + Cc, c:c + Cc] = torch.sigmoid(y).cpu().numpy()[tuple(i)]
    return Sx
M.eval(); R = {}; VIEWS = {}
for d in sorted(glob.glob("segment_cubes/*")):
    A = []
    for f in sorted(glob.glob(d + "/*.npy")):
        v = np.load(f); z = np.load(f[:-4] + ".npz"); P, Nn = z["pts"], z["normales"]; a = predicted(v)
        if not A: m = v.shape[0] // 2; VIEWS[os.path.basename(d) + "_ct"] = v[m]; VIEWS[os.path.basename(d) + "_p"] = (a[m] * 255).astype(np.uint8)
        read_at = lambda dd: ndi.map_coordinates(a, (P + dd * Nn).T, order=1, mode="nearest")
        A.append(auc(np.concatenate([read_at(dd) for dd in (-1, 0, 1)]), np.concatenate([read_at(dd) for dd in (-6, -5, -4, 4, 5, 6)])))
    R[os.path.basename(d)] = float(np.mean(A))
np.savez_compressed(f"models/{NAME}_views.npz", **VIEWS); avg = float(np.mean(list(R.values()))); print(f"BENCHMARK {NAME} | sources {SRC} | steps {N} | seed {G} | " + " ".join(f"{k} {v:.3f}" for k, v in R.items()) + f" | MEAN {avg:.3f}", flush=True)
open("models/results.tsv", "a").write("\t".join([NAME, SRC, str(N), str(G), f"{avg:.4f}"] + [f"{k}={v:.4f}" for k, v in R.items()]) + "\n")
