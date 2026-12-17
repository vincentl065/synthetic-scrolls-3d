"""GENERATE painted SS3D blocks with the 3D painter. Sources: synth <maps.npz> = exact maps of geometry blocks (make_geometry.py);
real <cubes.npz> = maps of real cubes (to compare generated and real on the same map). The volume is denoised by overlapping windows of Z slices
(bell-shaped blending): any height, no seam.
    python paint_blocks.py <painter.pt> synth|real <in.npz> <out.npz> [n=8] [first=0]      env: STEPS=32 CHURN=30 STYLE=PHerc1545 Z=32 BATCH_VOL=4 SEED=0   DISTILLED=12|6|3 with the distilled weights (that many Euler steps, no noise added)"""
import os, sys, time, numpy as np, torch
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from common import UNet, condition, STYLES, NS
from inflate import Inflate, denoise3
from cond3d import synth_map, material
E = os.environ.get; PT, SRC, INFILE, OUT = sys.argv[1:5]; NB = int(sys.argv[5]) if len(sys.argv) > 5 else 8; I0 = int(sys.argv[6]) if len(sys.argv) > 6 else 0
STEPS, CHURN, Z, BATCH_VOL, G0 = int(E("STEPS", 32)), float(E("CHURN", 30)), int(E("Z", 32)), int(E("BATCH_VOL", 4)), int(E("SEED", 0)); DIST = int(E("DISTILLED", 0)); STY = STYLES.index(E("STYLE", "PHerc1545")) if E("STYLE", "PHerc1545") in STYLES else NS; dev = "cuda"
net = UNet(cin=1 + 4); G = Inflate(net); FIB = [False]   # FIB: the checkpoint expects 2 fibre channels (0 = map absent)
if PT != "2D":
    if PT.endswith(".safetensors"):                                                     # released weights: zm.* and net.* (EMA)
        from safetensors.torch import load_file; w = load_file(PT); c = {"ema": {k[3:]: v for k, v in w.items() if k.startswith("zm.")}, "net_ema": {k[4:]: v for k, v in w.items() if k.startswith("net.")}}
    else: c = torch.load(PT, map_location="cpu")
    G.zm.load_state_dict(c["ema"])
    net.load_state_dict({k.replace("axe.", "axis_emb."): v for k, v in c["net_ema"].items()})          # released weights name this embedding "axe"
G.to(dev).eval(); net.to(memory_format=torch.channels_last); G.zm.to(memory_format=torch.channels_last); torch.backends.cudnn.benchmark = True
def lines_h(frac, mat):
    f = frac; l = np.zeros(f.shape, bool)
    for d in (1, 2):
        b = np.roll(f, -1, axis=d); c = (f * b <= 0) & (np.abs(f - b) < 0.5); c[(slice(None),) * d + (-1,)] = False; pa = c & (np.abs(f) <= np.abs(b)); l |= pa; l |= np.roll(c & ~pa, 1, axis=d)
    l &= mat; l = np.stack([skeletonize(s) for s in l]); return l, np.stack([ndi.distance_transform_edt(~s) if s.any() else np.full(s.shape, 64.0) for s in l]).astype(np.float32)
@torch.no_grad()
def volumes(L, D, g, fib=None, mat3=None):
    """L, D: (B,Zt,H,W) -> generated volumes, uint8"""
    B, Zt, H, W = L.shape; cond = condition(torch.from_numpy(L).to(dev).view(-1, H, W), torch.from_numpy(D).to(dev).view(-1, H, W)).view(B, Zt, 3, H, W); sty = torch.full((B,), STY, dtype=torch.long, device=dev)
    cond = torch.cat([cond, (torch.from_numpy(mat3).to(dev).float() * 2 - 1)[:, :, None]], 2)
    if FIB[0]: cond = torch.cat([cond, torch.zeros((B, Zt, 2, H, W), device=dev) if fib is None else torch.from_numpy(fib).to(dev).float() * 2 - 1], 2)
    Z0 = list(range(0, max(Zt - Z, 0) + 1, Z // 2)); Z0 = Z0 if Z0[-1] + Z >= Zt else Z0 + [Zt - Z]; hz = torch.hann_window(Z + 2, periodic=False, device=dev)[1:-1].view(1, Z, 1, 1) + 1e-3
    smx, smn, rho = 80.0, 0.002, 7.0; t = np.arange(STEPS); sig = np.append((smx ** (1 / rho) + t / (STEPS - 1) * (smn ** (1 / rho) - smx ** (1 / rho))) ** rho, 0.0); sig = np.append((smx ** (1 / rho) + np.arange(24) / 23 * (smn ** (1 / rho) - smx ** (1 / rho))) ** rho, 0.0)[::24 // DIST] if DIST else sig          # distilled painter: DIST Euler steps on the 24-sigma grid
    x = torch.randn((B, Zt, H, W), generator=g, device=dev) * sig[0]
    def Dv(x, s):
        acc = torch.zeros_like(x); w = torch.zeros((1, Zt, 1, 1), device=dev); sv = torch.full((B,), float(s), device=dev)
        for z0 in Z0:
            for b in range(0, B, BATCH_VOL): acc[b:b + BATCH_VOL, z0:z0 + Z] += denoise3(G, x[b:b + BATCH_VOL, z0:z0 + Z], sv[b:b + BATCH_VOL], cond[b:b + BATCH_VOL, z0:z0 + Z], sty[b:b + BATCH_VOL]) * hz
            w[:, z0:z0 + Z] += hz
        return acc / w
    for i in range(len(sig) - 1):
        if DIST: x = x + (sig[i + 1] - sig[i]) * (x - Dv(x, sig[i])) / sig[i]; continue
        sc, sn = sig[i], sig[i + 1]; gm = min(CHURN / STEPS, 2 ** 0.5 - 1) if 0.05 <= sc <= 50 else 0.0; sh = sc * (1 + gm)
        if gm > 0: x = x + (sh ** 2 - sc ** 2) ** 0.5 * 1.003 * torch.randn(x.shape, generator=g, device=dev)
        d = (x - Dv(x, sh)) / sh; xn = x + (sn - sh) * d
        if sn > 0: d2 = (xn - Dv(xn, sn)) / sn; xn = x + (sn - sh) * (0.5 * d + 0.5 * d2)
        x = xn
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
z = np.load(INFILE); g = torch.Generator(device=dev).manual_seed(G0); t0 = time.time(); R, LL, REF, FR = [], [], [], []
for b0 in range(I0, I0 + NB, BATCH_VOL * 2):
    idx = list(range(b0, min(b0 + BATCH_VOL * 2, I0 + NB)))
    if SRC == "synth":
        P = [synth_map(z["frac"][i].astype(np.float32) / 254, z["ct"][i]) for i in idx]; L = np.stack([p[0] for p in P]); D = np.stack([p[1] for p in P]).astype(np.float32) / 4; mat3 = np.stack([p[2] for p in P]); REF.append(z["ct"][idx]); FR.append(z["frac"][idx])
    else:
        L = np.stack([np.unpackbits(z["lig"][i], axis=-1)[16:112, 16:112, 16:112].astype(bool) for i in idx]); D = np.stack([z["dist"][i][16:112, 16:112, 16:112].astype(np.float32) / 4 for i in idx]); REF.append(np.stack([z["ct"][i][16:112, 16:112, 16:112] for i in idx])); mat3 = np.stack([material(c) for c in REF[-1]])
    fib = None
    if SRC == 'real' and FIB[0] and E('FIBRES', '0') == '1':
        zf = np.load(INFILE.replace('maps/', 'maps_f/')); fib = np.stack([np.stack([np.unpackbits(zf[k][i], axis=-1)[16:112, 16:112, 16:112] for k in ('fh', 'fv')], 1) for i in idx])   # (B,Z,2,H,W)
    R.append(volumes(L, D, g, fib, mat3)); LL.append(np.packbits(L, axis=-1)); print(f"{idx[-1] + 1 - I0}/{NB} blocks · {time.time() - t0:.0f} s", flush=True)
    d = dict(gen=np.concatenate(R), traits=np.concatenate(LL), ref=np.concatenate(REF))
    if FR: d["frac"] = np.concatenate(FR)
    if "winding" in z.files: d["winding"] = z["winding"][I0:idx[-1] + 1]                         # sheet number of every voxel, copied from the geometry file
    np.savez(OUT + ".tmp.npz", **d); os.replace(OUT + ".tmp.npz", OUT)
print("GEN_DONE", flush=True)
