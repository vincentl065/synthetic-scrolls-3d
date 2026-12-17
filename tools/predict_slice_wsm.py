"""WSM v2 (scrollprize/winding_surface_model_v2) on the SAME whole slice as predict_slice.py (same z, same crop), to compare it with Prism and ATLAS.
WSM wants 192^3 cubes: 192 slices centred on the middle slice of predict_slice (z = ZB*128+64) are read, 192 tiles in y/x every 128 px, bell blending, the middle slice is kept.
Outputs: wsm_band = sheet presence (sigmoid of "band"); wsm_lines = band x closeness to an integer level of the phase (the sheets of WSM are its integer levels).
    python predict_slice_wsm.py <scroll> <z chunk> <out.npz> <light_weights.pt>"""
import sys, os, json, time, urllib.request, numpy as np, numcodecs, torch
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
sys.path[:0] = [os.environ.get("VILLA", "villa") + "/vesuvius/src", os.environ.get("VILLA", "villa") + "/dinovol"]
from vesuvius.neural_tracing.winding_models.atlas_surface.model import AtlasV9Model
SCROLL, ZB, OUT, WEIGHTS = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; dev = "cuda"; t0 = time.time()
R = [r for r in json.load(open("scrolls.json"))["scrolls"] if r["name"] == SCROLL][0]; B = R["url"]
assert R["lim"] is None or (ZB + 2) * 128 < R["lim"] - 256, "zone du jury"
def fetch(u):
    for e in range(5):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except urllib.error.HTTPError as ex:
            if ex.code in (403, 404): return None
            time.sleep(1 + e)
        except Exception: time.sleep(1 + e)
    return None
za = json.loads(fetch(B + ".zarray")); sep = za.get("dimension_separator", "."); codec = numcodecs.get_codec(za["compressor"]) if za["compressor"] else None; sh = za["shape"]; ny, nx = -(-sh[1] // 128), -(-sh[2] // 128)
ZC = ZB * 128 + 64; ZA = ZC - 96                                                     # 192 slices [ZA, ZA+192): end of layer ZB-1, layer ZB, start of ZB+1
CACHE = f"dalle_{SCROLL}_{ZB}.npz"
V = np.zeros((192, ny * 128, nx * 128), np.uint8) if not os.path.exists(CACHE) else None
def one(c):
    zb, a, b = c; d = fetch(B + sep.join(map(str, c)))
    if d is None: return
    blk = np.frombuffer(codec.decode(d) if codec else d, np.uint8).reshape(128, 128, 128); z0 = zb * 128; s0, s1 = max(ZA, z0), min(ZA + 192, z0 + 128)
    V[s0 - ZA:s1 - ZA, a * 128:a * 128 + 128, b * 128:b * 128 + 128] = blk[s0 - z0:s1 - z0]
if not os.path.exists(CACHE):
    with ThreadPoolExecutor(48) as ex: list(ex.map(one, [(zb, a, b) for zb in (ZB - 1, ZB, ZB + 1) for a in range(ny) for b in range(nx)]))
if V is None: c = np.load(CACHE); V, y0, x0 = c["V"], int(c["y0"]), int(c["x0"])
else: ys, xs = np.nonzero(V[96] > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; V = V[:, y0:y1, x0:x1]; np.savez(CACHE, V=V, y0=y0, x0=x0)
H, W = V.shape[1:]
print("slab", V.shape, "z", ZC, round(time.time() - t0), "s of download", flush=True)
ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False); cfg = ck["cfg"]
M = AtlasV9Model(init_backbone="none", pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 0)), pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)), vit_attention_mode=str(cfg.get("vit_attention_mode", "full")), decoder_96_only=bool(cfg.get("decoder_96_only", False))).to(dev)
M.load_state_dict(ck["model"], strict=True); M.enable_channels_last_3d(); M.eval(); del ck
T, STEPS = 192, 128; w1 = np.sin(np.pi * (np.arange(T) + 0.5) / T) ** 2 + 1e-3; WT = np.outer(w1, w1).astype(np.float32)
A = np.zeros((H, W), np.float32); Lg = np.zeros((H, W), np.float32); Wt = np.zeros((H, W), np.float32); INSIDE = ndi.binary_erosion(V[96] > 0, iterations=2)
L = [(a, b) for a in range(-STEPS // 2, H, STEPS) for b in range(-STEPS // 2, W, STEPS) if (V[96, max(a, 0):a + T, max(b, 0):b + T] > 0).mean() > 0.01]; t1 = time.time()
with torch.inference_mode():
    for i, (a, b) in enumerate(L):
        c = np.zeros((T, T, T), np.uint8); ya, xa = max(a, 0), max(b, 0); s = V[:, ya:a + T, xa:b + T]; c[:, ya - a:ya - a + s.shape[1], xa - b:xa - b + s.shape[2]] = s
        x = (torch.from_numpy(c).to(dev).float() / 255.0)[None, None].contiguous(memory_format=torch.channels_last_3d)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16): o = M(x)
        bd = o["band"].float().sigmoid()[0, 0, 96].cpu().numpy(); ph = o["phi_192"].float()[0, 0, 96].cpu().numpy(); fr = np.abs(ph - np.rint(ph)); lg = bd * np.clip(1 - fr / 0.15, 0, 1)
        yb, xb = min(a + T, H), min(b + T, W); sl = (slice(ya - a, yb - a), slice(xa - b, xb - b))
        A[ya:yb, xa:xb] += (bd * WT)[sl]; Lg[ya:yb, xa:xb] += (lg * WT)[sl]; Wt[ya:yb, xa:xb] += WT[sl]
        if i % 100 == 0: print(i, "/", len(L), round(time.time() - t1), "s", flush=True)
f = lambda m: (np.clip(m / np.maximum(Wt, 1e-6), 0, 1) * 255 * INSIDE).astype(np.uint8)
np.savez_compressed(OUT, ct=V[96], z=ZC, y0=y0, x0=x0, wsm_band=f(A), wsm_lines=f(Lg)); print("DONE", SCROLL, len(L), "tiles", round(time.time() - t1), "s of compute", flush=True)
