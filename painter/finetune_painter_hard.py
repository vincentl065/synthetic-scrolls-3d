"""FINE-TUNE THE PAINTER ON HARD ZONES: real compact / crushed cubes of scrolls kept apart from the benchmark, with their sheet maps;
starts from the painter trained from scratch. Same loss as train_painter.py. A pause file (env PAUSE_FILE) parks the model in RAM to free the GPU."""
import os, glob, json, time, copy, numpy as np, torch
from common import UNet, condition, NS, SD
from inflate import Inflate, denoise3
from multiprocessing import Pool
from cond3d import material
def mat_bits(c): return np.packbits(material(c), axis=-1)
E = os.environ.get; BATCH, Z, T = int(E("BATCH", 4)), int(E("Z", 32)), int(E("T", 96)); MIN, PMIN, LR = float(E("MINUTES", 180)), float(E("CKPT_MIN", 30)), float(E("LR", 2e-4)); PTS = E("PTS", "ckpt_painter_hard"); MAPS_DIR = E("MAPS_DIR", "maps_hard"); START = E("START", "ckpt_painter_p017348.pt"); QL, QM = float(E("QFAR", 0.15)), float(E("QCRUMBS", 0.25))
dev = "cuda"; torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; rng = np.random.default_rng(15122026); torch.manual_seed(15122026)
C = json.load(open("scrolls.json")); STY = {r["name"]: r["style"] for r in C["scrolls"]}; CT, LG, DS, SY = [], [], [], []
for f in sorted(glob.glob(MAPS_DIR + "/*.npz")):
    name = os.path.basename(f)[:-4]
    if name.endswith("_judge"): continue
    z = np.load(f); q, ct, lig, dist = z["q"], z["ct"], z["lig"], z["dist"]; ok = (q[:, 0] < QL) & (q[:, 1] < QM); CT.append(ct[ok]); LG.append(lig[ok]); DS.append(dist[ok]); SY += [STY.get(name, NS)] * int(ok.sum()); print(name, int(ok.sum()), "/", len(ok), flush=True)
MT = []
for g in range(len(CT)): MT.append(np.stack([mat_bits(c) for c in CT[g]]))
print("air maps ready", flush=True)
SY = np.array(SY); IDX = [(g, j) for g in range(len(CT)) for j in range(len(CT[g]))]; N = len(IDX); print("training cubes", N, flush=True)
def batch():
    x = np.zeros((BATCH, Z, T, T), np.uint8); l = np.zeros((BATCH, Z, T, T), np.uint8); d = np.zeros((BATCH, Z, T, T), np.uint8); s = np.zeros(BATCH, np.int64); mt = np.zeros((BATCH, Z, T, T), np.uint8)
    for b in range(BATCH):
        i = int(rng.integers(N)); z0, y0, x0 = int(rng.integers(0, 129 - Z)), int(rng.integers(0, 129 - T)), int(rng.integers(0, 129 - T)); sl = (slice(z0, z0 + Z), slice(y0, y0 + T), slice(x0, x0 + T))
        gq, jq = IDX[i]; a = [CT[gq][jq][sl], np.unpackbits(LG[gq][jq][z0:z0 + Z], axis=-1)[:, y0:y0 + T, x0:x0 + T], DS[gq][jq][sl], np.unpackbits(MT[gq][jq][z0:z0 + Z], axis=-1)[:, y0:y0 + T, x0:x0 + T]]
        if rng.random() < 0.5: a = [v[::-1] for v in a]
        if rng.random() < 0.5: a = [v[:, ::-1] for v in a]
        if rng.random() < 0.5: a = [v[:, :, ::-1] for v in a]
        if rng.random() < 0.5: a = [v.transpose(0, 2, 1) for v in a]
        x[b], l[b], d[b], mt[b] = a; s[b] = SY[i]
    x = torch.from_numpy(x).to(dev).float() / 127.5 - 1; c = condition(torch.from_numpy(l).to(dev).view(-1, T, T), torch.from_numpy(d).to(dev).view(-1, T, T).float() / 4).view(BATCH, Z, 3, T, T)
    return x, torch.cat([c, (torch.from_numpy(mt).to(dev).float() * 2 - 1)[:, :, None]], 2), torch.from_numpy(s).to(dev)
G = Inflate(UNet(cin=1 + 4)).to(dev); G.net.to(memory_format=torch.channels_last); G.zm.to(memory_format=torch.channels_last)            # NO weights loaded: everything starts from random
ema = copy.deepcopy(G).eval().requires_grad_(False); opt = torch.optim.AdamW(G.parameters(), LR, betas=(0.9, 0.99), weight_decay=0.0); step_no = 0; calc = 0.0
c = torch.load(START, map_location=dev, weights_only=False); c["net_ema"] = {k.replace("axe.", "axis_emb."): v for k, v in c["net_ema"].items()}; G.zm.load_state_dict(c["ema"]); G.net.load_state_dict(c["net_ema"]); ema.zm.load_state_dict(c["ema"]); ema.net.load_state_dict(c["net_ema"]); print("FINE-TUNING from", START, flush=True); del c
if os.path.exists(f"{PTS}/last.pt"):
    c = torch.load(f"{PTS}/last.pt", map_location=dev); G.zm.load_state_dict(c["zm_raw"]); G.net.load_state_dict(c["net"]); ema.zm.load_state_dict(c["ema"]); ema.net.load_state_dict(c["net_ema"]); opt.load_state_dict(c["opt"]); step_no, calc = c["step_no"], c["calc"]; print("resuming at step", step_no, flush=True)
os.makedirs(PTS, exist_ok=True); G.train(); last = calc; H = []
def save_model(name, light=False):                                                    # same keys as the other painter checkpoints (zm, ema, net, net_ema): paint_blocks.py reads them as they are
    d = dict(zm=ema.zm.state_dict(), ema=ema.zm.state_dict(), net=G.net.state_dict(), net_ema=ema.net.state_dict(), step_no=step_no, calc=calc, from_scratch=True)
    if not light: d.update(zm_raw=G.zm.state_dict(), opt=opt.state_dict())
    torch.save(d, f"{PTS}/{name}.tmp"); os.replace(f"{PTS}/{name}.tmp", f"{PTS}/{name}")
while calc < MIN * 60 and not os.path.exists("STOP") and not os.path.exists(os.environ.get('PAUSE_FILE', 'PAUSE')):
    t1 = time.time(); x0, cond, sty = batch()
    dc = torch.rand(BATCH, device=dev) < 0.1; cond = torch.where(dc[:, None, None, None, None], torch.zeros_like(cond), cond); sty = torch.where(torch.rand(BATCH, device=dev) < 0.1, torch.full_like(sty, NS), sty)
    sig = torch.exp(torch.randn(BATCH, device=dev) * 1.4 - 1.0); D = denoise3(G, x0 + torch.randn_like(x0) * sig.view(-1, 1, 1, 1), sig, cond, sty)
    w = (sig ** 2 + SD ** 2) / (sig * SD) ** 2; loss = (w.view(-1, 1, 1, 1) * (D - x0) ** 2).mean()
    for gp in opt.param_groups: gp["lr"] = LR * min(1.0, (step_no + 1) / 1000)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); opt.step(); step_no += 1
    with torch.no_grad():
        k = 0.999
        for pe, pn in zip(ema.parameters(), G.parameters()): pe.lerp_(pn, 1 - k)
    H.append(float(loss)); calc += time.time() - t1
    if step_no % 100 == 0: print(f"step {step_no} | loss {np.mean(H[-100:]):.4f} | {calc / step_no:.2f} s/step | {calc / 60:.1f} min", flush=True)
    if calc - last > PMIN * 60: last = calc; save_model("last.pt"); save_model(f"p{step_no:06d}.pt", light=True); print("CHECKPOINT", step_no, flush=True)
save_model("last.pt"); save_model(f"p{step_no:06d}.pt", light=True); print("TRAINING_DONE", step_no, flush=True)
