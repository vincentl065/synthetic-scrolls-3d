"""DISTIL THE 3D PAINTER so that it paints a block in a few network passes.
Progressive distillation (Salimans & Ho 2022) adapted to the EDM sampler: in every round the student learns to do in ONE Euler step what its teacher does in TWO steps.
  round 1: teacher = the trained painter, deterministic Heun on the grid of 24 sigmas (47 network passes)  -> student: 12 Euler steps (12 passes)
  round 2: teacher = student 1 (12 steps)  -> student: 6 steps          round 3: teacher = student 2  -> student: 3 steps
Data: the published SS3D blocks (x0 = painted block, map = the one of its exact geometry, style = the one of its pack); no real cube.
Target of the student at sigma s_i, to land where the teacher lands (x2 at sigma s_j) in one Euler step:  D* = x - s_i (x2 - x) / (s_j - s_i)   (D* = x2 if s_j = 0).
After every round: 2 witness blocks painted by the student and by the first teacher (Heun, 24 steps) from the SAME noise -> difference, sharpness, picture.
The witness blocks (the first two) are never drawn for training.
    python distill_painter.py <painter.safetensors> <dataset data folder>      env: BATCH=2 STEPS_PER_ROUND=2500 LR=2e-5 ROUNDS=3 PACKS=0 (0 = all packs) WITNESS=1
    clean stop: create a file named STOP_DISTILL      -> distilled/round<N>.safetensors (use it with DISTILLED=12|6|3 in paint_blocks.py)"""
import os, sys, time, copy, numpy as np, torch
E = os.environ.get; BATCH, STEPS_R, LR, ROUNDS, PACKS, WITNESS = int(E("BATCH", 2)), int(E("STEPS_PER_ROUND", 2500)), float(E("LR", 2e-5)), int(E("ROUNDS", 3)), int(E("PACKS", 0)), E("WITNESS", "1") == "1"; Z, T, N = 32, 96, 24; OUT = "distilled"
STYLE_HARD = ["PHerc1203", "PHerc0358", "PHerc0813", "none", "PHerc0826", "PHerc0191"]          # style of every published pack ("none" = unconditioned)
STYLE_TIDY = ["PHerc0306B", "none", "PHerc1203", "PHerc0358", "PHerc0813", "PHerc0826", "PHerc0191", "PHerc0175A", "PHerc0306B", "none", "PHerc1545", "PHerc0211", "PHerc0306B", "none"]
def block_map(a):
    from cond3d import synth_map
    frac, ct = a; L, D, m = synth_map(frac.astype(np.float32) / 254, ct); return np.packbits(L, axis=-1), np.asarray(D).astype(np.uint8), np.packbits(m, axis=-1)
if __name__ == "__main__":
    from multiprocessing import Pool
    from safetensors.torch import load_file, save_file
    from common import UNet, condition, STYLES, NS, SD
    from inflate import Inflate, denoise3
    TEACHER, DATA = sys.argv[1:3]; dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; rng = np.random.default_rng(1712); torch.manual_seed(1712); os.makedirs(OUT, exist_ok=True)
    # ---- data: published blocks + their maps (cached)
    if not os.path.exists(OUT + "/cache.npz"):
        X, FR, RF, SY = [], [], [], []; t0 = time.time()
        for folder, version, styles in (("tidy", "v6", STYLE_TIDY), ("hard", "v4", STYLE_HARD)):
            for k, s in enumerate(styles[:PACKS] if PACKS else styles):
                z = np.load(f"{DATA}/{folder}/pack_{version}_{k}.npz"); X.append(z["gen"]); FR.append(z["frac"]); RF.append(z["ref"]); SY += [STYLES.index(s) if s in STYLES else NS] * len(z["gen"])
        X, FR, RF = np.concatenate(X), np.concatenate(FR), np.concatenate(RF)
        with Pool(8) as po: R = po.map(block_map, zip(FR, RF), chunksize=4)
        np.savez(OUT + "/cache.tmp.npz", X=X, L=np.stack([r[0] for r in R]), D=np.stack([r[1] for r in R]), M=np.stack([r[2] for r in R]), S=np.array(SY)); os.replace(OUT + "/cache.tmp.npz", OUT + "/cache.npz"); print("map cache:", len(X), "blocks,", round(time.time() - t0), "s", flush=True)
    c = np.load(OUT + "/cache.npz"); X, Lb, Dm, Mb, SY = c["X"], c["L"], c["D"], c["M"], c["S"]; NB = len(X); print("blocks", NB, "| styles", np.bincount(SY, minlength=NS + 1).tolist(), flush=True)
    def cond_of(l, d, m): return torch.cat([condition(torch.from_numpy(l).to(dev).view(-1, T, T), torch.from_numpy(d).to(dev).view(-1, T, T).float() / 4).view(l.shape[0], l.shape[1], 3, T, T), (torch.from_numpy(m).to(dev).float() * 2 - 1)[:, :, None]], 2)
    def draw_batch():
        x = np.zeros((BATCH, Z, T, T), np.uint8); l = np.zeros_like(x); d = np.zeros_like(x); m = np.zeros_like(x); s = np.zeros(BATCH, np.int64)
        for b in range(BATCH):
            i = int(rng.integers(2, NB)) if NB > 2 else 0; z0 = int(rng.integers(0, 97 - Z)); a = [X[i][z0:z0 + Z], np.unpackbits(Lb[i][z0:z0 + Z], axis=-1), Dm[i][z0:z0 + Z], np.unpackbits(Mb[i][z0:z0 + Z], axis=-1)]      # blocks 0 and 1: witnesses, never drawn
            if rng.random() < 0.5: a = [v[::-1] for v in a]
            if rng.random() < 0.5: a = [v[:, ::-1] for v in a]
            if rng.random() < 0.5: a = [v[:, :, ::-1] for v in a]
            if rng.random() < 0.5: a = [v.transpose(0, 2, 1) for v in a]
            x[b], l[b], d[b], m[b] = a; s[b] = SY[i]
        return torch.from_numpy(x).to(dev).float() / 127.5 - 1, cond_of(l, d, m), torch.from_numpy(s).to(dev)
    # ---- networks
    def new_model():
        G = Inflate(UNet(cin=1 + 4)).to(dev); G.net.to(memory_format=torch.channels_last); G.zm.to(memory_format=torch.channels_last); return G
    def load(G, f):
        w = load_file(f); G.zm.load_state_dict({k[3:]: v for k, v in w.items() if k.startswith("zm.")}); G.net.load_state_dict({k[4:].replace("axe.", "axis_emb."): v for k, v in w.items() if k.startswith("net.")}); return G      # released weights name this embedding "axe"
    def save_weights(M, f): save_file({**{"zm." + k: v.contiguous() for k, v in M.zm.state_dict().items()}, **{"net." + k: v.contiguous() for k, v in M.net.state_dict().items()}}, f + ".tmp"); os.replace(f + ".tmp", f)
    smx, smn, rho = 80.0, 0.002, 7.0; SIG = torch.tensor(np.append((smx ** (1 / rho) + np.arange(N) / (N - 1) * (smn ** (1 / rho) - smx ** (1 / rho))) ** rho, 0.0), dtype=torch.float32, device=dev)
    v = lambda s: s.view(-1, 1, 1, 1)
    @torch.no_grad()
    def teacher_step(M, x, si, sj, cond, sty, heun):
        """one step of the teacher from sigma si to sj (tensors (B,)): Heun (round 1) or Euler"""
        d = (x - denoise3(M, x, si, cond, sty)) / v(si); xn = x + v(sj - si) * d
        if heun:
            ok = sj > 0; sjs = torch.where(ok, sj, torch.ones_like(sj)); d2 = (xn - denoise3(M, xn, sjs, cond, sty)) / v(sjs); xn = torch.where(v(ok), x + v(sj - si) * 0.5 * (d + d2), xn)
        return xn
    @torch.no_grad()
    def paint(M, cond, sty, grid_step, heun, noise):
        """whole block (1, 96, T, T): windows of Z slices blended with a bell, as in paint_blocks.py; grid_step = 1 (24 steps), 2 (12), 4 (6), 8 (3)"""
        Zt = cond.shape[1]; Z0 = list(range(0, Zt - Z + 1, Z // 2)); hz = torch.hann_window(Z + 2, periodic=False, device=dev)[1:-1].view(1, Z, 1, 1) + 1e-3; x = noise * SIG[0]
        def Dv(x, s):
            acc = torch.zeros_like(x); w = torch.zeros((1, Zt, 1, 1), device=dev)
            for z0 in Z0: acc[:, z0:z0 + Z] += denoise3(M, x[:, z0:z0 + Z], s.view(1), cond[:, z0:z0 + Z], sty) * hz; w[:, z0:z0 + Z] += hz
            return acc / w
        for i in range(0, N, grid_step):
            sc, sn = SIG[i], SIG[i + grid_step]; d = (x - Dv(x, sc)) / sc; xn = x + (sn - sc) * d
            if heun and sn > 0: xn = x + (sn - sc) * 0.5 * (d + (xn - Dv(xn, sn)) / sn)
            x = xn
        return x.clamp(-1, 1)
    def witnesses(M, grid_step, name):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        R = []; g = torch.Generator(device=dev).manual_seed(7)
        for i in (0, 1):
            cond = cond_of(np.unpackbits(Lb[i], axis=-1)[None], Dm[i][None], np.unpackbits(Mb[i], axis=-1)[None]); sty = torch.tensor([int(SY[i])], device=dev); nz = torch.randn((1, 96, T, T), generator=g, device=dev)
            t0 = time.time(); a = paint(TEACHER_M, cond, sty, 1, True, nz); tt = time.time() - t0; t0 = time.time(); b = paint(M, cond, sty, grid_step, False, nz); ts = time.time() - t0; R.append((a[0].cpu().numpy(), b[0].cpu().numpy(), tt, ts))
        sharp = lambda u: float(np.abs(np.diff(u, axis=1)).mean() + np.abs(np.diff(u, axis=2)).mean())
        df = np.mean([np.abs(a - b).mean() * 127.5 for a, b, _, _ in R]); sh = np.mean([sharp(b) / sharp(a) for a, b, _, _ in R]); tt, ts = np.mean([r[2] for r in R]), np.mean([r[3] for r in R])
        print(f"WITNESSES {name} | {N // grid_step} steps | mean difference with the teacher (same noise) {df:.1f} / 255 | sharpness student / teacher {sh:.2f} | time per block: teacher {tt:.1f} s, student {ts:.1f} s (x{tt / ts:.1f})", flush=True)
        fig, ax = plt.subplots(2, 4, figsize=(20, 10.4), facecolor="#0f0f11")
        for i, (a, b, _, _) in enumerate(R):
            for j, (t, im) in enumerate((("teacher, Heun 24 steps (47 passes)", a[48]), ("student, %d Euler steps" % (N // grid_step), b[48]), ("teacher, side view", a[:, 48]), ("student, side view", b[:, 48]))):
                ax[i, j].imshow(im, cmap="gray", vmin=-0.75, vmax=0.7, interpolation="lanczos"); ax[i, j].set_title(t, color="#e8e8e8", fontsize=13); ax[i, j].axis("off")
        plt.tight_layout(); plt.savefig(f"{OUT}/witnesses_{name}.png", dpi=70, facecolor="#0f0f11"); plt.close()
    TEACHER_M = load(new_model(), TEACHER).eval().requires_grad_(False)
    def checkpoint(S, ema, opt, it, f): torch.save(dict(student=S.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), it=it), f + ".tmp"); os.replace(f + ".tmp", f)
    for rnd in range(1, ROUNDS + 1):
        gs = 2 ** rnd; done = f"{OUT}/round{rnd}.safetensors"                             # grid step of the student: 2, 4, 8
        if os.path.exists(done): print("round", rnd, "already done", flush=True); continue
        Tm = TEACHER_M if rnd == 1 else load(new_model(), f"{OUT}/round{rnd - 1}.safetensors").eval().requires_grad_(False); S = copy.deepcopy(Tm).train().requires_grad_(True); ema = copy.deepcopy(Tm).eval().requires_grad_(False)
        opt = torch.optim.AdamW(S.parameters(), LR, betas=(0.9, 0.99), weight_decay=0.0); it = 0; H = []; res = f"{OUT}/resume_round{rnd}.pt"
        if os.path.exists(res): ck = torch.load(res, map_location=dev, weights_only=False); S.load_state_dict(ck["student"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); it = ck["it"]; print("resuming round", rnd, "at step", it, flush=True)
        idx_ok = torch.arange(0, N, gs, device=dev); it0 = it; t0 = time.time()
        while it < STEPS_R:
            if os.path.exists("STOP_DISTILL"): checkpoint(S, ema, opt, it, res); print("STOP requested, round", rnd, "step", it, flush=True); sys.exit()
            x0, cond, sty = draw_batch(); i = idx_ok[torch.randint(len(idx_ok), (BATCH,), device=dev)]; si, sm, sj = SIG[i], SIG[i + gs // 2], SIG[i + gs]; x = x0 + torch.randn_like(x0) * v(si)
            x2 = teacher_step(Tm, teacher_step(Tm, x, si, sm, cond, sty, rnd == 1), sm, sj, cond, sty, rnd == 1)
            target = torch.where(v(sj > 0), x - v(si) * (x2 - x) / v(torch.where(sj > 0, sj - si, -torch.ones_like(si))), x2)
            D = denoise3(S, x, si, cond, sty); w = ((si ** 2 + SD ** 2) / (si * SD) ** 2).clamp(max=1e4); loss = (v(w) * (D - target) ** 2).mean()
            for gp in opt.param_groups: gp["lr"] = LR * min(1.0, (it + 1) / 200)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(S.parameters(), 1.0); opt.step(); it += 1
            with torch.no_grad():
                k = min(0.999, (1 + it) / (10 + it))
                for a, b in zip(ema.parameters(), S.parameters()): a.lerp_(b, 1 - k)
            H.append(float(loss))
            if it % 100 == 0 or it == STEPS_R: print(f"round {rnd} | step {it}/{STEPS_R} | loss {np.mean(H[-100:]):.4f} | {(time.time() - t0) / max(it - it0, 1):.2f} s/step", flush=True)
            if it % 500 == 0: checkpoint(S, ema, opt, it, res)
        save_weights(ema, done); print("ROUND_DONE", rnd, flush=True)
        if WITNESS: witnesses(ema, gs, "round%d_%dsteps" % (rnd, N // gs))
        del S, ema, opt; torch.cuda.empty_cache()
    print("DISTILLATION_DONE", flush=True)
