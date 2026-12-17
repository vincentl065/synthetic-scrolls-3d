"""SHEET MAPS of the real cubes by Qual's clean model (Qualzz20/atlas-mini-h-3d-ink-prize, prize-allowed surfaces only, MIT):
recto band (probability > 0.5) -> 3D sheet surfaces (1 vx) + 3D distance map. Quality per cube (on horizontal slices): far = share of papyrus more than 8 px
from a sheet; crumbs = share of sheet traces in pieces under 20 px. The painter keeps cubes with far < 0.15 and crumbs < 0.25.
    PYTHONPATH=villa/dinovol:prize/recipe python sheet_maps.py   (env ATLAS_WEIGHTS = path to the atlas-mini-h weights) -> maps/<scroll>.npz (ct, lig as bits, dist, q)"""
import os, glob, time, numpy as np
from multiprocessing import Pool
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from cond3d import skeleton3, dist3
def sheet_map(a):
    ct, p = a; L = np.zeros(p.shape, bool); D = np.zeros(p.shape, np.uint8); far, short, tot = [], 0, 0
    for z in range(p.shape[0]):
        s = skeletonize(p[z]); lab, n = ndi.label(s, np.ones((3, 3)))
        if n:
            t = np.bincount(lab.ravel()); s &= (t >= 8)[lab]; short += int(t[1:][(t[1:] >= 8) & (t[1:] < 20)].sum()); tot += int(t[1:][t[1:] >= 8].sum())
        d = ndi.distance_transform_edt(~s) if s.any() else np.full(s.shape, 64.0); L[z] = s; D[z] = np.clip(np.rint(d * 4), 0, 255)
        if z % 8 == 0:
            m = ndi.gaussian_filter(ct[z].astype(np.float32), 1) > 70
            if m.any(): far.append(float((d[m] > 8).mean()))
    L3 = skeleton3(p); return np.packbits(L3, axis=-1), dist3(L3), (float(np.mean(far)) if far else 1.0, short / max(tot, 1))     # line = 3D SURFACE, 3D distance; the quality score is still that of the horizontal slices
if __name__ == "__main__":
    import torch; from model import AtlasMiniH
    M = AtlasMiniH.from_pretrained(path=os.environ.get("ATLAS_WEIGHTS", "prize/atlas-mini-h-3DINKOK.safetensors")).cuda().eval(); os.makedirs("maps", exist_ok=True); t0 = time.time()
    for d in sorted(glob.glob("cubes/*")):
        s = "maps/" + os.path.basename(d) + ".npz"
        if os.path.exists(s): continue
        F = sorted(glob.glob(d + "/*.npy")); CT = np.stack([np.load(f) for f in F]); P = np.zeros(CT.shape, bool)
        for i in range(0, len(CT), 4):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16): band, _ = M(torch.from_numpy(CT[i:i + 4]).cuda())
            P[i:i + 4] = (band[:, 0].float() > 0).cpu().numpy()
        with Pool(int(os.environ.get("WORKERS", min(32, os.cpu_count())))) as po: R = po.map(sheet_map, zip(CT, P), chunksize=2)
        q = np.array([r[2] for r in R], np.float32); np.savez(s + ".tmp.npz", ct=CT, lig=np.stack([r[0] for r in R]), dist=np.stack([r[1] for r in R]), q=q, names=np.array([os.path.basename(f) for f in F])); os.replace(s + ".tmp.npz", s)
        print(os.path.basename(d), len(F), "cubes | far median", round(float(np.median(q[:, 0])), 3), "| crumbs median", round(float(np.median(q[:, 1])), 3), "| kept (far < 0.15 and crumbs < 0.25)", int(((q[:, 0] < 0.15) & (q[:, 1] < 0.25)).sum()), "|", round(time.time() - t0), "s", flush=True)
    print("MAPS_DONE", flush=True)
