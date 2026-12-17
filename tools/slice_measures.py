"""MULTI-SCROLL BENCHMARK: on a whole slice of each scroll, line length, breaks and merges of the extracted lines + background, for Prism, ATLAS (same overlapping tiles), WSM v2, SS3D only and ATLAS-15k labels only.
Lines = skeleton of the response above half the model's median response on its own lines. Merge = branching point of the skeleton (cluster of pixels with 3 neighbours or more). Background: thresholds relative to the papyrus intensity of each scroll.
    python slice_measures.py <out.json>"""
import sys, json, glob, numpy as np
from skimage.morphology import skeletonize; from scipy import ndimage as ndi
G = "E:/vesuvius/rouleau_synthetique/realisme14/gonfle/"; K = np.ones((3, 3), np.uint8)
SRC = {"PHerc1545": {"ct": (G + "pod_2607325/coupe_1545_d_v2.npz", "ct"), "ours": (G + "pod_2607325/coupe_1545_d_v2.npz", "d_v2"), "atlas": (G + "coupe_1545_atlas_recouv.npz", "atlas3dink"), "ss3d": (G + "pod_2606590/coupe_1545_d_ss3dseul_dg.npz", "d_ss3dseul_dg"), "a15k": (G + "pod_2605333/coupe_1545_d_seul.npz", "d_seul")},
       "Paris4": {"ct": (G + "pod_2607325/coupe_paris4_d_v2.npz", "ct"), "ours": (G + "pod_2607325/coupe_paris4_d_v2.npz", "d_v2"), "atlas": (G + "pod_2607733/coupe_bm_Paris4.npz", "atlas3dink"), "ss3d": (G + "pod_2606590/coupe_paris4_d_ss3dseul_dg.npz", "d_ss3dseul_dg"), "a15k": (G + "pod_2605333/coupe_paris4_d_seul.npz", "d_seul")}}
for f in sorted(glob.glob(G + "pod_2607733/coupe_bm_PHerc*.npz")):
    r = f.split("coupe_bm_")[1][:-4]; SRC[r] = {"ct": (f, "ct"), "ours": (f, "d_v2"), "atlas": (f, "atlas3dink"), "ss3d": (f, "d_ss3dseul_dg"), "a15k": (f, "d_seul")}
import os
for r in SRC:
    fw = G + "pod_2607733/coupe_wsm_%s.npz" % r
    if os.path.exists(fw): SRC[r]["wsm"] = (fw, "wsm_lines")
R = {}
for scroll, S in SRC.items():
    if scroll == "Paris4": continue
    ct = np.load(S["ct"][0])[S["ct"][1]].astype(np.float32); inside = ct > 0; smooth = ndi.gaussian_filter(ct, 2); pap = float(np.median(smooth[inside])); hi, lo = 0.65 * pap, 0.55 * pap
    solid = ndi.binary_fill_holes(ndi.binary_opening(smooth > hi, iterations=8)); outside = inside & ~solid & (smooth < lo); pockets = ndi.binary_erosion(smooth < lo, iterations=2) & solid; R[scroll] = {}
    for m in ("ours", "atlas", "ss3d", "a15k", "wsm"):
        if m not in S: continue
        try: r = (__import__("wsm_format").wsm_lines(S[m][0]) if m == "wsm" else np.load(S[m][0])[S[m][1]]).astype(np.float32)
        except Exception as e: print(scroll, m, "missing", e); continue
        if r.shape != ct.shape: print(scroll, m, "shape", r.shape, ct.shape); continue
        s = 0.5 * np.median(r[skeletonize(r > 127)]); sq = skeletonize(r > s); v = ndi.convolve(sq.astype(np.uint8), K, mode="constant") - 1; lj, nj = ndi.label(ndi.binary_dilation(sq & (v >= 3)))
        tr, nt = ndi.label(sq & ~ndi.binary_dilation(sq & (v >= 3)), np.ones((3, 3))); lg = np.sort(np.bincount(tr.ravel())[1:])[::-1]; cu = np.cumsum(lg)
        n50 = int(lg[np.searchsorted(cu, cu[-1] / 2)]); p200 = float(lg[lg >= 200].sum() / cu[-1])            # lengths: N50 of the pieces (between ends and branching points) + share of line pixels in pieces >= 200 px
        R[scroll][m] = dict(n50=n50, part200=p200, ends=float(1000 * (sq & (v == 1)).sum() / sq.sum()), merges=float(1000 * nj / sq.sum()), outside=float(r[outside].mean()) if outside.any() else None, pockets=float(r[pockets].mean()) if pockets.any() else None, line_px=int(sq.sum()))
        print("%-10s %-6s | N50 %4d px | >=200px %3.0f %% | ends %5.1f | merges %5.2f | outside %s | pockets %s" % (scroll, m, n50, 100 * p200, R[scroll][m]["ends"], R[scroll][m]["merges"], R[scroll][m]["outside"] and round(R[scroll][m]["outside"]), R[scroll][m]["pockets"] and round(R[scroll][m]["pockets"])), flush=True)
json.dump(R, open(sys.argv[1], "w"), indent=1)
