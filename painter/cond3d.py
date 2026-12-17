"""3D sheet maps for the painter: the sheet line is a SURFACE in the volume and the distance to it is a 3D distance.
The same functions serve real cubes (a band around the traced surface) and synthetic blocks (a band around the exact surface),
so the painter sees the same kind of map on both sides.
  skeleton3(band): union of the band skeletons in slices of the three directions (a point is kept only where the slice crosses the sheet).
  dist3(L): 3D distance to the surface x 4, capped at 255.    material(ct): coarse air map (3 px blur of (CT > 70) > 0.5)."""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
def skeleton3(band_strip):
    L = np.zeros(band_strip.shape, bool)
    for ax in range(3):
        b = np.moveaxis(band_strip, ax, 0); o = np.zeros(b.shape, bool)
        for i in range(b.shape[0]):
            if not b[i].any(): continue
            s = skeletonize(b[i]) & (ndi.distance_transform_edt(b[i]) <= 4); lab, n = ndi.label(s, np.ones((3, 3)))
            if n: t = np.bincount(lab.ravel()); s &= (t >= 8)[lab]
            o[i] = s
        L |= np.moveaxis(o, 0, ax)
    return L
def dist3(L): return np.clip(np.rint((ndi.distance_transform_edt(~L) if L.any() else np.full(L.shape, 64.0)) * 4), 0, 255).astype(np.uint8)
def material(ct): return ndi.gaussian_filter((ct > 70).astype(np.float32), 3.0) > 0.5
def exact_surface(frac, mat):
    """frac (Z,Y,X) in [-0.5, 0.5], mat bool -> voxels crossed by a sheet (zero crossing between neighbours, in the three directions)"""
    S, C = np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac); p = S > 0; e = np.zeros(p.shape, bool)
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3; a[ax] = slice(0, -1); b[ax] = slice(1, None); a, b = tuple(a), tuple(b); d = (p[a] != p[b]) & (C[a] + C[b] > 0); pre = np.abs(S[a]) <= np.abs(S[b]); e[a] |= d & pre; e[b] |= d & ~pre
    return e & mat
def synth_map(frac, ct):
    """map of a synthetic block, built like that of a real cube: 3-voxel band around the exact surface -> skeleton3 -> 3D distance"""
    mat = ndi.binary_dilation(ct > 90, iterations=1); e = exact_surface(frac, mat); L = skeleton3(ndi.binary_dilation(e, iterations=1) & mat) | e; return L, dist3(L), material(ct)     # the exact surface is always kept (dense zones: the skeleton of the band would merge neighbouring sheets)
