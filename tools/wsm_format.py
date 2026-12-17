"""Common format for the lines of WSM v2, so that its images and numbers read like those of Prism and ATLAS:
1. width: its phase lines are thinner (~2.4 px at half height) than those of Prism (~3.5) and ATLAS (~4.4) -> gaussian blur of 0.8 px;
2. intensity: the median along its lines is ~140/255 against ~220 for Prism and ATLAS -> linear gain to bring it to 220 (clipped at 255).
Images AND numbers use this same map."""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
SIGMA, TARGET = 0.8, 220.0
def wsm_lines(f):
    w = np.load(f)["wsm_lines"].astype(np.float32); b = ndi.gaussian_filter(w, SIGMA)
    sq = skeletonize(b > 0.5 * np.percentile(b[b > 0], 99)); g = TARGET / max(float(np.median(b[sq])), 1e-6)
    return np.clip(b * g, 0, 255).astype(np.uint8)
