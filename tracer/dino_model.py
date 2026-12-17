"""SHEET TRACER ON THE DINOvol BACKBONE: the public, self-supervised DINOvol checkpoint of the Vesuvius Challenge
(scrollprize/g256_compassrope_qknorm_step_781000, no sheet label inside) + the atlas-mini-h decoder architecture (MIT, by Qual) INITIALISED AT RANDOM:
no ATLAS weights are loaded. Input (B, 1, Z, Y, X), any intensity scale (the backbone standardises each cube); output = band logits, and with
normal_out=True also the sheet normal (x, y, z, up to its sign). Sides are padded to a multiple of 8. Saved files keep only what was trained
(decoder + fine-tuned backbone blocks)."""
import sys, torch, torch.nn as nn, torch.nn.functional as Fn
import os
for p in (os.environ.get("DINOVOL_DIR", "third_party/villa/dinovol"), os.environ.get("ATLAS_MINI_H_DIR", "third_party/atlas-mini-h")):      # dinovol: https://github.com/ScrollPrize/villa ; atlas-mini-h (MIT): https://github.com/Qualzz/atlas-mini-h
    if p not in sys.path: sys.path.insert(0, p)
from model import AtlasMiniH
class Dino(nn.Module):
    def __init__(s, unfreeze=0):
        super().__init__(); s.a = AtlasMiniH(trainable_blocks=unfreeze, grad_checkpointing=True); s.keep_keys = set()      # keep_keys: keys to always save (e.g. backbone blocks fine-tuned by an earlier training)
    def do_unfreeze(s, n): s.a.set_trainable_blocks(n)
    def forward(s, x, normal_out=False):
        sh = x.shape[2:]; pd = [(-n) % 8 for n in sh]
        if any(pd): x = Fn.pad(x, (0, pd[2], 0, pd[1], 0, pd[0]), mode="replicate")
        b, n = s.a(x[:, 0]); b = b[:, :, :sh[0], :sh[1], :sh[2]]
        return (b, n[:, :, :sh[0], :sh[1], :sh[2]]) if normal_out else b      # normal: (B,3) unit vector, order x, y, z (as atlas-mini-h), defined up to its sign
    def learned(s):
        g = {k for k, p in s.named_parameters() if p.requires_grad}; return {k: v for k, v in s.state_dict().items() if k.startswith("a.decoder.") or k in g or k in s.keep_keys}
def load_tracer(filepath, dev="cuda"):
    c = torch.load(filepath, map_location="cpu"); M = Dino(); r = M.load_state_dict(c, strict=False); assert not r.unexpected_keys and not any(k.startswith("a.decoder.") for k in r.missing_keys); return M.to(dev).eval()
