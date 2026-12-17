"""3D painter network: a 2D U-Net plus small HEIGHT-COUPLING layers (along z) after each block, initialised at zero, so that at step 0
the network is exactly the 2D U-Net applied slice by slice; training learns the consistency between neighbouring slices
(the idea of video models built on an image model).
Input: volume (B, Z, H, W), per-slice conditioning (B, Z, C, H, W), sigma and style per volume."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from common import UNet, Block, SD
class Coupling(nn.Module):
    """height coupling: convolution over 3 slices, written in 2D on (Z, H x W) (much faster than a 3D convolution with a (3,1,1) kernel)"""
    def __init__(s, c):
        super().__init__(); s.n = nn.GroupNorm(32, c); s.c1 = nn.Conv2d(c, c, (3, 1), padding=(1, 0)); s.n2 = nn.GroupNorm(32, c); s.c2 = nn.Conv2d(c, c, (3, 1), padding=(1, 0))
        nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s, h, Z):
        BZ, C, H, W = h.shape; v = h.reshape(BZ // Z, Z, C, H * W).permute(0, 2, 1, 3).contiguous(memory_format=torch.channels_last)
        v = s.c2(F.silu(s.n2(s.c1(F.silu(s.n(v)))))); return h + v.permute(0, 2, 1, 3).reshape(BZ, C, H, W)
class Inflate(nn.Module):
    def __init__(s, net=None):
        super().__init__(); s.net = net or UNet(); n = s.net
        s.zm = nn.ModuleList([Coupling(m.c2.out_channels) for m in list(n.down) + list(n.mid) + list(n.up) if isinstance(m, Block)])
    def couplings(s): return s.zm.parameters()
    def forward(s, x, cn, cond, sty, axis_id, Z):
        """x (B*Z,1,H,W), cond (B*Z,3,H,W), cn / sty / axe (B*Z,)"""
        n = s.net; e = n.emb(cn, sty, axis_id); h = n.cin(torch.cat([x, cond], 1)); hs = [h]; i = 0
        for m in n.down:
            if isinstance(m, Block): h = s.zm[i](n._b(m, h, e), Z); i += 1
            else: h = m(h)
            hs.append(h)
        for m in n.mid: h = s.zm[i](m(h, e), Z); i += 1
        for m in n.up:
            if isinstance(m, Block): h = s.zm[i](n._b(m, torch.cat([h, hs.pop()], 1), e), Z); i += 1
            else: h = m(h)
        return n.out(h)
def denoise3(G, x, sig, cond, sty):
    """D(x; sigma) EDM on a volume. x (B,Z,H,W), cond (B,Z,3,H,W), sig (B,), sty (B,) -> (B,Z,H,W)"""
    B, Z, H, W = x.shape; s = sig.view(B, 1, 1, 1); cs = SD ** 2 / (s ** 2 + SD ** 2); co = s * SD / (s ** 2 + SD ** 2).sqrt(); ci = 1 / (s ** 2 + SD ** 2).sqrt()
    r = lambda t: t.repeat_interleave(Z)
    with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
        Fx = G((x * ci).reshape(B * Z, 1, H, W).contiguous(memory_format=torch.channels_last), r(sig.log() / 4), cond.reshape(B * Z, cond.shape[2], H, W).contiguous(memory_format=torch.channels_last), r(sty), torch.zeros(B * Z, dtype=torch.long, device=x.device), Z).float()
    return cs * x + co * Fx.view(B, Z, H, W)

def widen(net, plus=2):
    """adds `plus` conditioning channels (H and V fibre maps) at the input of the 2D network; new weights at zero: at first the network ignores these maps"""
    c = net.cin; n = torch.nn.Conv2d(c.in_channels + plus, c.out_channels, 3, padding=1)
    with torch.no_grad(): n.weight.zero_(); n.weight[:, :c.in_channels] = c.weight; n.bias.copy_(c.bias)
    net.cin = n; return net
