"""Neural network architectures of Naqsha3D.

M1 Sketch2Plan   : pix2pix conditional GAN (U-Net generator + PatchGAN discriminator)
M2 PlanParser    : multi-task U-Net with ResNet-34 encoder (rooms/walls, openings, junctions)
M3 LayoutFormer  : autoregressive transformer decoder with cross-attention to a room encoding
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def n_params(m: nn.Module) -> float:
    return sum(p.numel() for p in m.parameters()) / 1e6


# ===========================================================================
# M2 PlanParser
# ===========================================================================
class _DecBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class PlanParser(nn.Module):
    """Outputs a dict with 'room' (12 logits), 'icon' (3 logits) and 'junction' (1 logit) maps."""
    N_ROOM, N_ICON = 12, 3

    def __init__(self, pretrained: bool = False):
        super().__init__()
        import torchvision
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)      # /2, 64
        self.pool = r.maxpool                                  # /4
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4,/8,/16,/32
        self.d4 = _DecBlock(512, 256, 256)
        self.d3 = _DecBlock(256, 128, 128)
        self.d2 = _DecBlock(128, 64, 64)
        self.d1 = _DecBlock(64, 64, 48)
        self.d0 = _DecBlock(48, 0, 32)
        self.head = nn.Conv2d(32, self.N_ROOM + self.N_ICON + 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: (B,3,H,W) in [0,1]
        x = (x - self.mean) / self.std
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        y = self.d4(s4, s3)
        y = self.d3(y, s2)
        y = self.d2(y, s1)
        y = self.d1(y, s0)
        y = self.d0(y)
        o = self.head(y)
        return {"room": o[:, :self.N_ROOM], "icon": o[:, self.N_ROOM:self.N_ROOM + self.N_ICON],
                "junction": o[:, -1:]}


# ===========================================================================
# M1 Sketch2Plan (pix2pix)
# ===========================================================================
class UnetSkipBlock(nn.Module):
    def __init__(self, outer, inner, cin=None, sub=None, outermost=False, innermost=False, dropout=False, cout=None):
        super().__init__()
        self.outermost = outermost
        cin = cin or outer
        down = [nn.Conv2d(cin, inner, 4, 2, 1, bias=False)]
        if outermost:
            up = [nn.ReLU(True), nn.ConvTranspose2d(inner * 2, cout or outer, 4, 2, 1), nn.Tanh()]
            model = down + [sub] + up
        elif innermost:
            up = [nn.ReLU(True), nn.ConvTranspose2d(inner, outer, 4, 2, 1, bias=False), nn.BatchNorm2d(outer)]
            model = [nn.LeakyReLU(0.2, True)] + down + up
        else:
            up = [nn.ReLU(True), nn.ConvTranspose2d(inner * 2, outer, 4, 2, 1, bias=False), nn.BatchNorm2d(outer)]
            model = [nn.LeakyReLU(0.2, True)] + down + [nn.BatchNorm2d(inner), sub] + up
            if dropout:
                model += [nn.Dropout(0.5)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], 1)


class Sketch2PlanG(nn.Module):
    """U-Net generator; 8 down-samplings (512 -> 2). Input RGB sketch in [-1,1], output 1-ch plan in [-1,1]."""

    def __init__(self, cin=3, cout=1, ngf=48, num_downs=8):
        super().__init__()
        b = UnetSkipBlock(ngf * 8, ngf * 8, innermost=True)
        for _ in range(num_downs - 5):
            b = UnetSkipBlock(ngf * 8, ngf * 8, sub=b, dropout=True)
        b = UnetSkipBlock(ngf * 4, ngf * 8, sub=b)
        b = UnetSkipBlock(ngf * 2, ngf * 4, sub=b)
        b = UnetSkipBlock(ngf, ngf * 2, sub=b)
        self.model = UnetSkipBlock(ngf, ngf, cin=cin, sub=b, outermost=True, cout=cout)

    def forward(self, x):
        return self.model(x)


class PatchD(nn.Module):
    """70x70 PatchGAN discriminator on concat(sketch, plan)."""

    def __init__(self, cin=4, ndf=64, n_layers=3):
        super().__init__()
        seq = [nn.Conv2d(cin, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        m = 1
        for n in range(1, n_layers):
            mp, m = m, min(2 ** n, 8)
            seq += [nn.Conv2d(ndf * mp, ndf * m, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * m), nn.LeakyReLU(0.2, True)]
        mp, m = m, min(2 ** n_layers, 8)
        seq += [nn.Conv2d(ndf * mp, ndf * m, 4, 1, 1, bias=False), nn.BatchNorm2d(ndf * m), nn.LeakyReLU(0.2, True),
                nn.Conv2d(ndf * m, 1, 4, 1, 1)]
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


def init_weights(net, gain=0.02):
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.zeros_(m.bias)


# ===========================================================================
# M3 LayoutFormer
# ===========================================================================
class LayoutVocab:
    """Token layout. Each object is 6 tokens: category, x, y, w, d, angle (each with its own id range)."""
    ROOM_TYPES = ["Kitchen", "LivingRoom", "Bedroom", "Bathroom"]
    GRID = 0.1          # metres per x/y bin
    NXY = 128           # 12.8 m
    SIZE_STEP = 0.05    # metres per w/d bin
    NSZ = 80            # 4 m
    NANG = 4            # 0, 90, 180, 270 degrees

    def __init__(self, categories: list[str]):
        self.categories = list(categories)
        self.PAD, self.BOS, self.EOS = 0, 1, 2
        o = 3
        self.cat0 = o; o += len(self.categories)
        self.x0 = o; o += self.NXY
        self.y0 = o; o += self.NXY
        self.w0 = o; o += self.NSZ
        self.d0 = o; o += self.NSZ
        self.a0 = o; o += self.NANG
        self.size = o
        self.starts = [self.cat0, self.x0, self.y0, self.w0, self.d0, self.a0]
        self.ends = [self.x0, self.y0, self.w0, self.d0, self.a0, self.size]

    def encode_obj(self, cat, x, y, w, d, ang_deg):
        q = lambda v, s, n: int(min(max(round(v / s - 0.5), 0), n - 1))
        a = int(round((ang_deg % 360) / 90)) % 4
        return [self.cat0 + self.categories.index(cat), self.x0 + q(x, self.GRID, self.NXY), self.y0 + q(y, self.GRID, self.NXY),
                self.w0 + q(w, self.SIZE_STEP, self.NSZ), self.d0 + q(d, self.SIZE_STEP, self.NSZ), self.a0 + a]

    def decode_obj(self, toks):
        c, x, y, w, d, a = toks
        return {"category": self.categories[c - self.cat0], "x": (x - self.x0 + 0.5) * self.GRID,
                "y": (y - self.y0 + 0.5) * self.GRID, "w": (w - self.w0 + 0.5) * self.SIZE_STEP,
                "d": (d - self.d0 + 0.5) * self.SIZE_STEP, "angle": (a - self.a0) * 90.0}


class RoomEncoder(nn.Module):
    """CNN over a 64x64 room raster (floor mask, doors, windows) -> 64 memory tokens + room-type token."""

    def __init__(self, d_model, n_room_types=4, cin=3):
        super().__init__()
        c = 64
        self.cnn = nn.Sequential(
            nn.Conv2d(cin, c, 3, 1, 1), nn.GELU(),
            nn.Conv2d(c, c, 4, 2, 1), nn.GroupNorm(8, c), nn.GELU(),            # 32
            nn.Conv2d(c, 2 * c, 4, 2, 1), nn.GroupNorm(8, 2 * c), nn.GELU(),    # 16
            nn.Conv2d(2 * c, 4 * c, 4, 2, 1), nn.GroupNorm(8, 4 * c), nn.GELU(),  # 8
            nn.Conv2d(4 * c, d_model, 1))
        self.pos = nn.Parameter(torch.zeros(1, 64, d_model))
        self.rtype = nn.Embedding(n_room_types, d_model)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, raster, rtype):
        f = self.cnn(raster).flatten(2).transpose(1, 2) + self.pos  # (B,64,D)
        return torch.cat([self.rtype(rtype)[:, None], f], 1)


class LayoutFormer(nn.Module):
    def __init__(self, vocab_size, d_model=384, n_layers=8, n_heads=8, max_len=128, dropout=0.1):
        super().__init__()
        self.enc = RoomEncoder(d_model)
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.slot = nn.Embedding(6, d_model)  # which attribute a position predicts/encodes
        layer = nn.TransformerDecoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.dec = nn.TransformerDecoder(layer, n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def forward(self, tokens, raster, rtype, mem=None):
        B, T = tokens.shape
        if mem is None:
            mem = self.enc(raster, rtype)
        pos = torch.arange(T, device=tokens.device)
        slot = (pos - 1).clamp(min=0) % 6  # token t (t>=1) is attribute (t-1)%6 of an object
        h = self.tok(tokens) + self.pos(pos)[None] + self.slot(slot)[None]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), 1)
        pad = tokens == 0
        h = self.dec(h, mem, tgt_mask=mask, tgt_key_padding_mask=pad)
        return self.out(self.ln(h))

    @torch.no_grad()
    def sample(self, vocab: LayoutVocab, raster, rtype, max_objs=16, temperature=1.0, top_p=0.9,
               constraint=None, generator=None):
        """Autoregressive sampling of one layout (batch of 1). `constraint(partial_obj_tokens)` may return a
        boolean mask over vocab entries that are allowed for the next token (used for rule constraints)."""
        dev = raster.device
        toks = [vocab.BOS]
        objs = []
        for _ in range(max_objs * 6 + 1):
            if len(toks) >= self.max_len:
                break
            logits = self.forward(torch.tensor([toks], device=dev), raster, rtype)[0, -1] / max(temperature, 1e-4)
            slot = (len(toks) - 1) % 6
            allowed = torch.zeros_like(logits, dtype=torch.bool)
            allowed[vocab.starts[slot]:vocab.ends[slot]] = True
            if slot == 0:
                allowed[vocab.EOS] = True
            if constraint is not None:
                extra = constraint(toks[1 + 6 * len(objs):], slot)
                if extra is not None:
                    allowed &= extra.to(dev)
            logits = logits.masked_fill(~allowed, float("-inf"))
            probs = F.softmax(logits, -1)
            sp, si = probs.sort(descending=True)
            keep = sp.cumsum(0) - sp < top_p
            sp = sp * keep
            nxt = si[torch.multinomial(sp / sp.sum(), 1, generator=generator)].item()
            if nxt == vocab.EOS:
                break
            toks.append(nxt)
            if slot == 5:
                objs.append(vocab.decode_obj(toks[-6:]))
        return objs
