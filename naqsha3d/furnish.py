"""Constrained sampling of furniture layouts with M3 LayoutFormer.

Rule constraints (proposal, risk management): an object whose footprint leaves the room, collides with an
already placed object or blocks a door is rejected and re-sampled (up to `tries` times per slot).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .layout import footprint, room_raster
from .models import LayoutFormer, LayoutVocab


def _valid(obj, placed, room_poly, door_zones, overlap_thr=0.1, outside_thr=0.05):
    from shapely.geometry import Polygon
    f = Polygon(footprint(obj))
    if f.area <= 0:
        return False
    if f.difference(room_poly).area / f.area > outside_thr:
        return False
    for z in door_zones:
        if f.intersection(z).area > 0.02:
            return False
    for p in placed:
        if f.intersection(p).area / max(min(f.area, p.area), 1e-6) > overlap_thr:
            return False
    return True


@torch.no_grad()
def sample_layout(model: LayoutFormer, vocab: LayoutVocab, room_type: str, poly, doors=(), windows=(),
                  constraints=True, max_objs=16, temperature=0.9, top_p=0.9, tries=6, seed=None, device="cpu"):
    """poly/doors/windows are in room-local metres (min corner at 0,0). Returns a list of objects."""
    from shapely.geometry import LineString, Polygon
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(int(seed))
    raster = torch.from_numpy(room_raster(poly, doors, windows))[None].to(device)
    rt = torch.tensor([vocab.ROOM_TYPES.index(room_type)], device=device)
    room_P = Polygon(poly).buffer(0.01)
    door_zones = [LineString([a, b]).buffer(0.45) for a, b in doors] if constraints else []
    mem = model.enc(raster, rt)  # room encoding is computed once, not per token
    toks = [vocab.BOS]
    objs, placed = [], []
    fails = 0
    while len(objs) < max_objs and len(toks) + 6 < model.max_len:
        cand = list(toks)
        ended = False
        for slot in range(6):
            logits = model(torch.tensor([cand], device=device), raster, rt, mem=mem)[0, -1].float().cpu() / max(temperature, 1e-4)
            allowed = torch.zeros_like(logits, dtype=torch.bool)
            allowed[vocab.starts[slot]:vocab.ends[slot]] = True
            if slot == 0:
                allowed[vocab.EOS] = True
            logits = logits.masked_fill(~allowed, float("-inf"))
            probs = F.softmax(logits, -1)
            sp, si = probs.sort(descending=True)
            keep = (sp.cumsum(0) - sp) < top_p
            sp = sp * keep
            nxt = si[torch.multinomial(sp / sp.sum(), 1, generator=g)].item()
            if nxt == vocab.EOS:
                ended = True
                break
            cand.append(nxt)
        if ended:
            break
        obj = vocab.decode_obj(cand[-6:])
        if not constraints or _valid(obj, placed, room_P, door_zones):
            toks = cand; objs.append(obj); placed.append(Polygon(footprint(obj))); fails = 0
        else:
            fails += 1
            if fails >= tries:
                break
    return objs


def load_layoutformer(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    vocab = LayoutVocab(ck["categories"])
    model = LayoutFormer(vocab.size, **ck.get("config", {}))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, vocab
