"""Train M2 PlanParser (multi-task U-Net) on CubiCasa5K.

Losses: CE + soft-Dice for rooms/walls (12 classes) and openings (3 classes), weighted MSE on junction heatmaps.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import PlanDataset
from .metrics import SegMeter
from .models import PlanParser, n_params


def dice_loss(logits, target, n, ignore_bg=True):
    p = logits.float().softmax(1)
    oh = F.one_hot(target, n).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (p * oh).sum(dims); den = p.sum(dims) + oh.sum(dims)
    d = 1 - (2 * inter + 1) / (den + 1)
    present = oh.sum(dims) > 0
    if ignore_bg:
        present[0] = False
    return d[present].mean() if present.any() else d.mean() * 0


def m2_loss(out, room, icon, hm):
    l_room = F.cross_entropy(out["room"].float(), room) + dice_loss(out["room"], room, 12)
    w = torch.tensor([1.0, 4.0, 4.0], device=room.device)
    l_icon = F.cross_entropy(out["icon"].float(), icon, weight=w) + dice_loss(out["icon"], icon, 3)
    pj = torch.sigmoid(out["junction"].float())
    l_j = ((pj - hm) ** 2 * (1 + 30 * hm)).mean()
    return l_room + l_icon + 10 * l_j, (l_room.item(), l_icon.item(), l_j.item())


@torch.no_grad()
def evaluate(model, loader, dev, max_batches=None):
    model.eval()
    meter = SegMeter()
    for b, (x, room, icon, _) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(x.to(dev, non_blocking=True))
        rp = out["room"].argmax(1).cpu().numpy(); ip = out["icon"].argmax(1).cpu().numpy()
        for i in range(len(rp)):
            meter.update(rp[i], room[i].numpy(), ip[i], icon[i].numpy())
    model.train()
    return meter.summary()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", default="mix")
    ap.add_argument("--time_budget_h", type=float, default=8.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--init", default="", help="warm-start from this checkpoint")
    ap.add_argument("--warmup", type=float, default=0.05)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    tr = PlanDataset(a.data, "train", mode=a.mode, augment=True, size=a.size)
    va = PlanDataset(a.data, "val", mode="img", augment=False, size=a.size)
    if a.limit:
        tr.recs = tr.recs[: a.limit]; va.recs = va.recs[: max(2, a.limit // 4)]
    dl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0)
    dv = DataLoader(va, a.bs, shuffle=False, num_workers=a.workers)

    model = PlanParser(pretrained=not a.init).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
        print("warm start from", a.init, flush=True)
    print(f"M2 PlanParser params: {n_params(model):.1f}M", flush=True)
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=a.warmup)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    best, hist, t0 = -1, [], time.time()
    for ep in range(a.epochs):
        tl = np.zeros(4); n = 0
        for x, room, icon, hm in dl:
            x, room, icon, hm = (t.to(dev, non_blocking=True) for t in (x, room, icon, hm))
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                out = net(x)
            loss, parts = m2_loss(out, room, icon, hm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tl += [loss.item(), *parts]; n += 1
        m = evaluate(model, dv, dev)
        score = m["wall_iou"] + m["room_miou"]
        rec = {"epoch": ep, "loss": (tl / max(n, 1)).round(4).tolist(), "val": {k: v for k, v in m.items() if k != "class_iou"},
               "elapsed_min": (time.time() - t0) / 60}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), os.path.join(a.out, "m2_planparser.pt"))
        json.dump(hist, open(os.path.join(a.out, "m2_history.json"), "w"), indent=1)
        if (time.time() - t0) / 3600 > a.time_budget_h:
            print("time budget reached", flush=True)
            break

    # ---------------- final test evaluation in the three input domains ----------------
    model.load_state_dict(torch.load(os.path.join(a.out, "m2_planparser.pt"), map_location=dev))
    res = {}
    for mode in ("img", "clean", "sketch"):
        if mode == "sketch" and not os.path.exists(os.path.join(a.data, "test", "0000_sk0.jpg")):
            continue
        te = PlanDataset(a.data, "test", mode=mode, augment=False, size=a.size)
        if a.limit:
            te.recs = te.recs[: max(2, a.limit // 4)]
        res[mode] = evaluate(model, DataLoader(te, a.bs, num_workers=a.workers), dev)
        print("TEST", mode, json.dumps({k: v for k, v in res[mode].items() if k != "class_iou"}), flush=True)
    json.dump(res, open(os.path.join(a.out, "m2_test_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
