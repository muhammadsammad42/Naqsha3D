"""Train M3 LayoutFormer on ProcTHOR-10K furnished rooms and evaluate generated layouts.

Metrics: collision rate, out-of-room rate, per-room-type category KL divergence, FID of top-down renders,
for (a) real test layouts, (b) unconstrained samples and (c) samples with rule constraints.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .furnish import sample_layout
from .layout import augment_room, layout_stats, render_topdown, room_raster
from .models import LayoutFormer, LayoutVocab, n_params

MAX_OBJS = 20
MAX_LEN = 1 + 6 * MAX_OBJS + 1 + 6  # 128


class RoomSet(Dataset):
    def __init__(self, rooms, vocab, augment):
        self.rooms, self.vocab, self.augment = rooms, vocab, augment
        self.rng = random.Random()

    def __len__(self):
        return len(self.rooms)

    def __getitem__(self, i):
        r = self.rooms[i]
        if self.augment:
            r = augment_room(r, self.rng)
        objs = sorted(r["objects"], key=lambda o: -(o["w"] * o["d"]) + (self.rng.random() * 1e-3 if self.augment else 0))[:MAX_OBJS]
        v = self.vocab
        toks = [v.BOS]
        for o in objs:
            toks += v.encode_obj(o["category"], o["x"], o["y"], o["w"], o["d"], o["angle"])
        toks.append(v.EOS)
        t = torch.zeros(MAX_LEN, dtype=torch.long)
        t[:len(toks)] = torch.tensor(toks)
        ras = torch.from_numpy(room_raster(r["poly"], r["doors"], r["windows"]))
        return t, ras, v.ROOM_TYPES.index(r["type"])


def load_procthor():
    import prior
    from procthor_db import asset_db  # provided by the job script (reads the json bundled in the procthor package)
    from .layout import extract_procthor
    ds = prior.load_dataset("procthor-10k")
    out = {}
    for split in ("train", "val", "test"):
        houses = [ds[split][i] for i in range(len(ds[split]))]
        out[split] = extract_procthor(houses, asset_db)
        print(split, "rooms", len(out[split]), flush=True)
    return out


def kl(p: Counter, q: Counter, cats, eps=1e-3):
    P = np.array([p.get(c, 0) for c in cats], float) + eps; Q = np.array([q.get(c, 0) for c in cats], float) + eps
    P /= P.sum(); Q /= Q.sum()
    return float(np.sum(P * np.log(P / Q)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min_count", type=int, default=150)
    ap.add_argument("--n_eval", type=int, default=600)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_procthor()
    cnt = Counter(o["category"] for r in data["train"] for o in r["objects"])
    cats = sorted([c for c, n in cnt.items() if n >= a.min_count], key=lambda c: -cnt[c])
    print("categories", len(cats), [(c, cnt[c]) for c in cats], flush=True)
    vocab = LayoutVocab(cats)

    def clean(rooms):
        keep = []
        for r in rooms:
            if r["type"] not in vocab.ROOM_TYPES:
                continue
            ext = np.ptp(np.asarray(r["poly"]), 0)
            if ext.max() > 12.6:
                continue
            r = {**r, "objects": [o for o in r["objects"] if o["category"] in cats]}
            keep.append(r)
        return keep
    for s in data:
        data[s] = clean(data[s])
        print(s, "usable rooms", len(data[s]), Counter(r["type"] for r in data[s]), flush=True)

    # orientation convention check: which local side of a bed faces the nearest wall (headboard)?
    from shapely.geometry import Point, Polygon
    side = Counter()
    for r in data["train"][:3000]:
        P = Polygon(r["poly"]).exterior
        for o in r["objects"]:
            if o["category"] == "Bed":
                aa = math.radians(o["angle"]); uz = np.array([math.sin(aa), math.cos(aa)])
                c = np.array([o["x"], o["y"]])
                dp = P.distance(Point(*(c + uz * o["d"] / 2))); dm = P.distance(Point(*(c - uz * o["d"] / 2)))
                side["front(+z) near wall" if dp < dm else "back(-z) near wall"] += 1
    print("bed orientation:", dict(side), flush=True)

    tr = DataLoader(RoomSet(data["train"], vocab, True), a.bs, shuffle=True, num_workers=4, drop_last=True,
                    persistent_workers=True)
    va = DataLoader(RoomSet(data["val"], vocab, False), a.bs, num_workers=2)
    cfg = dict(d_model=384, n_layers=8, n_heads=8, max_len=MAX_LEN, dropout=0.1)
    model = LayoutFormer(vocab.size, **cfg).to(dev)
    print(f"M3 LayoutFormer params {n_params(model):.1f}M, vocab {vocab.size}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tr), pct_start=0.05)
    best = 1e9; hist = []; t0 = time.time()

    def batch_loss(t, ras, rt):
        t, ras, rt = t.to(dev), ras.to(dev), rt.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16 if False else torch.float16, enabled=dev.type == "cuda"):
            logits = model(t[:, :-1], ras, rt)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), t[:, 1:].reshape(-1), ignore_index=0)

    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    for ep in range(a.epochs):
        model.train(); tl = []
        for t, ras, rt in tr:
            loss = batch_loss(t, ras, rt)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tl.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([batch_loss(*b).item() for b in va]))
        rec = {"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": vl, "min": (time.time() - t0) / 60}
        hist.append(rec); print(json.dumps(rec), flush=True)
        if vl < best:
            best = vl
            torch.save({"state_dict": model.state_dict(), "categories": cats, "config": cfg},
                       os.path.join(a.out, "m3_layoutformer.pt"))
    json.dump(hist, open(os.path.join(a.out, "m3_history.json"), "w"), indent=1)

    # ---------------- evaluation ----------------
    ck = torch.load(os.path.join(a.out, "m3_layoutformer.pt"), map_location=dev, weights_only=False)
    model.load_state_dict(ck["state_dict"]); model.eval()
    rng = random.Random(0)
    test = [r for r in data["test"] if r["objects"]]
    rng.shuffle(test); test = test[: a.n_eval]
    results = {}
    real_imgs, gen_imgs = {"real": [], "free": [], "constrained": []}, None
    cat_counts = {k: defaultdict(Counter) for k in ("real", "free", "constrained")}
    agg = {k: Counter() for k in ("real", "free", "constrained")}
    for i, r in enumerate(test):
        variants = {"real": r["objects"]}
        variants["free"] = sample_layout(model, vocab, r["type"], r["poly"], r["doors"], r["windows"],
                                         constraints=False, seed=i, device=dev)
        variants["constrained"] = sample_layout(model, vocab, r["type"], r["poly"], r["doors"], r["windows"],
                                                constraints=True, seed=i, device=dev)
        for k, objs in variants.items():
            st = layout_stats(r["poly"], objs)
            agg[k].update(st)
            for o in objs:
                cat_counts[k][r["type"]][o["category"]] += 1
            real_imgs[k].append(render_topdown(r["poly"], objs, cats))
        if i % 100 == 0:
            print("eval", i, flush=True)
    for k in agg:
        A = agg[k]
        results[k] = {"objects_per_room": A["n"] / len(test),
                      "out_of_room_rate": A["n_out"] / max(A["n"], 1),
                      "collision_rate_objects": A["n_collide_obj"] / max(A["n"], 1),
                      "colliding_pairs_rate": A["n_collide_pairs"] / max(A["n_pairs"], 1)}
        if k != "real":
            results[k]["category_kl"] = {rt: kl(cat_counts["real"][rt], cat_counts[k][rt], cats) for rt in vocab.ROOM_TYPES}
            results[k]["category_kl_mean"] = float(np.mean(list(results[k]["category_kl"].values())))
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        def fid(x, y):
            f = FrechetInceptionDistance(feature=2048).to(dev)
            for arr, real in ((x, True), (y, False)):
                for j in range(0, len(arr), 50):
                    b = torch.from_numpy(np.stack(arr[j:j + 50])).permute(0, 3, 1, 2)
                    f.update(F.interpolate(b.float(), size=299, mode="bilinear").byte().to(dev), real=real)
            return float(f.compute())
        # real-vs-real reference: split the real set into halves
        h = len(real_imgs["real"]) // 2
        results["fid_real_half_vs_half"] = fid(real_imgs["real"][:h], real_imgs["real"][h:])
        results["free"]["fid"] = fid(real_imgs["real"], real_imgs["free"])
        results["constrained"]["fid"] = fid(real_imgs["real"], real_imgs["constrained"])
    except Exception as e:
        print("FID failed", e)
    results["n_eval_rooms"] = len(test)
    print("TEST", json.dumps(results, indent=1), flush=True)
    json.dump(results, open(os.path.join(a.out, "m3_test_metrics.json"), "w"), indent=1)
    import cv2
    grid = []
    for i in range(0, min(24, len(test)), 4):
        grid.append(np.concatenate([real_imgs[k][i] for k in ("real", "free", "constrained")], 1))
    cv2.imwrite(os.path.join(a.out, "m3_samples.png"), cv2.cvtColor(np.concatenate(grid, 0), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
