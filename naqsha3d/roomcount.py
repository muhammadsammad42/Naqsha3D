"""Room-count improvement: recall-oriented wall fine-tuning + vectoriser settings tuned on the validation split.

1. M1 outputs for train/val/test sketches.
2. Fine-tune M2-m1 (already adapted to M1 output) with a wall-recall loss: class-weighted CE (wall x3) + Tversky
   loss on the wall class (beta=0.7 penalises missed wall pixels more than extra ones).
3. Grid-search wall-probability threshold / door-gap / minimum room size on VAL (hybrid pipeline), then report the
   chosen setting and the default setting once on TEST.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .data import read_jsonl
from .evaluate import gt_room_count, pred_room_count
from .finetune import finetune, make_m1_outputs
from .metrics import SegMeter
from .models import PlanParser, Sketch2PlanG
from .train_m2 import m2_loss
from .vectorize import vectorize


def recall_loss(out, room, icon, hm):
    base, parts = m2_loss(out, room, icon, hm)
    w = torch.ones(12, device=room.device); w[2] = 3.0
    ce = F.cross_entropy(out["room"].float(), room, weight=w)
    p = out["room"].float().softmax(1)[:, 2]; t = (room == 2).float()
    tp = (p * t).sum(); fp = (p * (1 - t)).sum(); fn = ((1 - p) * t).sum()
    tversky = 1 - (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)
    return base + ce + tversky, parts


@torch.no_grad()
def probs(model, img, dev):
    x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(dev) / 255.0
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        o1 = model(x); o2 = model(torch.flip(x, [3]))
    room = (o1["room"].float().softmax(1) + torch.flip(o2["room"].float(), [3]).softmax(1)) / 2
    icon = (o1["icon"].float().softmax(1) + torch.flip(o2["icon"].float(), [3]).softmax(1)) / 2
    return room[0].cpu().numpy(), icon[0].argmax(0).byte().cpu().numpy()


def predict_split(data, m1_root, split, m_m1, m_sk, dev, limit=0):
    """Hybrid predictions: wall probability from the M1 branch, room classes from the sketch branch."""
    out = []
    recs = read_jsonl(os.path.join(data, f"{split}.jsonl"))
    if limit:
        recs = recs[:limit]
    for r in recs:
        b = os.path.join(data, split, f"{r['i']:04d}_")
        sk = cv2.cvtColor(cv2.imread(b + "sk0.jpg"), cv2.COLOR_BGR2RGB)
        m1 = cv2.cvtColor(cv2.imread(os.path.join(m1_root, split, f"{r['i']:04d}_m1_0.png"), 0), cv2.COLOR_GRAY2RGB)
        p1, i1 = probs(m_m1, m1, dev); ps, isk = probs(m_sk, sk, dev)
        room = ps.argmax(0).astype(np.uint8); room[room == 2] = 0
        wall = p1[2].astype(np.float16)
        room[wall > 0.5] = 2
        icon = np.where(i1 > 0, i1, isk).astype(np.uint8)
        out.append({"room": room, "icon": icon, "wall": wall, "n_gt": gt_room_count(r["ann"]),
                    "gt_room": cv2.imread(b + "room.png", 0), "gt_icon": cv2.imread(b + "icon.png", 0)})
    return out


def _count(args):
    item, thr, gap, min_px = args
    g = vectorize(item["room"], item["icon"], wall_prob=item["wall"].astype(np.float32), wall_thr=thr,
                  door_gap=gap, min_room_px=min_px)
    return pred_room_count(g), item["n_gt"]


def score(items, thr, gap, min_px, pool):
    a = np.array(pool.map(_count, [(it, thr, gap, min_px) for it in items], chunksize=8))
    return {"exact": float(np.mean(a[:, 0] == a[:, 1])), "within1": float(np.mean(np.abs(a[:, 0] - a[:, 1]) <= 1)),
            "mae": float(np.mean(np.abs(a[:, 0] - a[:, 1]))), "mean_pred": float(a[:, 0].mean()), "mean_gt": float(a[:, 1].mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("data", "m1", "m2_m1", "m2_sk", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    m1_root = "/kaggle/tmp/m1out"
    G = Sketch2PlanG().to(dev).eval(); G.load_state_dict(torch.load(a.m1, map_location=dev))
    make_m1_outputs(G, a.data, m1_root, dev)
    del G; torch.cuda.empty_cache()

    recall_path = os.path.join(a.out, "m2_planparser_ft_m1_recall.pt")
    import naqsha3d.finetune as FT
    FT.m2_loss = recall_loss  # finetune() uses the module-level loss
    hist = finetune(a.m2_m1, a.data, m1_root, {"img": 0.25, "clean": 0.25, "m1": 0.5}, recall_path, dev, a.epochs, lr=1e-4)
    json.dump(hist, open(os.path.join(a.out, "recall_ft_history.json"), "w"), indent=1)

    def load(p):
        m = PlanParser().to(dev).eval(); m.load_state_dict(torch.load(p, map_location=dev)); return m
    m_sk = load(a.m2_sk)
    grid = list(itertools.product([0.5, 0.4, 0.3, 0.2], [None, 28.0, 48.0], [60, 120]))
    results = {"grid": {}, "test": {}}
    with Pool(4) as pool:
        for name, path in (("ft_m1", a.m2_m1), ("ft_m1_recall", recall_path)):
            mm = load(path)
            val = predict_split(a.data, m1_root, "val", mm, m_sk, dev, limit=250)
            for thr, gap, mp in grid:
                key = f"{name}|thr={thr}|gap={gap}|min={mp}"
                results["grid"][key] = score(val, thr, gap, mp, pool)
                print("VAL", key, json.dumps(results["grid"][key]), flush=True)
            del val
        best = max(results["grid"], key=lambda k: (results["grid"][k]["exact"], results["grid"][k]["within1"]))
        results["best_on_val"] = best
        print("BEST", best, flush=True)
        name, thr, gap, mp = best.split("|")
        thr = float(thr.split("=")[1]); gap = None if gap.endswith("None") else float(gap.split("=")[1]); mp = int(mp.split("=")[1])
        for label, (mname, t_, g_, m_) in {"default (ft_m1, thr .5, auto gap, 60)": ("ft_m1", 0.5, None, 60),
                                            "best_on_val": (name, thr, gap, mp)}.items():
            mm = load(a.m2_m1 if mname == "ft_m1" else recall_path)
            test = predict_split(a.data, m1_root, "test", mm, m_sk, dev)
            sc = score(test, t_, g_, m_, pool)
            seg = SegMeter()
            for it in test:
                rl = it["room"].copy(); rl[rl == 2] = 0; rl[it["wall"].astype(np.float32) > t_] = 2
                seg.update(rl, it["gt_room"], it["icon"], it["gt_icon"])
            s = seg.summary()
            sc.update({k: s[k] for k in ("wall_iou", "room_miou", "door_f1", "window_f1")})
            results["test"][label] = sc
            print("TEST", label, json.dumps(sc), flush=True)
            del test
    json.dump(results, open(os.path.join(a.out, "roomcount_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
