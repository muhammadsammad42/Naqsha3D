"""Pipeline fine-tuning of M2 and the fair version of the M1 ablation.

1. Run M1 on the training / test sketches (2 variants per training plan).
2. Fine-tune two copies of the trained M2 with an identical budget:
     M2-sk : on {CubiCasa image, clean render, raw sketch}      -> pipeline "sketch -> M2-sk"
     M2-m1 : on {CubiCasa image, clean render, M1(sketch)}      -> pipeline "sketch -> M1 -> M2-m1"
3. Evaluate both pipelines end to end on the fixed test sketches (pixel metrics + room counts).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import PlanDataset, read_jsonl
from .evaluate import gt_room_count, m1_predict, m2_predict, pred_room_count
from .metrics import SegMeter
from .models import PlanParser, Sketch2PlanG
from .train_m2 import evaluate as eval_m2
from .train_m2 import m2_loss
from .vectorize import vectorize


class MixDataset(PlanDataset):
    def __init__(self, root, split, probs, m1_root=None, n_var=2, augment=True):
        super().__init__(root, split, mode="mix", augment=augment)
        self.probs, self.m1_root, self.n_var = probs, m1_root, n_var

    def load_input(self, r, mode, rng):
        k = int(rng.integers(0, self.n_var)) if self.augment else 0
        if mode == "m1":
            g = cv2.imread(os.path.join(self.m1_root, self.split, f"{r['i']:04d}_m1_{k}.png"), 0)
            return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        if mode == "sketch":
            return cv2.cvtColor(cv2.imread(self.path(r, f"sk{k}.jpg")), cv2.COLOR_BGR2RGB)
        return super().load_input(r, mode, rng)

    def __getitem__(self, idx):
        rng = np.random.default_rng()
        modes, p = zip(*self.probs.items())
        self.mode = str(rng.choice(modes, p=np.asarray(p) / sum(p)))
        return super().__getitem__(idx)


@torch.no_grad()
def make_m1_outputs(G, data, out, dev, n_var=2):
    for split, nv in (("train", n_var), ("val", 1), ("test", 1)):
        os.makedirs(os.path.join(out, split), exist_ok=True)
        recs = read_jsonl(os.path.join(data, f"{split}.jsonl"))
        for r in recs:
            for k in range(nv):
                sk = cv2.cvtColor(cv2.imread(os.path.join(data, split, f"{r['i']:04d}_sk{k}.jpg")), cv2.COLOR_BGR2RGB)
                cv2.imwrite(os.path.join(out, split, f"{r['i']:04d}_m1_{k}.png"), m1_predict(G, sk, dev))
        print("M1 outputs", split, len(recs), flush=True)


def finetune(m2_path, data, m1_root, probs, out_path, dev, epochs=10, lr=2e-4, bs=16):
    model = PlanParser().to(dev); model.load_state_dict(torch.load(m2_path, map_location=dev))
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    dl = DataLoader(MixDataset(data, "train", probs, m1_root), bs, shuffle=True, num_workers=4, drop_last=True,
                    persistent_workers=True, pin_memory=True)
    val_mode = "m1" if "m1" in probs else "sketch"
    va = MixDataset(data, "val", {val_mode: 1.0}, m1_root, augment=False)
    dv = DataLoader(va, bs, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    scaler = torch.amp.GradScaler()
    best = -1; hist = []
    for ep in range(epochs):
        t0 = time.time()
        for x, room, icon, hm in dl:
            x, room, icon, hm = (t.to(dev, non_blocking=True) for t in (x, room, icon, hm))
            with torch.autocast("cuda", dtype=torch.float16):
                o = net(x)
            loss, _ = m2_loss(o, room, icon, hm)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        m = eval_m2(model, dv, dev)
        rec = {"epoch": ep, "val_" + val_mode: {k: v for k, v in m.items() if k != "class_iou"}, "sec": time.time() - t0}
        hist.append(rec); print(os.path.basename(out_path), json.dumps(rec), flush=True)
        if m["wall_iou"] + m["room_miou"] > best:
            best = m["wall_iou"] + m["room_miou"]; torch.save(model.state_dict(), out_path)
    return hist


def eval_pipelines(data, m1_root, m2_sk, m2_m1, dev, out):
    A = PlanParser().to(dev).eval(); A.load_state_dict(torch.load(m2_sk, map_location=dev))
    B = PlanParser().to(dev).eval(); B.load_state_dict(torch.load(m2_m1, map_location=dev))
    meters = {"sketch->M2ft": SegMeter(), "sketch->M1->M2ft": SegMeter()}
    rc = {k: [] for k in meters}
    for r in read_jsonl(os.path.join(data, "test.jsonl")):
        b = os.path.join(data, "test", f"{r['i']:04d}_")
        gt, gi = cv2.imread(b + "room.png", 0), cv2.imread(b + "icon.png", 0)
        sk = cv2.cvtColor(cv2.imread(b + "sk0.jpg"), cv2.COLOR_BGR2RGB)
        m1 = cv2.cvtColor(cv2.imread(os.path.join(m1_root, "test", f"{r['i']:04d}_m1_0.png"), 0), cv2.COLOR_GRAY2RGB)
        n = gt_room_count(r["ann"])
        for k, model, x in (("sketch->M2ft", A, sk), ("sketch->M1->M2ft", B, m1)):
            rp, ip = m2_predict(model, x, dev); meters[k].update(rp, gt, ip, gi)
            rc[k].append((pred_room_count(vectorize(rp, ip)), n))
    res = {}
    for k, m in meters.items():
        res[k] = m.summary(); a = np.array(rc[k])
        res[k].update(room_count_exact=float(np.mean(a[:, 0] == a[:, 1])),
                      room_count_within1=float(np.mean(np.abs(a[:, 0] - a[:, 1]) <= 1)),
                      room_count_mae=float(np.mean(np.abs(a[:, 0] - a[:, 1]))))
    print("PIPELINES", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "class_iou"} for k, v in res.items()}, indent=1), flush=True)
    json.dump(res, open(os.path.join(out, "finetune_ablation.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--m1", required=True); ap.add_argument("--m2", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    G = Sketch2PlanG().to(dev).eval(); G.load_state_dict(torch.load(a.m1, map_location=dev))
    m1_root = "/kaggle/tmp/m1out"
    make_m1_outputs(G, a.data, m1_root, dev)
    del G; torch.cuda.empty_cache()
    h1 = finetune(a.m2, a.data, m1_root, {"img": 0.25, "clean": 0.25, "m1": 0.5}, os.path.join(a.out, "m2_planparser_ft_m1.pt"), dev, a.epochs)
    h2 = finetune(a.m2, a.data, m1_root, {"img": 0.25, "clean": 0.25, "sketch": 0.5}, os.path.join(a.out, "m2_planparser_ft_sketch.pt"), dev, a.epochs)
    json.dump({"ft_m1": h1, "ft_sketch": h2}, open(os.path.join(a.out, "finetune_history.json"), "w"), indent=1)
    eval_pipelines(a.data, m1_root, os.path.join(a.out, "m2_planparser_ft_sketch.pt"), os.path.join(a.out, "m2_planparser_ft_m1.pt"), dev, a.out)


if __name__ == "__main__":
    main()
