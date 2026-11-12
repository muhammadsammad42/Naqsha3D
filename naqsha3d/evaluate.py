"""End-to-end evaluation on the CubiCasa5K test split.

* Ablation (proposal's key design experiment): M2 on raw synthetic sketches vs. M2 on M1-cleaned sketches.
* Reference: M2 on original CubiCasa rasters and on clean renders.
* End to end: room-count accuracy after vectorisation, sketch-to-plan-graph time.
Optionally evaluates a folder of real sketches paired with CubiCasa ids (--real_dir with pairs.csv).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch

from .data import read_jsonl
from .metrics import SegMeter
from .models import PlanParser, Sketch2PlanG
from .vectorize import vectorize

MIN_ROOM_PX = 60


def gt_room_count(ann):
    n = 0
    for r in ann["rooms"]:
        if r["label"] in (1,):  # outdoor spaces are not counted as rooms
            continue
        if abs(cv2.contourArea(np.float32(r["poly"]))) >= MIN_ROOM_PX:
            n += 1
    return n


def pred_room_count(g):
    return sum(1 for r in g["rooms"] if r["type"] != "outdoor")


@torch.no_grad()
def m2_predict(m2, img_rgb, dev):
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).float()[None].to(dev) / 255.0
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        o1 = m2(x); o2 = m2(torch.flip(x, [3]))
    room = (o1["room"].float().softmax(1) + torch.flip(o2["room"].float(), [3]).softmax(1))
    icon = (o1["icon"].float().softmax(1) + torch.flip(o2["icon"].float(), [3]).softmax(1))
    return room[0].argmax(0).byte().cpu().numpy(), icon[0].argmax(0).byte().cpu().numpy()


@torch.no_grad()
def m1_predict(m1, sk_rgb, dev):
    x = torch.from_numpy(sk_rgb).permute(2, 0, 1).float()[None].to(dev) / 127.5 - 1
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        y = m1(x).float()[0, 0]
    return ((y.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--m1", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1 = Sketch2PlanG().to(dev).eval(); m1.load_state_dict(torch.load(a.m1, map_location=dev))
    m2 = PlanParser().to(dev).eval(); m2.load_state_dict(torch.load(a.m2, map_location=dev))
    recs = read_jsonl(os.path.join(a.data, "test.jsonl"))
    if a.limit:
        recs = recs[: a.limit]
    meters = {k: SegMeter() for k in ("img", "clean", "sketch_direct", "sketch_m1")}
    rc = {k: [] for k in ("img", "sketch_direct", "sketch_m1")}
    times = []
    vis = []
    for j, r in enumerate(recs):
        base = os.path.join(a.data, "test", f"{r['i']:04d}_")
        room_gt = cv2.imread(base + "room.png", 0); icon_gt = cv2.imread(base + "icon.png", 0)
        img = cv2.cvtColor(cv2.imread(base + "img.jpg"), cv2.COLOR_BGR2RGB)
        clean = cv2.cvtColor(cv2.imread(base + "clean.png", 0), cv2.COLOR_GRAY2RGB)
        sk = cv2.cvtColor(cv2.imread(base + "sk0.jpg"), cv2.COLOR_BGR2RGB)
        n_gt = gt_room_count(r["ann"])
        outs = {}
        for k, x in (("img", img), ("clean", clean), ("sketch_direct", sk)):
            rp, ip = m2_predict(m2, x, dev); meters[k].update(rp, room_gt, ip, icon_gt); outs[k] = (rp, ip)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        cl = m1_predict(m1, sk, dev)
        rp, ip = m2_predict(m2, cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB), dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        g = vectorize(rp, ip)
        times.append(time.time() - t0)
        meters["sketch_m1"].update(rp, room_gt, ip, icon_gt)
        rc["sketch_m1"].append((pred_room_count(g), n_gt))
        for k in ("img", "sketch_direct"):
            rc[k].append((pred_room_count(vectorize(*outs[k])), n_gt))
        if j < 12:
            from .pipeline import overlay
            vv = np.full((512, 512, 3), 255, np.uint8)
            for w in g["walls"]:
                cv2.line(vv, tuple(np.int32(w["a"])), tuple(np.int32(w["b"])), (0, 0, 0), max(1, int(round(w["thickness"]))))
            for rr in g["rooms"]:
                c = np.mean(rr["polygon"], 0)
                cv2.putText(vv, rr["type"][:5], (int(c[0]) - 12, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 0, 0), 1)
            vis.append(np.concatenate([sk, cv2.cvtColor(cl, cv2.COLOR_GRAY2RGB), overlay(cl, rp, ip), vv,
                                       overlay(sk, *outs["sketch_direct"])], 1))
        if j % 50 == 0:
            print("eval", j, flush=True)
    res = {k: {kk: vv for kk, vv in m.summary().items()} for k, m in meters.items()}
    for k, v in rc.items():
        arr = np.array(v)
        res[k]["room_count_exact"] = float(np.mean(arr[:, 0] == arr[:, 1]))
        res[k]["room_count_within1"] = float(np.mean(np.abs(arr[:, 0] - arr[:, 1]) <= 1))
        res[k]["room_count_mae"] = float(np.mean(np.abs(arr[:, 0] - arr[:, 1])))
    res["sketch_to_graph_seconds_mean"] = float(np.mean(times[1:] if len(times) > 1 else times))
    res["device"] = str(dev)
    res["n"] = len(recs)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "class_iou"} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1), flush=True)
    json.dump(res, open(os.path.join(a.out, "e2e_metrics.json"), "w"), indent=1)
    if vis:
        cv2.imwrite(os.path.join(a.out, "e2e_samples.jpg"), cv2.cvtColor(np.concatenate(vis[:8], 0), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()
