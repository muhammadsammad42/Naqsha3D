"""High-resolution (768 px) M2: warm-started training plus evaluation at 512 px for comparability."""
import json, os
import cv2, numpy as np, torch
import torch.nn.functional as F
from . import train_m2
from .data import read_jsonl
from .metrics import SegMeter
from .models import PlanParser


def run(d768, d512, init, out="/kaggle/working/m2hr", epochs=16, budget_h=5.3):
    train_m2.main(["--data", d768, "--out", out, "--size", "768", "--init", init, "--epochs", str(epochs), "--bs", "8",
                   "--lr", "3e-4", "--warmup", "0.1", "--workers", "4", "--time_budget_h", str(budget_h)])

    # ---- comparable evaluation: 768 px prediction resized to the 512 px ground truth used for the 0.787 baseline
    dev = torch.device("cuda")
    m = PlanParser().to(dev).eval(); m.load_state_dict(torch.load(f"{out}/m2_planparser.pt", map_location=dev))
    recs512 = {r["id"]: r for r in read_jsonl(os.path.join(d512, "test.jsonl"))}
    meter = SegMeter()
    for r in read_jsonl(os.path.join(d768, "test.jsonl")):
        r5 = recs512.get(r["id"])
        if r5 is None:
            continue
        img = cv2.cvtColor(cv2.imread(os.path.join(d768, "test", f"{r['i']:04d}_img.jpg")), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(dev) / 255.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o1 = m(x); o2 = m(torch.flip(x, [3]))
        room = o1["room"].float().softmax(1) + torch.flip(o2["room"].float(), [3]).softmax(1)
        icon = o1["icon"].float().softmax(1) + torch.flip(o2["icon"].float(), [3]).softmax(1)
        room = F.interpolate(room, size=512, mode="bilinear").argmax(1)[0].byte().cpu().numpy()
        icon = F.interpolate(icon, size=512, mode="bilinear").argmax(1)[0].byte().cpu().numpy()
        b = os.path.join(d512, "test", f"{r5['i']:04d}_")
        meter.update(room, cv2.imread(b + "room.png", 0), icon, cv2.imread(b + "icon.png", 0))
    res = meter.summary()
    print("TEST img @512-comparable", json.dumps({k: v for k, v in res.items() if k != "class_iou"}), flush=True)
    json.dump(res, open(f"{out}/m2hr_test_at512.json", "w"), indent=1)
