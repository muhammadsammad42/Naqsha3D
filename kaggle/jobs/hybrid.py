"""Hybrid pipeline evaluation: geometry from sketch->M1->M2ft_m1, room semantics from sketch->M2ft_sketch."""
import glob, json, os
import cv2, numpy as np, torch
from naqsha3d.data import read_jsonl
from naqsha3d.evaluate import gt_room_count, m1_predict, m2_predict, pred_room_count
from naqsha3d.metrics import SegMeter
from naqsha3d.models import PlanParser, Sketch2PlanG
from naqsha3d.vectorize import vectorize

f = lambda pat: sorted(glob.glob(pat, recursive=True))[0]
data = f("/kaggle/input/**/cc512/test.jsonl").rsplit("/", 1)[0]
dev = torch.device("cuda")
G = Sketch2PlanG().to(dev).eval(); G.load_state_dict(torch.load(f("/kaggle/input/**/m1_sketch2plan_G.pt"), map_location=dev))
def load(p):
    m = PlanParser().to(dev).eval(); m.load_state_dict(torch.load(f(p), map_location=dev)); return m
A, B = load("/kaggle/input/**/m2_planparser_ft_sketch.pt"), load("/kaggle/input/**/m2_planparser_ft_m1.pt")


def combine(rm1, im1, rsk, isk, icon_mode):
    room = rsk.copy()
    room[(rsk == 2)] = 0          # walls come from the M1 branch only
    room[rm1 == 2] = 2
    icon = {"m1": im1, "sketch": isk, "union": np.where(im1 > 0, im1, isk)}[icon_mode]
    return room, icon


variants = ["sketch->M2ft", "M1->M2ft", "hybrid_icons_m1", "hybrid_icons_sketch", "hybrid_icons_union"]
M = {k: SegMeter() for k in variants}; RC = {k: [] for k in variants}
for r in read_jsonl(os.path.join(data, "test.jsonl")):
    b = os.path.join(data, "test", f"{r['i']:04d}_")
    gt, gi = cv2.imread(b + "room.png", 0), cv2.imread(b + "icon.png", 0)
    sk = cv2.cvtColor(cv2.imread(b + "sk0.jpg"), cv2.COLOR_BGR2RGB)
    cl = cv2.cvtColor(m1_predict(G, sk, dev), cv2.COLOR_GRAY2RGB)
    rsk, isk = m2_predict(A, sk, dev); rm1, im1 = m2_predict(B, cl, dev)
    outs = {"sketch->M2ft": (rsk, isk), "M1->M2ft": (rm1, im1)}
    for mode in ("m1", "sketch", "union"):
        outs[f"hybrid_icons_{mode}"] = combine(rm1, im1, rsk, isk, mode)
    n = gt_room_count(r["ann"])
    for k, (rp, ip) in outs.items():
        M[k].update(rp, gt, ip, gi); RC[k].append((pred_room_count(vectorize(rp, ip)), n))
res = {}
for k in variants:
    s = M[k].summary(); a = np.array(RC[k])
    s.update(room_count_exact=float(np.mean(a[:, 0] == a[:, 1])), room_count_within1=float(np.mean(np.abs(a[:, 0] - a[:, 1]) <= 1)),
             room_count_mae=float(np.mean(np.abs(a[:, 0] - a[:, 1]))), room_count_mean_pred=float(a[:, 0].mean()), room_count_mean_gt=float(a[:, 1].mean()))
    res[k] = s
os.makedirs("/kaggle/working/hybrid", exist_ok=True)
json.dump(res, open("/kaggle/working/hybrid/hybrid_metrics.json", "w"), indent=1)
print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items() if kk != "class_iou"} for k, v in res.items()}, indent=1))
