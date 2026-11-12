import glob, json, os, subprocess
print(subprocess.run("pip install -q torch-fidelity", shell=True, capture_output=True, text=True).stdout[-300:])
import numpy as np, torch
from torch.utils.data import DataLoader
from naqsha3d import evaluate
from naqsha3d.data import SketchPairDataset
from naqsha3d.metrics import ssim
from naqsha3d.models import Sketch2PlanG
from naqsha3d.train_m1 import fid_score, run_generator
import cv2
f = lambda pat: sorted(glob.glob(pat, recursive=True))[0]
data = f("/kaggle/input/**/cc512/test.jsonl").rsplit("/", 1)[0]
m1p, m2p = f("/kaggle/input/**/m1_sketch2plan_G.pt"), f("/kaggle/input/**/m2_planparser.pt")
print(data, m1p, m2p, flush=True)
out = "/kaggle/working/eval"; os.makedirs(out + "/m1_test_outputs", exist_ok=True)
dev = torch.device("cuda")
G = Sketch2PlanG().to(dev); G.load_state_dict(torch.load(m1p, map_location=dev)); G.eval()
te = SketchPairDataset(data, "test", augment=False)
p8, y8 = run_generator(G, DataLoader(te, 8, num_workers=4), dev, save_dir=out + "/m1_test_outputs")
sk = np.stack([cv2.imread(os.path.join(data, "test", f"{r['i']:04d}_sk0.jpg"), 0) for r in te.recs])
res = {"n_test": len(p8), "ssim_m1": float(np.mean([ssim(p, y) for p, y in zip(p8, y8)])),
       "ssim_raw_sketch": float(np.mean([ssim(p, y) for p, y in zip(sk, y8)])),
       "fid_m1": fid_score(p8, y8, dev), "fid_raw_sketch": fid_score(sk, y8, dev)}
print("M1 TEST", json.dumps(res), flush=True)
json.dump(res, open(out + "/m1_test_metrics.json", "w"), indent=1)
evaluate.main(["--data", data, "--m1", m1p, "--m2", m2p, "--out", out])
