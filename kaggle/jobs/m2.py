import glob, subprocess
from naqsha3d import train_m2
data = sorted(glob.glob("/kaggle/input/**/cc512/train.jsonl", recursive=True))[0].rsplit("/", 1)[0]
print("data:", data, flush=True)
train_m2.main(["--data", data, "--out", "/kaggle/working/m2", "--epochs", "40", "--bs", "16", "--lr", "6e-4",
               "--workers", "4", "--time_budget_h", "5.5"])
