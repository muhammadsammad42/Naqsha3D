import glob, subprocess
print(subprocess.run("pip install -q torch-fidelity", shell=True, capture_output=True, text=True).stdout[-500:])
from naqsha3d import train_m1
data = sorted(glob.glob("/kaggle/input/**/cc512/train.jsonl", recursive=True))[0].rsplit("/", 1)[0]
print("data:", data, flush=True)
train_m1.main(["--data", data, "--out", "/kaggle/working/m1", "--epochs", "60", "--bs", "8", "--workers", "4",
               "--time_budget_h", "6.0"])
