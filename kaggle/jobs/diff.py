import glob, subprocess
print(subprocess.run("pip install -q torch-fidelity", shell=True, capture_output=True, text=True).stdout[-300:])
from naqsha3d import train_m1_diffusion
f = lambda pat: sorted(glob.glob(pat, recursive=True))[0]
data = f("/kaggle/input/**/cc512/test.jsonl").rsplit("/", 1)[0]
train_m1_diffusion.main(["--data", data, "--out", "/kaggle/working/diff", "--m1", f("/kaggle/input/**/m1_sketch2plan_G.pt"),
                         "--m2", f("/kaggle/input/**/m2_planparser.pt"), "--time_budget_h", "4.0", "--bs", "24"])
