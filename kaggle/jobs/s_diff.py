"""Self-contained: rebuild the 512 px dataset with 2 sketch variants per training plan, then train/evaluate the
M1 diffusion variant against pix2pix."""
import glob, subprocess
print(subprocess.run("pip install -q torch-fidelity", shell=True, capture_output=True, text=True).stdout[-300:])
from naqsha3d import prep, train_m1_diffusion
g = lambda pat: sorted(glob.glob(pat, recursive=True))
root = g("/kaggle/input/**/cubicasa5k/train.txt")[0].rsplit("/", 1)[0]
prep.main(["--root", root, "--out", "/kaggle/tmp/cc512", "--workers", "4", "--train_sketches", "2"])
train_m1_diffusion.main(["--data", "/kaggle/tmp/cc512", "--out", "/kaggle/working/diff", "--m1", g("/kaggle/input/**/m1_sketch2plan_G.pt")[0],
                         "--m2", g("/kaggle/input/**/m2_planparser.pt")[0], "--time_budget_h", "4.0", "--bs", "24"])
