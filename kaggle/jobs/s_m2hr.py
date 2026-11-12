"""Self-contained (no kernel inputs): rebuild the 768 px labels + 512 px test labels, then train/evaluate M2 at 768 px."""
import glob
from naqsha3d import hires, prep
g = lambda pat: sorted(glob.glob(pat, recursive=True))
root = g("/kaggle/input/**/cubicasa5k/train.txt")[0].rsplit("/", 1)[0]
prep.main(["--root", root, "--out", "/kaggle/tmp/cc768", "--workers", "4", "--size", "768", "--no_sketches"])
prep.main(["--root", root, "--out", "/kaggle/tmp/cc512", "--workers", "4", "--size", "512", "--no_sketches", "--splits", "test"])
hires.run("/kaggle/tmp/cc768", "/kaggle/tmp/cc512", g("/kaggle/input/**/m2_planparser.pt")[0], epochs=16, budget_h=5.0)
