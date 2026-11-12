import glob
from naqsha3d import finetune
f = lambda pat: sorted(glob.glob(pat, recursive=True))[0]
data = f("/kaggle/input/**/cc512/test.jsonl").rsplit("/", 1)[0]
finetune.main(["--data", data, "--m1", f("/kaggle/input/**/m1_sketch2plan_G.pt"), "--m2", f("/kaggle/input/**/m2_planparser.pt"),
               "--out", "/kaggle/working/ft", "--epochs", "10"])
