import glob
from naqsha3d import roomcount
f = lambda pat: sorted(glob.glob(pat, recursive=True))[0]
data = f("/kaggle/input/**/cc512/test.jsonl").rsplit("/", 1)[0]
roomcount.main(["--data", data, "--m1", f("/kaggle/input/**/m1_sketch2plan_G.pt"),
                "--m2_m1", f("/kaggle/input/**/m2_planparser_ft_m1.pt"), "--m2_sk", f("/kaggle/input/**/m2_planparser_ft_sketch.pt"),
                "--out", "/kaggle/working/rc", "--epochs", "8"])
