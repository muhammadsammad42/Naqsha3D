import glob
from naqsha3d import hires
g = lambda pat: sorted(glob.glob(pat, recursive=True))
hires.run(g("/kaggle/input/**/cc768/train.jsonl")[0].rsplit("/", 1)[0], g("/kaggle/input/**/cc512/test.jsonl")[0].rsplit("/", 1)[0],
          g("/kaggle/input/**/m2_planparser.pt")[0])
