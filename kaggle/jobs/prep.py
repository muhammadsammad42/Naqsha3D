import subprocess
from naqsha3d import prep

ROOT = "/kaggle/input/datasets/qmarva/cubicasa5k/cubicasa5k/cubicasa5k"
prep.main(["--root", ROOT, "--out", "/kaggle/working/cc512", "--workers", "4"])
print(subprocess.run("du -sh /kaggle/working/cc512; ls /kaggle/working/cc512/test | head", shell=True,
                     capture_output=True, text=True).stdout)
