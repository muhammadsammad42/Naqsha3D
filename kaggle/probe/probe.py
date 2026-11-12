import subprocess, json, os, glob
def sh(c):
    print('$', c); print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout[-4000:])
sh('find /kaggle/input -maxdepth 5 | head -20')
sh('pip install -q --no-deps procthor 2>&1 | tail -2; python -c "import procthor,os;print(os.path.dirname(procthor.__file__))"')
sh('find $(python -c "import procthor,os;print(os.path.dirname(procthor.__file__))") -name "*.json*" -size +10k | head; ls -la $(python -c "import procthor,os;print(os.path.dirname(procthor.__file__))")/databases')
sh('sed -n 1,80p $(python -c "import procthor,os;print(os.path.dirname(procthor.__file__))")/databases/__init__.py')
