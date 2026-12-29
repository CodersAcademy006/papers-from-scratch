"""Embeds 04_adam/*.py into a self-contained Kaggle CPU notebook. Run from anywhere."""
import base64, json, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[3] / "04_adam"
FILES = ["mlp_relu.py", "mnist_data.py", "optimizer.py", "run_experiment.py",
         "test_gradcheck.py", "test_optimizer_properties.py"]
blob = base64.b64encode(zlib.compress(json.dumps({f: (SRC / f).read_text() for f in FILES}).encode())).decode()

cells = [
'''import os, sys, time, subprocess, signal, base64, zlib, json, shutil
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
os.environ['WANDB_CONSOLE'] = 'off'
T0 = time.time(); DEADLINE_MIN = 600
SRC = '/kaggle/working/src' if os.path.isdir('/kaggle/working') else os.path.abspath('src')
def run(args, timeout, **env):
    print('RUN', args, flush=True)
    p = subprocess.Popen([sys.executable] + args, cwd=SRC if os.path.isdir(SRC) else None,
                         env=dict(os.environ, **env), start_new_session=True)
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); rc = 'timeout'
    print('rc', rc, 'at %.1f min' % ((time.time() - T0) / 60), flush=True)
    return rc''',
'''os.makedirs(SRC, exist_ok=True)
for name, text in json.loads(zlib.decompress(base64.b64decode(%r))).items():
    open(os.path.join(SRC, name), 'w').write(text)
run(['-m', 'pip', 'install', '-q', 'wandb', 'matplotlib'], 600)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['WANDB_API_KEY'] = UserSecretsClient().get_secret('WANDB_API_KEY')
    os.environ['WANDB_MODE'] = 'online'
except Exception as e:
    os.environ['WANDB_MODE'] = 'offline'; print('no WANDB_API_KEY secret, wandb offline:', e)''' % blob,
'''assert run(['-c', 'from mnist_data import load_mnist; load_mnist()'], 900) == 0, 'data download failed'
assert run(['test_gradcheck.py'], 300) == 0, 'gradcheck failed'
assert run(['test_optimizer_properties.py'], 300) == 0, 'optimizer checks failed'
assert run(['run_experiment.py', '--smoke', '--deadline-min', '10'], 900, WANDB_MODE='offline') == 0, 'smoke failed'
shutil.rmtree(SRC + '/logs/smoke'); shutil.rmtree(SRC + '/figures/smoke'); shutil.rmtree(SRC + '/wandb', ignore_errors=True)''',
'''left = DEADLINE_MIN - (time.time() - T0) / 60
rc = run(['run_experiment.py', '--deadline-min', str(int(left))], left * 60 + 900)''',
'''if os.environ.get('WANDB_MODE') == 'offline' and os.path.isdir(SRC + '/wandb'):
    shutil.make_archive('/kaggle/working/wandb_offline', 'zip', SRC, 'wandb')
for d in ('logs', 'figures'):
    if os.path.isdir(os.path.join(SRC, d)): shutil.make_archive('/kaggle/working/' + d, 'zip', SRC, d)
shutil.rmtree(SRC + '/data', ignore_errors=True)
print('done in %.1f min' % ((time.time() - T0) / 60))
assert rc == 0, 'full run failed: %s' % rc''']

nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c} for c in cells],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
(HERE / "pfs04-adam-cpu.ipynb").write_text(json.dumps(nb, indent=1))
