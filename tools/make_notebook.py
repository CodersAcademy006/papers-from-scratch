"""Bundle a paper folder into ONE self-contained Kaggle CPU notebook (.ipynb) the user can upload and run: files are embedded, so no dataset/upload step.
usage: make_notebook.py OUT.ipynb PAPER_DIR "file1.py file2.py ..." GROUP "gradcheck cmd" "smoke cmd" "full cmd" [deadline_min]
Stages (each has its own timeout, whole run has a deadline): install, write files, gradcheck, smoke on REAL data, full run, wandb sync, zip outputs."""
import sys, json, base64, zlib
from pathlib import Path
out, pdir, files, group, gc, smoke, full = sys.argv[1:8]; dl = int(sys.argv[8]) if len(sys.argv) > 8 else 150
blob = {f: base64.b64encode(zlib.compress(Path(pdir, f).read_bytes())).decode() for f in files.split()}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
cells = [
 md(f"# {pdir} ({group}), CPU, self-contained\nSettings: Accelerator None (CPU), Internet ON (MNIST download + wandb). Optional: add a Kaggle secret named WANDB_API_KEY to sync curves live. Run All. Outputs land in /kaggle/working/out.zip.\nStages: gradcheck, smoke on real data, full run with a {dl} min deadline."),
 code("import os, sys, time, subprocess, base64, zlib, json, shutil\nT0 = time.time(); DEADLINE_MIN = %d\ndef run(cmd, timeout):\n    print('RUN', cmd, flush=True); r = subprocess.run(cmd, shell=True, timeout=timeout); print('rc', r.returncode, flush=True); return r.returncode\nrun(sys.executable + ' -m pip install -q wandb matplotlib', 600)" % dl),
 code("FILES = " + json.dumps(blob) + "\nos.makedirs('/kaggle/working/src', exist_ok=True); os.chdir('/kaggle/working/src')\nfor n, b in FILES.items(): open(n, 'wb').write(zlib.decompress(base64.b64decode(b)))\nprint(sorted(FILES))\nos.makedirs('logs', exist_ok=True); os.makedirs('figures', exist_ok=True)"),
 code("try:\n    from kaggle_secrets import UserSecretsClient\n    os.environ['WANDB_API_KEY'] = UserSecretsClient().get_secret('WANDB_API_KEY')\nexcept Exception as e:\n    os.environ['WANDB_MODE'] = 'offline'; print('no WANDB_API_KEY secret, wandb offline:', e)\nos.environ.setdefault('WANDB_MODE', 'online')"),
 code(f"assert run(sys.executable + ' {gc}', 1500) == 0, 'gradcheck failed'"),
 code(f"assert run(sys.executable + ' {smoke}', 900) == 0, 'smoke failed'"),
 code(f"left = max(10, DEADLINE_MIN - (time.time() - T0) / 60)\nrun(sys.executable + ' {full}'.replace('DEADLINE', str(int(left))), int(left * 60 + 600))"),
 code("if os.environ.get('WANDB_MODE') == 'offline': run('wandb sync --sync-all || wandb sync --yes', 600)\nshutil.make_archive('/kaggle/working/out', 'zip', '/kaggle/working/src', 'logs'); shutil.make_archive('/kaggle/working/figs', 'zip', '/kaggle/working/src', 'figures')\nshutil.make_archive('/kaggle/working/wandb_offline', 'zip', '/kaggle/working/src', 'wandb') if os.path.isdir('/kaggle/working/src/wandb') else None\nprint('done in %.1f min' % ((time.time() - T0) / 60))"),
]
json.dump({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(out, "w"))
print("wrote", out, Path(out).stat().st_size // 1024, "KB")
