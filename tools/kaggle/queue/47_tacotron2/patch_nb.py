import json, sys
f = sys.argv[1]; nb = json.load(open(f)); C = nb['cells']
def setsrc(i, s): C[i]['source'] = s.splitlines(True)
src = lambda i: ''.join(C[i]['source'])
setsrc(1, src(1).replace("import os, sys,", "import os\nfor _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '1'\nos.environ['WANDB_CONSOLE'] = 'off'\nimport sys,", 1))
setsrc(4, src(4).replace("1500", "300")); setsrc(5, src(5).replace("900", "1200"))
setsrc(6, src(6).replace("int(left * 60 + 600)", "int(left * 60 + 180)"))
setsrc(7, """if os.environ.get('WANDB_MODE') == 'offline':
    run('wandb sync --sync-all /kaggle/working/src/logs/wandb', 300)
    shutil.make_archive('/kaggle/working/wandb_offline', 'zip', '/kaggle/working/src/logs', 'wandb')
shutil.rmtree('/kaggle/working/src/logs/wandb', ignore_errors=True)
shutil.make_archive('/kaggle/working/out', 'zip', '/kaggle/working/src', 'logs'); shutil.make_archive('/kaggle/working/figs', 'zip', '/kaggle/working/src', 'figures')
print('done in %.1f min' % ((time.time() - T0) / 60))
""")
setsrc(0, src(0).replace("MNIST download + wandb", "LJSpeech download via curl + wandb"))
json.dump(nb, open(f, 'w'))
