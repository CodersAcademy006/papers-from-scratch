# 04 Adam rerun, Kaggle CPU

Kernel `srijan1upadhyay/pfs04-adam-cpu`, issue #114. Rebuild: `python3 build_notebook.py`. Push: `kaggle kernels push -p .`
Stages: data, gradcheck, optimizer checks, smoke, full run (600 min deadline), zip. Estimate 3-7 h (not measured on Kaggle).

Pull: `kaggle kernels output srijan1upadhyay/pfs04-adam-cpu -p <dir>`, unzip logs.zip and figures.zip into `04_adam/`.
Verdict is in `logs/rerun/summary.json` under `final`. Then replace the old logs, figures and report, and add a journal entry.
