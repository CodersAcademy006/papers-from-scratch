"""Bundle 14_lstm sources into one Kaggle script: smoke first, then the full run, each with a timeout."""
import base64, json, pathlib
here = pathlib.Path(__file__).parent
src = here.parents[3] / "14_lstm"
files = {n: base64.b64encode((src / n).read_bytes()).decode() for n in ("lstm.py", "fast.py", "reber.py", "run_fast.py", "test_fast.py")}
(here / "run.py").write_text(f'''import base64, os, subprocess, sys
for n, b in {files!r}.items():
    open(n, "wb").write(base64.b64decode(b))
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
for args, limit in ((["test_fast.py"], 600), (["run_fast.py", "--smoke", "--deadline", "5"], 900),
                    (["run_fast.py", "--long", "--deadline", "600"], 37800)):
    print("STAGE", args, flush=True)
    subprocess.run([sys.executable, *args], check=True, timeout=limit, env=env)
''')
(here / "kernel-metadata.json").write_text(json.dumps(dict(id="srijan1upadhyay/pfs14-lstm-long-cpu", title="pfs14 lstm long cpu",
    code_file="run.py", language="python", kernel_type="script", is_private="true", enable_gpu="false", enable_internet="false",
    dataset_sources=[], competition_sources=[], kernel_sources=[])))
