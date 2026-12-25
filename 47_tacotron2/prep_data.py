"""Stream LJSpeech-1.1 (public domain, 2.7 GB tar.bz2), keep the SHORT utterances (normalised text <= --max-chars), resample to 11025 Hz,
store log-mels + text in data/lj_short.npz. Streaming: nothing big is written to disk. usage: python prep_data.py [--limit N] [--deadline SEC]"""
import tarfile, subprocess, io, wave, time, argparse, os, re, numpy as np
from scipy.signal import resample_poly  # ponytail: scipy only for the one-off 22050->11025 resample, never in the model
from audio import logmel
URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
ap = argparse.ArgumentParser(); ap.add_argument("--max-chars", type=int, default=50); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--deadline", type=float, default=900); ap.add_argument("--out", default="data/lj_short.npz"); a = ap.parse_args()
t0 = time.time(); meta = {}; keep = {}
proc = subprocess.Popen(["curl", "-sL", "--max-time", str(int(a.deadline) + 60), URL], stdout=subprocess.PIPE)  # curl: python urllib lacks macOS certs
tf = tarfile.open(fileobj=proc.stdout, mode="r|bz2")
for m in tf:
    if time.time() - t0 > a.deadline: print("deadline, stopping with", len(keep)); break
    if m.name.endswith("metadata.csv"):
        for l in tf.extractfile(m).read().decode("utf8").splitlines():
            i, _, t = l.split("|"); t = re.sub(r"[^a-z ,.?!'\-]", "", t.lower().strip())
            if 0 < len(t) <= a.max_chars: meta[i] = t
        print("metadata:", len(meta), "short utterances", flush=True)
    elif m.name.endswith(".wav") and os.path.basename(m.name)[:-4] in meta:
        w = wave.open(io.BytesIO(tf.extractfile(m).read())); x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64) / 32768
        assert w.getframerate() == 22050; k = os.path.basename(m.name)[:-4]
        keep[k] = (meta[k], logmel(resample_poly(x, 1, 2)))
        if len(keep) % 100 == 0: print(len(keep), f"{time.time() - t0:.0f}s", flush=True)
        if a.limit and len(keep) >= a.limit or len(keep) == len(meta): break
ids = sorted(keep); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez_compressed(a.out, ids=np.array(ids), text=np.array([keep[i][0] for i in ids]), mel=np.array([keep[i][1] for i in ids], dtype=object))
fr = [len(keep[i][1]) for i in ids]; print("saved", len(ids), "frames min/med/max", min(fr), int(np.median(fr)), max(fr), f"{time.time() - t0:.0f}s")
