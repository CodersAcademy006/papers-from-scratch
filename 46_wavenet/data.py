"""Real speech: Google Speech Commands v0.02 test set (public, 112 MB tar, 4890 one-second 16 kHz wav clips of 35 words, many speakers).
We keep N_CLIPS clips picked by a fixed hash order (not by word), downsample 16k -> 8k, peak-normalise each clip, mu-law encode to 256 classes.
Last 10% of clips = held-out (different recordings, mostly different speakers). Run `python data.py` to print real sizes."""
import io, os, sys, tarfile, hashlib, urllib.request, wave, json
import numpy as np
import wavenet as wn

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("WN_DATA", os.path.join(HERE, "data_cache"))
SR = 8000


def download():
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "sc_test.tar.gz")
    if not os.path.exists(p):
        print("downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, p)
    return p


def load_clips(n_clips=300):
    """returns list of float32 arrays at 8 kHz in [-1,1] and their names"""
    from scipy.signal import resample_poly
    blobs = {}
    with tarfile.open(download()) as tf:   # one sequential pass: random access in a .tar.gz re-decompresses from the start
        for m in tf:
            if m.name.endswith(".wav"): blobs[m.name] = tf.extractfile(m).read()
            if n_clips <= 60 and len(blobs) >= n_clips: break   # ponytail: smoke only, stops early (first tar members, not hash order); real runs read everything
    names = sorted(blobs, key=lambda n: hashlib.md5(n.encode()).hexdigest())[:n_clips]
    clips = []
    for nm in names:
        with wave.open(io.BytesIO(blobs[nm])) as w:
            assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
        a = resample_poly(a, 1, 2)
        a = a / max(np.abs(a).max(), 1e-3) * 0.95   # per-clip peak normalisation (deviation, see journal)
        clips.append(a.astype(np.float32))
    return clips, names


def get_data(n_clips=300):
    clips, names = load_clips(n_clips)
    k = int(len(clips) * 0.9)
    enc = lambda cs: np.concatenate([wn.mulaw_encode(c.astype(np.float64)) for c in cs])
    tr, ho = enc(clips[:k]), enc(clips[k:])
    info = {"n_clips": len(clips), "train_clips": k, "heldout_clips": len(clips) - k, "train_samples": int(len(tr)), "heldout_samples": int(len(ho)),
            "train_seconds_8k": len(tr) / SR, "heldout_seconds_8k": len(ho) / SR, "words": sorted({n.split('/')[-2] for n in names})}
    return tr, ho, clips, names, info


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    tr, ho, clips, names, info = get_data(n)
    print(json.dumps(info, indent=1)); print("durations (s) min/median/max", min(len(c) for c in clips) / SR, np.median([len(c) for c in clips]) / SR, max(len(c) for c in clips) / SR)
