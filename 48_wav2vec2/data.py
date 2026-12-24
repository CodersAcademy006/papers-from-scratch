"""Real data: Speech Commands v0.02 TEST set (112 MB tar, 4890 one-second clips, 12 classes: 10 words + _silence_ + _unknown_).
Downloaded by URL, decoded with stdlib wave, averaged to 8 kHz (ponytail: 2-tap average is a weak low-pass, fine for a toy),
cached as npz. Splits are speaker-disjoint (speaker id = hash before '_nohash_'): 70% train (used UNLABELLED for pretraining,
labels only for the few-shot subsets), 10% val, 20% test."""
import os, tarfile, urllib.request, wave, hashlib, numpy as np
URL = "http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz"; N = 8000
def load(cache="sc_cache", log=print):
    os.makedirs(cache, exist_ok=True); npz = os.path.join(cache, "sc8k.npz")
    if not os.path.exists(npz):
        tgz = os.path.join(cache, "sc_test.tar.gz")
        if not os.path.exists(tgz): log("downloading", URL); urllib.request.urlretrieve(URL, tgz)
        X, y, spk = [], [], []
        with tarfile.open(tgz) as t:
            for m in t:
                if not m.name.endswith(".wav"): continue
                w = wave.open(t.extractfile(m)); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                assert w.getframerate() == 16000
                a = np.pad(a, (0, max(0, 16000 - len(a))))[:16000]; a = a.reshape(-1, 2).mean(1)
                X.append(a); y.append(m.name.split("/")[-2]); spk.append(m.name.split("/")[-1].split("_")[0])
        names = sorted(set(y)); y = np.array([names.index(c) for c in y])
        np.savez_compressed(npz, X=np.stack(X), y=y, spk=np.array(spk), names=np.array(names))
    d = np.load(npz); X, y, spk, names = d["X"], d["y"], d["spk"], [str(n) for n in d["names"]]
    h = np.array([int(hashlib.md5(s.encode()).hexdigest(), 16) % 100 for s in spk])
    sp = {"train": h < 70, "val": (h >= 70) & (h < 80), "test": h >= 80}
    log("clips", len(X), "classes", names, {k: int(v.sum()) for k, v in sp.items()})
    return X, y, names, sp
if __name__ == "__main__":
    X, y, names, sp = load(); print(X.shape, X.std(), np.bincount(y))
    for k, v in sp.items(): print(k, np.bincount(y[v], minlength=len(names)))
