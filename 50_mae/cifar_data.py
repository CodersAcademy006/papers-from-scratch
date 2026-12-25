"""CIFAR-10 from the official cs.toronto.edu tarball (downloaded on first use: urllib, curl fallback).
Returns channel-normalised float64 images (N,3,32,32), labels, plus the mean/std used."""
import os
import pickle
import tarfile
import subprocess
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
TAR = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
EXT = os.path.join(DATA_DIR, "cifar-10-batches-py")


def _batch(name):
    with open(os.path.join(EXT, name), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    return d[b"data"].reshape(-1, 3, 32, 32).astype(np.float64) / 255.0, np.array(d[b"labels"])


def load_cifar10():
    if not os.path.exists(EXT):
        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(TAR):
            try:
                urllib.request.urlretrieve(URL, TAR)
            except Exception:  # python.org macOS builds ship without CA certs; curl has them
                subprocess.run(["curl", "-sL", "-f", URL, "-o", TAR], check=True)
        with tarfile.open(TAR) as tf:
            tf.extractall(DATA_DIR)
    parts = [_batch(f"data_batch_{i}") for i in range(1, 6)]
    Xtr = np.concatenate([p[0] for p in parts]); ytr = np.concatenate([p[1] for p in parts])
    Xte, yte = _batch("test_batch")
    mean = Xtr.mean(axis=(0, 2, 3), keepdims=True); std = Xtr.std(axis=(0, 2, 3), keepdims=True)
    return (Xtr - mean) / std, ytr, (Xte - mean) / std, yte, mean, std
