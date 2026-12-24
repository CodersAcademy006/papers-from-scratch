"""
Minimal MNIST loader. Downloads the original idx-format files from a
public mirror (stdlib urllib + gzip only, no extra dependency just to
fetch a dataset) and caches them in data/ (gitignored: ~11MB each,
not something to commit).
"""
import gzip
import os
import struct
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(name):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        # urllib.request here hits SSLCertVerificationError on this machine
        # (python.org framework build doesn't trust this host's chain even
        # though plain `curl` does) -- shelling out to curl rather than
        # pulling in certifi just to fetch a dataset.
        subprocess.run(
            ["curl", "-sL", "-f", BASE_URL + name, "-o", path],
            check=True,
        )
    return path


def _read_images(path):
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad magic number {magic} for images file"
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(n, rows * cols).astype(np.float64) / 255.0


def _read_labels(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad magic number {magic} for labels file"
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)


def one_hot(labels, n_classes=10):
    out = np.zeros((labels.shape[0], n_classes))
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def load_mnist():
    paths = {k: _download(v) for k, v in FILES.items()}
    X_train = _read_images(paths["train_images"])
    y_train = _read_labels(paths["train_labels"])
    X_test = _read_images(paths["test_images"])
    y_test = _read_labels(paths["test_labels"])
    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    print("train:", X_train.shape, y_train.shape)
    print("test:", X_test.shape, y_test.shape)
    print("pixel range:", X_train.min(), X_train.max())
    print("label range:", y_train.min(), y_train.max())


def load_mnist16():
    """Real MNIST at 16x16 (zero-pad 28->32, 2x2 average pool), float32 in [-1, 1] as (N,1,16,16). Train 60000, test 10000."""
    Xtr, ytr, Xte, yte = load_mnist()
    def r(X):
        X = np.pad(X.reshape(-1, 28, 28), ((0, 0), (2, 2), (2, 2)))
        X = X.reshape(-1, 16, 2, 16, 2).mean((2, 4))
        return (X * 2 - 1).astype(np.float32)[:, None]
    return r(Xtr), ytr, r(Xte), yte
