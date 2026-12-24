"""MNIST loader: idx files from public mirrors via curl, cached in data/ (gitignored). Real data only."""
import gzip, os, struct, subprocess
import numpy as np
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MIRRORS = ["https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/"]
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def _ok(p):
    try:
        with gzip.open(p, "rb") as f:
            f.read(16)
        return True
    except Exception:
        return False


def _fetch(name):
    os.makedirs(DATA_DIR, exist_ok=True)
    p = os.path.join(DATA_DIR, name)
    for m in MIRRORS:
        if os.path.exists(p) and _ok(p):
            return p
        subprocess.run(["curl", "-sL", "-f", "--max-time", "120", "--retry", "2", m + name, "-o", p])
    assert _ok(p), "could not download " + name
    return p


def _imgs(p):
    with gzip.open(p, "rb") as f:
        mg, n, r, c = struct.unpack(">IIII", f.read(16))
        assert mg == 2051
        return np.frombuffer(f.read(), np.uint8).reshape(n, r * c).astype(np.float64) / 255.0


def _labs(p):
    with gzip.open(p, "rb") as f:
        mg, n = struct.unpack(">II", f.read(8))
        assert mg == 2049
        return np.frombuffer(f.read(), np.uint8).astype(np.int64)


def load_mnist():
    a, b, c, d = [_fetch(f) for f in FILES]
    return _imgs(a), _labs(b), _imgs(c), _labs(d)


def rot90(X):
    """The distribution shift: rotate every 28x28 image by 90 degrees, labels unchanged."""
    return np.rot90(X.reshape(-1, 28, 28), 1, axes=(1, 2)).reshape(len(X), 784).copy()


if __name__ == "__main__":
    Xt, yt, Xe, ye = load_mnist()
    print(Xt.shape, yt.shape, Xe.shape, ye.shape, Xt.min(), Xt.max(), np.bincount(yt))
