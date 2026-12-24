"""VGG19 conv stack (conv1_1 .. conv5_1) in numpy with a hand-written backward.

Weights are the pretrained Keras/Oxford VGG19 ImageNet weights (public URL below).
The weights file is HDF5; h5py is used ONLY once, to convert it to a plain .npz
(cached). Everything after that, forward and backward, is numpy.
Only d(loss)/d(input image) is computed; the weights are frozen.

Image layout is (H, W, C), a single image, BGR, caffe style (mean subtracted, 0..255 scale).
"""
import os, urllib.request
import numpy as np

WEIGHTS_URL = "https://storage.googleapis.com/tensorflow/keras-applications/vgg19/vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5"
BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float64)  # Keras 'caffe' preprocessing
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# (name, kind). Taps are the post-ReLU outputs of conv layers.
ARCH = [("conv1_1", "c"), ("conv1_2", "c"), ("pool1", "p"),
        ("conv2_1", "c"), ("conv2_2", "c"), ("pool2", "p"),
        ("conv3_1", "c"), ("conv3_2", "c"), ("conv3_3", "c"), ("conv3_4", "c"), ("pool3", "p"),
        ("conv4_1", "c"), ("conv4_2", "c"), ("conv4_3", "c"), ("conv4_4", "c"), ("pool4", "p"),
        ("conv5_1", "c")]


def load_weights(path=None):
    """dict name -> (W[3,3,Cin,Cout], b). Converts the .h5 to .npz on first use."""
    os.makedirs(DATA, exist_ok=True)
    npz = path or os.path.join(DATA, "vgg19_conv.npz")
    if not os.path.exists(npz):
        h5 = os.path.join(DATA, "vgg19_notop.h5")
        if not os.path.exists(h5):
            print("downloading VGG19 weights (80 MB) ...", flush=True)
            urllib.request.urlretrieve(WEIGHTS_URL, h5 + ".part")
            os.replace(h5 + ".part", h5)
        import h5py  # one-time conversion only
        out = {}
        with h5py.File(h5, "r") as f:
            for n, k in ARCH:
                if k != "c":
                    continue
                kn = "block%s_conv%s" % tuple(n[4:].split("_"))  # conv3_2 -> block3_conv2
                g = f[kn]
                out[n + "_W"] = np.array(g[kn + "_W_1:0"], dtype=np.float32)
                out[n + "_b"] = np.array(g[kn + "_b_1:0"], dtype=np.float32)
        np.savez(npz, **out)
    z = np.load(npz)
    return {n: (z[n + "_W"], z[n + "_b"]) for n, k in ARCH if k == "c"}


def conv_fwd(x, W, b):
    # 3x3, stride 1, pad 1 as 9 shifted matmuls (no giant im2col buffer)
    H, Wd, C = x.shape
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    out = np.zeros((H * Wd, W.shape[3]), dtype=x.dtype)
    for i in range(3):
        for j in range(3):
            out += xp[i:i + H, j:j + Wd].reshape(H * Wd, C) @ W[i, j]
    out += b
    return out.reshape(H, Wd, -1)


def conv_bwd(dout, W, shape, flip_bug=False):
    # gradient wrt input only
    H, Wd, C = shape
    d2 = dout.reshape(H * Wd, -1)
    dxp = np.zeros((H + 2, Wd + 2, C), dtype=dout.dtype)
    for i in range(3):
        for j in range(3):
            Wij = W[2 - i, 2 - j] if flip_bug else W[i, j]  # bug control: wrongly flipped kernel
            dxp[i:i + H, j:j + Wd] += (d2 @ Wij.T).reshape(H, Wd, C)
    return dxp[1:-1, 1:-1]


def pool_fwd(x, mode):
    H, W, C = x.shape
    v = x.reshape(H // 2, 2, W // 2, 2, C)
    if mode == "avg":
        return v.mean(axis=(1, 3)), None
    out = v.max(axis=(1, 3))
    mask = (v == out[:, None, :, None, :]).astype(x.dtype)
    mask /= mask.sum(axis=(1, 3), keepdims=True)  # split ties evenly
    return out, mask


def pool_bwd(dout, mode, mask, shape):
    H, W, C = shape
    if mode == "avg":
        d = np.broadcast_to(dout[:, None, :, None, :] * 0.25, (H // 2, 2, W // 2, 2, C))
    else:
        d = mask * dout[:, None, :, None, :]
    return np.ascontiguousarray(d).reshape(H, W, C)


class VGG:
    """pool='avg' is the paper's choice (Gatys et al. recommend average pooling over max)."""

    def __init__(self, weights=None, pool="avg", bug=None):
        self.w = weights or load_weights()
        self.pool = pool
        self.bug = bug  # negative controls for the gradcheck: 'no_relu_mask' | 'flip_kernel'
        self._cache_dt = {}

    def _wd(self, dtype):
        if dtype not in self._cache_dt:
            self._cache_dt[dtype] = {n: (W.astype(dtype), b.astype(dtype)) for n, (W, b) in self.w.items()}
        return self._cache_dt[dtype]

    def forward(self, x, taps):
        """x: (H,W,3) preprocessed. Returns {tap: feature (H,W,C)} and a cache for backward."""
        wd = self._wd(x.dtype)
        last = max(i for i, (n, _) in enumerate(ARCH) if n in taps)
        cache, feats = [], {}
        for n, k in ARCH[:last + 1]:
            if k == "c":
                W, b = wd[n]
                pre = conv_fwd(x, W, b)
                cache.append((n, k, x.shape, pre))
                x = np.maximum(pre, 0)
                if n in taps:
                    feats[n] = x
            else:
                shp = x.shape
                x, m = pool_fwd(x, self.pool)
                cache.append((n, k, shp, m))
        return feats, cache

    def backward(self, dfeats, cache):
        """dfeats: {tap: dL/dfeature}. Returns dL/dx."""
        dtype = next(iter(dfeats.values())).dtype
        wd = self._wd(dtype)
        d = None
        for n, k, shp, aux in reversed(cache):
            if k == "c":
                if n in dfeats:
                    d = dfeats[n] if d is None else d + dfeats[n]
                if d is None:
                    continue
                if self.bug != "no_relu_mask":
                    d = d * (aux > 0)
                d = conv_bwd(d, wd[n][0], shp, flip_bug=(self.bug == "flip_kernel"))
            else:
                if d is None:
                    continue
                d = pool_bwd(d, self.pool, aux, shp)
        return d


def preprocess(rgb):
    """rgb uint8/float (H,W,3) 0..255 -> BGR mean-subtracted float."""
    return rgb[..., ::-1].astype(np.float64) - BGR_MEAN


def deprocess(x):
    return np.clip(x + BGR_MEAN, 0, 255)[..., ::-1].astype(np.uint8)
