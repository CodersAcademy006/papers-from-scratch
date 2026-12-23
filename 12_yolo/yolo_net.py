"""Shrunk YOLO: same recipe as Fig. 3 (3x3 convs, 1x1 reduction, maxpool 2x2/2, leaky ReLU 0.1,
FC -> dropout 0.5 -> FC, linear 7x7x30 output) with 112x112 input and far fewer channels so it
trains on a CPU. 4 maxpools: 112 -> 7. See JOURNAL entry 4 for the scaling decisions."""
import numpy as np
from conv2d import Conv2D
from maxpool import MaxPool
from dense import Dense
from dropout import Dropout
from yolo_utils import S, B, C


def leaky(x):
    return np.where(x > 0, x, 0.1 * x)


def dleaky(x, d):
    return np.where(x > 0, d, 0.1 * d)


# (kind, args)
SPEC = [("conv", 16, 3), ("pool",), ("conv", 32, 3), ("pool",),
        ("conv", 64, 3), ("conv", 32, 1), ("conv", 64, 3), ("pool",),
        ("conv", 128, 3), ("pool",), ("conv", 128, 3)]


class YOLO:
    def __init__(self, seed=0, fc=256, in_size=112):
        self.layers = []
        c = 3
        s = 0
        for sp in SPEC:
            if sp[0] == "conv":
                k = sp[2]
                self.layers.append(("conv", Conv2D(c, sp[1], k, 1, k // 2, seed=seed + s)))
                c = sp[1]
            else:
                self.layers.append(("pool", MaxPool(2, 2)))
            s += 1
        feat = c * S * S
        self.fc1 = Dense(feat, fc, activation=False, seed=seed + 100)
        self.drop = Dropout(0.5)
        self.fc2 = Dense(fc, S * S * (B * 5 + C), activation=False, seed=seed + 101)
        self.fc2.W *= 0.1  # small final layer: start near all-zero predictions

    def params(self):
        p = {}
        for i, (k, l) in enumerate(self.layers):
            if k == "conv":
                p[f"c{i}.W"], p[f"c{i}.b"] = l.W, l.b
        p["fc1.W"], p["fc1.b"], p["fc2.W"], p["fc2.b"] = self.fc1.W, self.fc1.b, self.fc2.W, self.fc2.b
        return p

    def forward(self, x, train=False, rng=None):
        self.acts = []
        for k, l in self.layers:
            if k == "conv":
                z = l.forward(x)
                self.acts.append(z)
                x = leaky(z)
            else:
                x = l.forward(x)
        self.feat_shape = x.shape
        f = x.reshape(x.shape[0], -1)
        self.z1 = self.fc1.forward(f)
        h = self.drop.forward(leaky(self.z1), train, rng)
        out = self.fc2.forward(h)
        return out.reshape(-1, S, S, B * 5 + C)

    def backward(self, dout):
        g = {}
        dx, g["fc2.W"], g["fc2.b"] = self.fc2.backward(dout.reshape(dout.shape[0], -1))
        dx = dleaky(self.z1, self.drop.backward(dx))
        dx, g["fc1.W"], g["fc1.b"] = self.fc1.backward(dx)
        dx = dx.reshape(self.feat_shape)
        ai = len(self.acts)
        for i in range(len(self.layers) - 1, -1, -1):
            k, l = self.layers[i]
            if k == "conv":
                ai -= 1
                dx = dleaky(self.acts[ai], dx)
                dx, g[f"c{i}.W"], g[f"c{i}.b"] = l.backward(dx)
            else:
                dx = l.backward(dx)
        return g
