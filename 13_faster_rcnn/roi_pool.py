"""RoI max-pooling (Fast R-CNN, the detector half of this paper). Each RoI (feature-map coordinates after /stride and
rounding) is split into a P x P grid of bins by floor/ceil edges, each bin max-pooled. Gradient flows only to the argmax
cell of each bin and not to the RoI coordinates (the paper's approximate joint training, Section 3.2 and footnote)."""
import numpy as np

BUG = None  # test_gradcheck.py sets this to inject a known bug


class RoIPool:
    def __init__(self, P, stride):
        self.P, self.stride = P, stride

    def forward(self, feat, rois):
        """feat (N,C,H,W); rois (K,5) = [img, x0,y0,x1,y1] in pixels -> (K,C,P,P)"""
        N, C, H, W = feat.shape
        P, K = self.P, len(rois)
        out = np.zeros((K, C, P, P))
        self.arg = np.zeros((K, C, P, P), dtype=np.int64)  # flat index into H*W of the image's map
        self.feat_shape, self.img = feat.shape, rois[:, 0].astype(int)
        for k in range(K):
            n = self.img[k]
            x0 = int(np.clip(np.round(rois[k, 1] / self.stride), 0, W - 1)); y0 = int(np.clip(np.round(rois[k, 2] / self.stride), 0, H - 1))
            x1 = int(np.clip(np.round(rois[k, 3] / self.stride), x0 + 1, W)); y1 = int(np.clip(np.round(rois[k, 4] / self.stride), y0 + 1, H))
            bw, bh = (x1 - x0) / P, (y1 - y0) / P
            for i in range(P):
                ys = min(max(y0 + int(np.floor(i * bh)), 0), H - 1); ye = min(max(y0 + int(np.ceil((i + 1) * bh)), ys + 1), H)
                for j in range(P):
                    xs = min(max(x0 + int(np.floor(j * bw)), 0), W - 1); xe = min(max(x0 + int(np.ceil((j + 1) * bw)), xs + 1), W)
                    win = feat[n, :, ys:ye, xs:xe].reshape(C, -1)
                    a = win.argmax(1)
                    out[k, :, i, j] = win[np.arange(C), a]
                    self.arg[k, :, i, j] = (ys + a // (xe - xs)) * W + xs + a % (xe - xs)
        return out

    def backward(self, dout):
        N, C, H, W = self.feat_shape
        dx = np.zeros((N, C, H * W))
        K = dout.shape[0]
        ch = np.broadcast_to(np.arange(C)[None, :, None, None], self.arg.shape)
        im = np.broadcast_to(self.img[:, None, None, None], self.arg.shape)
        if BUG == "roiassign":
            dx[im, ch, self.arg] = dout  # plain assignment drops the sum when two bins/RoIs share an argmax cell
        else:
            np.add.at(dx, (im, ch, self.arg), dout)
        return dx.reshape(N, C, H, W)
