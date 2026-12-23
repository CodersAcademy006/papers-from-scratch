"""VOC 2007 loader: decode JPEG + parse XML, squash-resize to SxS input (the paper
resizes to a fixed square, Fig.1), cache as npz. Decoding a JPEG is not the paper's
mechanism, so PIL is used for it; everything from the network on is numpy."""
import os, re, sys
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "data", "VOCdevkit", "VOC2007")
CLASSES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
           "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
           "train", "tvmonitor"]


def parse(img_id):
    t = open(f"{ROOT}/Annotations/{img_id}.xml").read()
    W, H = (int(v) for v in re.findall(r"<(?:width|height)>(\d+)", t)[:2])
    boxes = []
    for o in re.findall(r"<object>.*?</object>", t, re.S):
        name = re.search(r"<name>(\w+)", o).group(1)
        diff = int(re.search(r"<difficult>(\d)", o).group(1))
        # person objects also hold <part> boxes (head/hand/foot); take the object's own bndbox only
        bb = re.search(r"</difficult>.*?<bndbox>(.*?)</bndbox>", o, re.S) or re.search(r"<bndbox>(.*?)</bndbox>", o, re.S)
        x0, y0, x1, y1 = (float(re.search(rf"<{k}>(\d+)", bb.group(1)).group(1)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append([x0 / W, y0 / H, x1 / W, y1 / H, CLASSES.index(name), diff])
    return W, H, np.array(boxes, dtype=np.float64).reshape(-1, 6)


def build(split, size):
    """returns images uint8 (N,size,size,3) and list of (K,6) arrays [x0,y0,x1,y1,cls,difficult]
    in normalised coordinates"""
    cache = os.path.join(os.path.dirname(__file__), "data", f"voc07_{split}_{size}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["imgs"], list(z["boxes"])
    ids = [l.strip() for l in open(f"{ROOT}/ImageSets/Main/{split}.txt")]
    imgs = np.empty((len(ids), size, size, 3), dtype=np.uint8)
    boxes = []
    for k, i in enumerate(ids):
        imgs[k] = np.asarray(Image.open(f"{ROOT}/JPEGImages/{i}.jpg").convert("RGB").resize((size, size), Image.BILINEAR))
        boxes.append(parse(i)[2])
        if k % 500 == 0:
            print(split, k, len(ids), flush=True)
    b = np.empty(len(boxes), dtype=object)
    for k, v in enumerate(boxes):
        b[k] = v
    np.savez(cache, imgs=imgs, boxes=b)
    return imgs, boxes


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 112
    for s in ("train", "val"):
        im, bx = build(s, size)
        print(s, im.shape, sum(len(b) for b in bx), "boxes")
