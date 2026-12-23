import time, numpy as np
from yolo_net import YOLO
from yolo_utils import encode
from yolo_loss import yolo_loss
from voc_data import build
im, bx = build("train", 112)
net = YOLO(0); n = 16
x = im[:n].transpose(0,3,1,2).astype(np.float64)/255-0.5
obj, box, cls, drop, tot = encode(bx)
print("collision drops over train", drop, "of", tot)
t=time.time(); p = net.forward(x, True, np.random.default_rng(0)); t1=time.time()
L,d,parts,_ = yolo_loss(p, obj[:n], box[:n], cls[:n]); g = net.backward(d); t2=time.time()
print("fwd %.2fs bwd %.2fs per batch of %d, loss/img %.2f"%(t1-t,t2-t1,n,L/n), parts)
print("params", sum(v.size for v in net.params().values()))
