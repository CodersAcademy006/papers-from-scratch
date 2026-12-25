"""float64 central-difference gradcheck of the whole Faster R-CNN (trunk + RPN + RoI pool + head) through BOTH losses at once
(Eq. 1 RPN loss + Fast R-CNN loss, shared trunk gets the sum, which is what approximate joint training does).
Anchor labels/sampling, proposals and RoIs are frozen (they are non-differentiable choices; the paper also stops gradients at the proposal coordinates).
rel = |a-n| / max(|a|,|n|,FLOOR); pass if median rel < TOL per tensor (a worst-case-only criterion false-alarms on ReLU/maxpool kinks).
Then the noise-vs-bug sweep: error against finite-difference step eps for the correct gradient and for 3 injected bugs. A correct gradient gives a
V (truncation ~eps^2 on the right, round-off ~1e-16/eps on the left) bottoming out far below TOL; a bug gives a floor that does not move with eps.
Also isolated checks: RoI pool backward, Eq.2 encode/decode round trip, anchor labelling invariants."""
import json, sys, time, warnings
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import frcnn, roi_pool
from frcnn import Net, rpn_targets, rpn_loss, head_loss, propose_batch, SIZE
from boxes import encode, decode, iou_matrix
from voc_data import build

warnings.filterwarnings("ignore", message=".*in matmul")  # spurious Accelerate FP-flag warnings, results asserted finite
FLOOR, TOL, LAM = 1e-8, 1e-6, 1.5
TOL_SWEEP = 1e-5  # sweep uses 2 random entries per tensor and takes the worst tensor, so one near-kink entry sets the floor; 1e-5 is still 4 orders under every bug
fast = "--fast" in sys.argv
rng = np.random.default_rng(0)

im, bx = build("train", SIZE)
x = im[:2].transpose(0, 3, 1, 2).astype(np.float64) / 255 - 0.5
gts = [np.c_[b[:, :4] * SIZE, b[:, 4]] for b in bx[:2]]

net = Net(1)
for k, P in net.params().items():  # random-init heads are near-zero; widen them so every path (both smooth-L1 branches, softmax) is exercised
    if k.startswith(("r.rcls", "r.rreg", "h.fcc", "h.fcr")):
        P += (0.25 if k.endswith("W") else 0.1) * rng.standard_normal(P.shape)
f = net.features(x); s, d = net.rpn_forward(f)
tl = [rpn_targets(net.anchors, g[:, :4], rng) for g in gts]
props = propose_batch(net, f, post=12)
rois_l, lab_l, tg_l = [], [], []
for n in range(2):  # real proposals plus small and large boxes so RoI bins overlap on the 14x14 map
    extra = np.array([[10, 10, 22, 20], [50, 40, 58, 52], [0, 0, 112, 112], [30, 30, 80, 90]], float)
    r = np.vstack([props[n], extra]); rois_l.append(np.c_[np.full(len(r), n), r])
    lab = rng.integers(0, 21, len(r)); lab_l.append(lab); tg_l.append(rng.normal(0, 0.8, (len(r), 4)) * (lab > 0)[:, None])
rois, lab, tg = np.vstack(rois_l), np.concatenate(lab_l), np.vstack(tg_l)
print(f"rpn positives {[len(t['pos']) for t in tl]}, sampled {[len(t['idx']) for t in tl]}, rois {len(rois)}, fg {int((lab > 0).sum())}")


def loss_only():
    f = net.features(x); s, d = net.rpn_forward(f)
    cl, rg = net.head_forward(f, rois)
    return rpn_loss(s, d, tl, net.rH * net.rW, LAM)[0]["loss"] + head_loss(cl, rg, lab, tg)[0]["loss"]


def analytic():
    f = net.features(x); s, d = net.rpn_forward(f)
    o1, dS, dD = rpn_loss(s, d, tl, net.rH * net.rW, LAM)
    g, df1 = net.rpn_backward(dS, dD)
    cl, rg = net.head_forward(f, rois)
    o2, dc, dr = head_loss(cl, rg, lab, tg)
    gh, df2 = net.head_backward(dc, dr); g.update(gh); g.update(net.trunk_backward(df1 + df2))
    return g, o1["loss"] + o2["loss"]


def rel(a, n):
    return abs(a - n) / max(abs(a), abs(n), FLOOR)


def pick_idx(g, k, i):
    """half the entries are drawn from large-gradient positions: for r.rreg.W and h.fcr.W most entries get exactly zero gradient
    (only positive anchors / foreground classes touch them), so purely random picks compare 0 with 0 and prove nothing"""
    # these are taken from the 30 largest |gradient| entries: finite-difference round-off is ~1e-10/|g|, so tiny-gradient entries show noise, not bugs
    if i % 2 == 0 and (g[k] != 0).any():
        top = np.argsort(-np.abs(g[k]).ravel())[:30]
        return tuple(np.unravel_index(top[rng.integers(0, len(top))], g[k].shape))
    return tuple(rng.integers(0, s) for s in g[k].shape)


def check(g, keys, n_per, eps):
    P = net.params(); res = {}
    for k in keys:
        errs = []
        for i in range(n_per):
            idx = pick_idx(g, k, i); o = P[k][idx]
            P[k][idx] = o + eps; Lp = loss_only()
            P[k][idx] = o - eps; Lm = loss_only(); P[k][idx] = o
            errs.append(rel(g[k][idx], (Lp - Lm) / (2 * eps)))
        res[k] = errs
    return res


ok = True
t0 = time.time()
g, L0 = analytic()
assert np.isfinite(L0)
print("total loss %.4f" % L0)
res = check(g, list(net.params()), 4 if fast else 10, 1e-6)
for k, e in res.items():
    flag = "" if np.median(e) < TOL else "  FAIL"
    ok &= np.median(e) < TOL
    print("%-10s median %.2e max %.2e%s" % (k, np.median(e), max(e), flag))
print("full net: %d tensors, %.0fs" % (len(res), time.time() - t0))

# ---- isolated: RoI pool, Eq.2, anchors
pool = roi_pool.RoIPool(4, 8)
ft = rng.standard_normal((2, 3, 14, 14)); rr = rois[:12]
out = pool.forward(ft, rr); w = rng.standard_normal(out.shape); dx = pool.backward(w)
e = []
for _ in range(40):
    idx = tuple(rng.integers(0, s) for s in ft.shape); o = ft[idx]
    ft[idx] = o + 1e-6; Lp = (pool.forward(ft, rr) * w).sum(); ft[idx] = o - 1e-6; Lm = (pool.forward(ft, rr) * w).sum(); ft[idx] = o
    e.append(rel(dx[idx], (Lp - Lm) / 2e-6))
print("roi_pool backward median %.2e max %.2e" % (np.median(e), max(e))); ok &= np.median(e) < TOL
a = net.anchors[rng.integers(0, len(net.anchors), 50)]; b = a + rng.normal(0, 3, a.shape) * np.array([1, 1, 1, 1])
b[:, 2:] = np.maximum(b[:, 2:], b[:, :2] + 2)
rt = float(np.abs(decode(a, encode(a, b)) - b).max()); print("Eq.2 encode/decode round trip max abs err %.2e" % rt); ok &= rt < 1e-9
inside = (net.anchors[:, 0] >= 0) & (net.anchors[:, 1] >= 0) & (net.anchors[:, 2] <= SIZE) & (net.anchors[:, 3] <= SIZE)
print("anchors %d, inside image %d (cross-boundary ignored in training)" % (len(net.anchors), inside.sum()))
for n, t in enumerate(tl):
    assert inside[t["idx"]].all(), "a cross-boundary anchor was sampled"
    iou = iou_matrix(net.anchors[t["pos"]], gts[n][:, :4]).max(1) if len(t["pos"]) else np.ones(1)
    nn = iou_matrix(net.anchors[t["idx"][t["y"] == 0]], gts[n][:, :4]).max(1)
    print(f"img {n}: pos min IOU {iou.min():.2f} (pos rule: IOU>0.7 or best for a GT), neg max IOU {nn.max():.2f} (<0.3)")
    assert nn.max() < 0.3

# ---- noise vs bug sweep
eps_list = [10.0 ** -k for k in (1, 2, 3, 4, 5, 6, 7, 9, 11)]
sweep_keys = ["t.c0.W", "t.c6.W", "r.rc.W", "r.rcls.W", "r.rreg.W", "h.fc1.W", "h.fcc.W", "h.fcr.W"]
P = net.params(); g0, _ = analytic(); pick = {k: [pick_idx(g0, k, i) for i in range(2)] for k in sweep_keys}


def curve(bug):
    frcnn.BUG = roi_pool.BUG = bug
    g, _ = analytic(); frcnn.BUG = roi_pool.BUG = None
    out = []
    for eps in eps_list:
        worst = []
        for k in sweep_keys:
            errs = []
            for idx in pick[k]:
                o = P[k][idx]; P[k][idx] = o + eps; Lp = loss_only(); P[k][idx] = o - eps; Lm = loss_only(); P[k][idx] = o
                errs.append(rel(g[k][idx], (Lp - Lm) / (2 * eps)))
            worst.append(np.median(errs))
        out.append(float(max(worst)))  # worst tensor so a bug in one tensor is not hidden by the rest
    return out


curves = {}
for name, bug in (("correct", None), ("bug: smooth-L1 grad always linear-in-d", "sl1grad"), ("bug: RPN reg not / Nreg in grad", "nreg"),
                  ("bug: RoI pool grad assigned not summed", "roiassign")):
    if fast and bug not in (None, "roiassign"):
        continue
    curves[name] = curve(bug)
    print("%-42s" % name, " ".join("%.1e" % v for v in curves[name]))
best = {k: min(v) for k, v in curves.items()}
print("best median rel err:", {k: "%.1e" % v for k, v in best.items()})
ok &= best["correct"] < TOL_SWEEP and all(best[k] > 100 * best["correct"] and best[k] > 1e-4 for k in best if k != "correct")

json.dump(dict(per_tensor={k: dict(median=float(np.median(v)), max=float(max(v))) for k, v in res.items()}, eps=eps_list, sweep=curves,
               roi_pool_median=float(np.median(e)), passed=bool(ok)), open("logs/gradcheck.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(13, 6)); ks = list(res)
ax[0].barh(ks, [max(np.median(res[k]), 1e-16) for k in ks], color="#2a7f62"); ax[0].set_xscale("log"); ax[0].axvline(TOL, color="#555", ls="--")
ax[0].set_xlabel("median relative error (log)"); ax[0].set_title("13 Faster R-CNN gradcheck, all tensors (float64, eps 1e-6)"); ax[0].invert_yaxis(); ax[0].tick_params(labelsize=6)
for k, v in curves.items():
    ax[1].loglog(eps_list, np.maximum(v, 1e-16), "o-", label=k)
ax[1].axhline(TOL_SWEEP, color="#555", ls="--"); ax[1].set_xlabel("finite-difference step eps"); ax[1].set_ylabel("worst-tensor median relative error")
ax[1].set_title("noise vs bug: V-shape = noise, flat floor = bug"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=130)
print("PASS" if ok else "FAIL"); raise SystemExit(0 if ok else 1)
