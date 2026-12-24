"""float64 gradient check of the CLIP loss (incl. learned temperature) and of the whole model: conv encoder, BN, GAP, image projection,
causal text transformer, EOS pooling, text projection, embedding. Real CIFAR-10 images + their real captions. Writes logs/gradcheck.{log,json}, figures/gradcheck_summary.png.
Exit code 1 if any real check fails or a negative control is not caught."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simclr as S, clip as C, transformer18 as T18
from layers import BN
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f"{HERE}/logs", exist_ok=True); os.makedirs(f"{HERE}/figures", exist_ok=True)
LOG = open(f"{HERE}/logs/gradcheck.log", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

EPS = [1e-4, 1e-5, 1e-6]; TOL = 1e-6; FLOOR = 1e-8
rel = lambda a, n: abs(a - n) / max(abs(a) + abs(n), FLOOR)   # absolute floor so entries with ~0 gradient do not blow up the ratio


def make_batch(n=6, size=16, seed=0):
    xtr, ytr = S.load_cifar()[:2]; rng = np.random.default_rng(seed); ix = rng.choice(len(xtr), n, replace=False)
    x = S.augment(xtr[ix], rng, "crop").astype(np.float64)[:, :, :size, :size]; ids, eos = C.encode_text(C.sample_captions(ytr[ix], rng)); return x, ids, eos


def make_model():
    m = C.CLIP(np.random.default_rng(1), (4, 6, 6), d=16, heads=2, ff=24, L=2, e=8, dtype=np.float64)
    r = np.random.default_rng(2)
    for _, p, _, _ in m.params():   # non-trivial BN / LN / bias values, so no dead channel and every 1-D tensor is checked at a non-default point
        if p.ndim == 1 and p.size > 1: p += r.standard_normal(p.shape) * 0.1
    return m


def loss_fn(m, x, ids, eos):
    def f(grad=True):
        m.zero_grad(); zi = m.image_forward(x, True); zt = m.text_forward(ids, eos); l, dzi, dzt, dls = C.clip_loss(zi, zt, m.P["ls"][0])
        if grad: m.G["ls"][0] += dls; m.image_backward(dzi); m.text_backward(dzt)
        return l
    return f


def check_entries(f, params, rng, per=6):
    f(); out = {}; snap = {name: gd[k].copy() for name, _, gd, k in params}   # f(grad=False) zeroes the grads, so snapshot first
    for name, p, gd, k in params:
        g = snap[name]; errs = []
        for j in rng.choice(p.size, min(per, p.size), replace=False):
            ix = np.unravel_index(j, p.shape); old = p[ix]; best = 1e9
            for e in EPS:
                p[ix] = old + e; lp = f(grad=False); p[ix] = old - e; lm = f(grad=False); p[ix] = old
                best = min(best, rel(g[ix], (lp - lm) / (2 * e)))   # best over eps: a ReLU kink can straddle one eps; a real bug stays large at all of them
            errs.append(best)
        out[name] = errs
    return out


def model_check(rng):
    x, ids, eos = make_batch(); m = make_model(); f = loss_fn(m, x, ids, eos)
    res = check_entries(f, m.params(), rng); allerr = np.array([e for v in res.values() for e in v])
    P(f"[full model] {len(allerr)} entries over {len(res)} tensors, median rel err {np.median(allerr):.2e}, max {allerr.max():.2e}, pass={allerr.max() < TOL}")
    for k, v in res.items(): P(f"    {k:28s} median {np.median(v):.2e} max {max(v):.2e}")
    return res, bool(allerr.max() < TOL)


def loss_check(rng):
    zi, zt = rng.standard_normal((7, 5)), rng.standard_normal((7, 5)); ls = 1.3; l, dzi, dzt, dls = C.clip_loss(zi, zt, ls); errs = []
    for A, dA in ((zi, dzi), (zt, dzt)):
        for ix in np.ndindex(*A.shape):
            best = 1e9
            for e in EPS:
                A[ix] += e; lp = C.clip_loss(zi, zt, ls)[0]; A[ix] -= 2 * e; lm = C.clip_loss(zi, zt, ls)[0]; A[ix] += e; best = min(best, rel(dA[ix], (lp - lm) / (2 * e)))
            errs.append(best)
    lsr = min(rel(dls, (C.clip_loss(zi, zt, ls + e)[0] - C.clip_loss(zi, zt, ls - e)[0]) / (2 * e)) for e in EPS)
    P(f"[loss alone] {len(errs)} entries (zi, zt), median {np.median(errs):.2e}, max {max(errs):.2e}; d/d(log scale) rel err {lsr:.2e}; pass={max(errs) < TOL and lsr < TOL}")
    return max(errs) < TOL and lsr < TOL, max(errs + [lsr])


def eps_sweep(which="conv", n=12):
    """median relative error over n entries of one tensor, eps 1e-1..1e-10 (a correct gradient is a V in eps, a bug stays flat)"""
    rng = np.random.default_rng(5); x, ids, eos = make_batch(); m = make_model(); f = loss_fn(m, x, ids, eos); f()
    name, p, gd, k = m.params()[0] if which == "conv" else [q for q in m.params() if q[0] == "t0.sa.Wq"][0]; g = gd[k].copy(); sel = rng.choice(p.size, n, replace=False); out = {}
    for e in [10.0 ** -i for i in range(1, 11)]:
        errs = []
        for j in sel:
            ix = np.unravel_index(j, p.shape); old = p[ix]; p[ix] = old + e; lp = f(grad=False); p[ix] = old - e; lm = f(grad=False); p[ix] = old
            errs.append(rel(g[ix], (lp - lm) / (2 * e)))
        out[e] = float(np.median(errs))
    return out


# ---- deliberately broken backwards for the negative controls (each returns an undo function)
def patch_loss(mode):
    orig = C.clip_loss
    def bad(zi, zt, ls, stats=False):
        l, dzi, dzt, dls = orig(zi, zt, ls)
        if mode == "no_t2i_term":   # keep only the image->text half of the gradient
            N = len(zi); sc = np.exp(ls); ni = np.linalg.norm(zi, axis=1, keepdims=True); nt = np.linalg.norm(zt, axis=1, keepdims=True); ui, ut = zi / ni, zt / nt
            Lg = sc * ui @ ut.T; Pr = np.exp(Lg - Lg.max(1, keepdims=True)); Pr /= Pr.sum(1, keepdims=True); Pr[np.arange(N), np.arange(N)] -= 1; dC = Pr / N * sc
            dui, dut = dC @ ut, dC.T @ ui; dzi = (dui - ui * (ui * dui).sum(1, keepdims=True)) / ni; dzt = (dut - ut * (ut * dut).sum(1, keepdims=True)) / nt
        if mode == "no_l2norm_scale": dzi, dzt = dzi * np.linalg.norm(zi, axis=1, keepdims=True) ** 2, dzt * np.linalg.norm(zt, axis=1, keepdims=True) ** 2
        return l, dzi, dzt, dls
    C.clip_loss = bad; return lambda: setattr(C, "clip_loss", orig)

def patch_bn():
    orig = BN.backward
    def bad(s_, dy):
        ax, sh = s_.ax, s_.sh; s_.g["gamma"] = (dy * s_.xh).sum(ax); s_.g["beta"] = dy.sum(ax); return dy * s_.p["gamma"].reshape(sh) * s_.inv.reshape(sh)
    BN.backward = bad; return lambda: setattr(BN, "backward", orig)

def patch_attn():
    T18.BUG = True; return lambda: setattr(T18, "BUG", False)

def patch_pool():
    """text backward routes the gradient to position 0 instead of the EOS position"""
    orig = C.CLIP.text_backward
    def bad(s_, dt): s_.tc = (s_.tc[0], np.zeros_like(s_.tc[1]), *s_.tc[2:]); return orig(s_, dt)
    C.CLIP.text_backward = bad; return lambda: setattr(C.CLIP, "text_backward", orig)


if __name__ == "__main__":
    rng = np.random.default_rng(0); ok = True; R = {}
    p_, e_ = loss_check(rng); ok &= p_; R["loss_alone_max"] = e_
    res, p_ = model_check(rng); ok &= p_; R["model"] = {k: max(v) for k, v in res.items()}
    sweeps = {"conv": eps_sweep("conv"), "text_Wq": eps_sweep("text")}; R["eps_sweep_real"] = {k: {str(e): v for e, v in s.items()} for k, s in sweeps.items()}
    for k, s in sweeps.items(): P(f"eps sweep real backward ({k}):", {f"{e:.0e}": f"{v:.1e}" for e, v in s.items()})
    ctrl = {}
    for name, patch, which in (("no_t2i_term", lambda: patch_loss("no_t2i_term"), "conv"), ("no_l2norm_scale", lambda: patch_loss("no_l2norm_scale"), "conv"),
                               ("bn_without_mean_terms", patch_bn, "conv"), ("attention_without_1_over_sqrt_dk", patch_attn, "text"), ("pool_grad_at_wrong_position", patch_pool, "text")):
        undo = patch(); sw = eps_sweep(which); undo(); ctrl[name] = sw; R["eps_sweep_" + name] = {str(k): v for k, v in sw.items()}
        floor = min(sw.values()); fails = floor > 1e-3
        P(f"negative control {name} (sweep on {which}): best median rel err over eps = {floor:.2e}, detected={fails}", {f"{e:.0e}": f"{v:.1e}" for e, v in sw.items()}); ok &= fails
    R["all_pass"] = bool(ok); json.dump(R, open(f"{HERE}/logs/gradcheck.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5)); es = list(sweeps["conv"])
    ax[0].loglog(es, [sweeps["conv"][e] for e in es], "o-", label="real backward (conv W)", lw=2); ax[0].loglog(es, [sweeps["text_Wq"][e] for e in es], "s-", label="real backward (text Wq)", lw=2)
    for n_, sw in ctrl.items(): ax[0].loglog(es, [sw[e] for e in es], "x--", label="broken: " + n_)
    ax[0].set_xlabel("eps"); ax[0].set_ylabel("median relative error"); ax[0].set_title("eps sweep: real backward vs negative controls", fontsize=9); ax[0].legend(fontsize=6); ax[0].grid(alpha=.3)
    nm = list(R["model"]); ax[1].barh(range(len(nm)), [R["model"][k] for k in nm]); ax[1].set_xscale("log"); ax[1].set_yticks(range(len(nm))); ax[1].set_yticklabels(nm, fontsize=5)
    ax[1].axvline(TOL, color="r", ls=":"); ax[1].set_title("max rel error per parameter tensor", fontsize=9); plt.tight_layout(); plt.savefig(f"{HERE}/figures/gradcheck_summary.png", dpi=130)
    P("ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
