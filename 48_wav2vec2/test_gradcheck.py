"""Finite-difference check of every parameter tensor of the pretraining loss and of the classification loss. float64, tiny dims, central differences,
median relative error per tensor with an absolute floor. Gumbel noise, masks and distractors are fixed by the seed, so the loss is a deterministic function of the params.
Three views of the pretraining loss: 'soft' (forward uses softmax), 'ste' (y = hard_ref + softmax - softmax_ref, whose true derivative at the base point IS the
straight-through gradient used in training), and the cls loss. Then an eps sweep (truncation falls, roundoff rises, a bug stays flat) and negative controls.
usage: python test_gradcheck.py"""
import sys, json, numpy as np
import w2v as W, transformer18 as T18
floor = 1e-8; L_IN = 1000   # 1000 samples -> 5 frames
CFG = dict(C=4, d=8, h=2, ff=16, L=2, G=2, V=3, dq=8, K=3, kappa=0.5, alpha=0.5, pm=0.4, M=2, drop=0.0)

def setup(seed=3):
    r = np.random.default_rng(1); P = W.init(CFG, seed=seed, dtype=np.float64)
    for k in P: P[k] = P[k] + r.standard_normal(P[k].shape) * 0.2   # keep LN / gelu / attention away from degenerate init
    P["head.W"] = r.standard_normal((CFG["d"], 5)) * 0.5; P["head.b"] = r.standard_normal(5) * 0.1
    X = r.standard_normal((3, L_IN)) * 0.3; y = np.array([0, 3, 4]); return P, X, y

def check(P, f, G, eps, keys=None, verbose=False, nent=20):
    rng = np.random.default_rng(5); meds = {}; worst = 0
    for k in (keys or P):
        flat = P[k].reshape(-1); idx = rng.choice(flat.size, min(nent, flat.size), replace=False); errs = []
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp = f(); flat[i] = o - eps; lm = f(); flat[i] = o
            g = G[k].reshape(-1)[i]; n = (lp - lm) / (2 * eps); errs.append(abs(g - n) / max(floor, abs(g) + abs(n)))
        meds[k] = float(np.median(errs)); worst = max(worst, meds[k])
        if verbose: print(f"{k:14s} median {meds[k]:.2e} max {max(errs):.2e}", "OK" if meds[k] < 1e-5 else "FAIL")
    return worst, meds

def run_pre(eps, mode, verbose=False, tau=0.7):
    P, X, _ = setup(); _, aux0, _ = W.loss_grads(P, CFG, X, 11, tau, grad=False, mode="hard"); ref = (aux0["hard"], aux0["ys"])
    _, _, G = W.loss_grads(P, CFG, X, 11, tau, mode=mode, ref=ref)
    keys = [k for k in P if not k.startswith("head")]
    f = lambda: W.loss_grads(P, CFG, X, 11, tau, grad=False, mode=mode, ref=ref)[0]
    return check(P, f, G, eps, keys, verbose) + (len(keys),)
def run_cls(eps, verbose=False):
    P, X, y = setup(); _, _, G = W.cls_loss_grads(P, CFG, X, y)
    keys = [k for k in P if k.startswith(("conv", "fln", "fproj", "e0", "e1", "head"))]
    f = lambda: W.cls_loss_grads(P, CFG, X, y, grad=False)[0]
    return check(P, f, G, eps, keys, verbose) + (len(keys),)

if __name__ == "__main__":
    bad = 0; out = {}
    P, _, _ = setup(); _, _, G = W.loss_grads(P, CFG, setup()[1], 11, 0.7, mode="soft")
    print("sanity: frames", W.frames_out(L_IN), "; grads nonzero for all pretraining tensors:", all(np.abs(G[k]).max() > 0 for k in G if not k.startswith("head")))
    for name, fn in [("pretrain soft", lambda e, v: run_pre(e, "soft", v)), ("pretrain ste (training gradient)", lambda e, v: run_pre(e, "ste", v)), ("classification", run_cls)]:
        print(f"== {name}, eps=1e-6"); w, meds, n = fn(1e-6, True); out[name] = dict(worst_median=w, n_tensors=n, medians=meds)
        print(f"{n} tensors, worst median {w:.2e}", "ALL OK" if w < 1e-5 else "FAILED"); bad += w >= 1e-5
    print("== noise vs bug: worst median at several eps (truncation ~eps^2 falls, roundoff ~1/eps rises, a bug stays flat)")
    sweep = {}
    for e in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
        sweep[e] = [run_pre(e, "ste")[0], run_cls(e)[0]]; print(f"eps {e:.0e}: pretrain-ste {sweep[e][0]:.2e}  cls {sweep[e][1]:.2e}")
    out["eps_sweep"] = {str(k): v for k, v in sweep.items()}
    print("== negative controls (must FAIL, i.e. worst median > 1e-3)")
    ctl = {}
    for name, setter in [("gumbel backward without 1/tau", lambda v: setattr(W, "BUG", "tau" if v else "")),
                         ("cosine backward without norm term", lambda v: setattr(W, "BUG", "cos" if v else "")),
                         ("diversity gradient sign flipped", lambda v: setattr(W, "BUG", "div" if v else "")),
                         ("attention backward without 1/sqrt(dk)", lambda v: setattr(T18, "BUG", bool(v)))]:
        setter(True); wb = run_pre(1e-6, "ste")[0]; setter(False); ctl[name] = wb
        print(f"{name}: worst median {wb:.2e}", "caught" if wb > 1e-3 else "NOT CAUGHT"); bad += wb <= 1e-3
    out["negative_controls"] = ctl
    import os; os.makedirs("logs", exist_ok=True); json.dump(out, open("logs/gradcheck.json", "w"), indent=1)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4)); es = list(sweep)
        ax[0].loglog(es, [sweep[e][0] for e in es], "o-", label="pretrain (ste)"); ax[0].loglog(es, [sweep[e][1] for e in es], "s-", label="classification")
        ax[0].set_xlabel("eps"); ax[0].set_ylabel("worst per-tensor median rel. error"); ax[0].set_title("eps sweep: V shape = noise, flat = bug"); ax[0].legend()
        ks = [k for k in out["pretrain ste (training gradient)"]["medians"]]; ax[1].semilogy(range(len(ks)), [max(out["pretrain ste (training gradient)"]["medians"][k], 1e-12) for k in ks], ".")
        ax[1].axhline(1e-5, c="r", ls="--"); ax[1].set_title(f"per-tensor median error, {len(ks)} pretraining tensors"); ax[1].set_xlabel("tensor index")
        ax[2].bar(range(len(ctl)), list(ctl.values()), color="tab:red"); ax[2].set_yscale("log"); ax[2].axhline(1e-5, c="g", ls="--", label="pass threshold"); ax[2].axhline(1e-3, c="k", ls=":", label="caught above")
        ax[2].set_xticks(range(len(ctl))); ax[2].set_xticklabels(["tau", "cos", "div", "attn"]); ax[2].set_title("negative controls (bug injected)"); ax[2].legend()
        os.makedirs("figures", exist_ok=True); plt.tight_layout(); plt.savefig("figures/gradcheck_summary.png", dpi=110)
    except Exception as e: print("plot skipped", e)
    print("RESULT", "FAILED" if bad else "PASS"); sys.exit(int(bad))
