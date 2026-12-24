"""Checks for the numpy GPT-2, float64, tiny dims, 2 layers, causal mask, tied output, pre-LN and post-LN.
1. finite-difference gradcheck of every tensor (median relative error per tensor, absolute floor), pre and post LN.
2. noise vs bug: error at several eps (truncation ~eps^2 falls, roundoff ~1/eps rises, a real bug stays flat) + negative controls (gelu / scale / tie / skip) that must FAIL.
3. no future leakage, numerically: (a) change the token at position t -> logits at positions < t identical (exactly 0.0 difference), positions >= t change (sanity);
   (b) gradient of the loss at position i w.r.t. the embedding of every token j > i is exactly 0. Negative control BUG=nomask must show leakage in both.
4. byte-level BPE round trip on text with multi-byte unicode.
usage: python test_gradcheck.py [eps ...]"""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # Accelerate raises spurious FP flags
import gpt2 as M
floor = 1e-8
def setup(ln, seed=3):
    rng = np.random.default_rng(1); V, Bn, T, d = 17, 3, 7, 8; cfg = dict(d=d, h=2, L=2, drop=0.0, ln=ln); P = M.init(V, d, 2, 16, 2, maxlen=T, seed=seed, dtype=np.float64)
    for k in P: P[k] = P[k] + rng.standard_normal(P[k].shape) * 0.3  # keep LN/attention away from degenerate init
    return rng, cfg, P, rng.integers(0, V, (Bn, T)), rng.integers(0, V, (Bn, T))
def run(eps, ln="pre", verbose=True):
    rng, cfg, P, ids, tgt = setup(ln); f = lambda: M.loss_grads(P, cfg, ids, tgt, None, False)[0]; G = M.loss_grads(P, cfg, ids, tgt)[1]; worst = 0; meds = []
    for k in P:
        flat = P[k].reshape(-1); idx = rng.choice(flat.size, min(30, flat.size), replace=False); errs = []; fdmax = 0.0
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp = f(); flat[i] = o - eps; lm = f(); flat[i] = o
            g = G[k].reshape(-1)[i]; n = (lp - lm) / (2 * eps); fdmax = max(fdmax, abs(n)); errs.append(abs(g - n) / max(floor, abs(g) + abs(n)))
        if k.endswith(".bk") or (ln == "post" and k.startswith("lnf")):  # zero-gradient tensors: softmax is shift-invariant (bk), final LN unused in post-LN
            errs = [0.0 if np.abs(G[k]).max() < 1e-12 and fdmax < 1e-8 else 1.0]
        m = float(np.median(errs)); meds.append(m); worst = max(worst, m)
        if verbose: print(f"{k:12s} median {m:.2e} max {max(errs):.2e}", "OK" if m < 1e-5 else "FAIL")
    return worst, float(np.median(meds)), len(P)
def leak():
    rng, cfg, P, ids, tgt = setup("pre"); T = ids.shape[1]; lg0 = M.logits_of(P, cfg, ids)[0]; out = []
    for t in range(1, T):
        i2 = ids.copy(); i2[:, t] = (i2[:, t] + 1) % 17; lg1 = M.logits_of(P, cfg, i2)[0]
        out.append((float(np.abs(lg1[:, :t] - lg0[:, :t]).max()), float(np.abs(lg1[:, t:] - lg0[:, t:]).max())))
    past = max(o[0] for o in out); fut = min(o[1] for o in out)
    # (b) grad of loss at ONE position i wrt token-embedding rows used only by positions j > i: build ids so that position j>i holds a token id absent elsewhere
    ids2 = np.array([[0, 1, 2, 3, 4, 5, 6]]); tgt2 = np.zeros((1, 7), int); worst = 0.0; best_pos = 1e9
    for i in range(6):
        w = np.zeros((1, 7)); w[0, i] = 1.0; lg, xf, cache = M.logits_of(P, cfg, ids2)
        pr = np.exp(lg - lg.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True); dl = pr.copy(); dl[0, np.arange(7), tgt2[0]] -= 1; dl *= w[..., None]  # only position i contributes
        Gd = {k: np.zeros_like(v) for k, v in P.items()}; Gd["tok"] += dl.reshape(7, -1).T @ xf.reshape(7, -1); M.backward(dl @ P["tok"], P, cfg, cache, Gd)
        # token ids 0..6 are each used once, at position id; rows j>i only get gradient through the output side (tied embedding), subtract it
        out_side = dl.reshape(7, -1).T @ xf.reshape(7, -1); inp = Gd["tok"] - out_side; worst = max(worst, float(np.abs(inp[i + 1:7]).max())); best_pos = min(best_pos, float(np.abs(inp[:i + 1]).max()))
    return past, fut, worst, best_pos
def bpe_roundtrip():
    import data as D
    txt = "The café cost 12 dollars; Zoë said “hello” — 日本語 ☃ !!  \n\n x\n" * 30; tk = D.BBPE(D.learn(txt, 40)); ids = tk.encode(txt); return tk.decode(ids) == txt, len(txt.encode()) / len(ids)
if __name__ == "__main__":
    eps_list = [float(a) for a in sys.argv[1:]] or [1e-3, 1e-5, 1e-7]; bad = 0
    for ln in ("pre", "post"):
        print(f"== main check, eps=1e-6, ln={ln}"); w, _, n = run(1e-6, ln); bad += w >= 1e-5; print(f"{n} tensors, worst median {w:.2e}", "ALL OK" if w < 1e-5 else "FAILED")
    print("== noise vs bug: error at several eps (truncation ~eps^2 falls, roundoff ~1/eps rises, a real bug stays flat)")
    for e in eps_list: w, m, _ = run(e, verbose=False); print(f"eps {e:.0e}: worst median {w:.2e}, median of medians {m:.2e}")
    for b in ("scale", "gelu", "tie"):
        M.BUG = b; wb, _, _ = run(1e-6, verbose=False); M.BUG = None; print(f"== negative control BUG={b}: worst median {wb:.2e}", "caught" if wb > 1e-3 else "NOT CAUGHT"); bad += wb <= 1e-3
    for ln in ("pre", "post"):
        M.BUG = "skip"; wb, _, _ = run(1e-6, ln, verbose=False); M.BUG = None; print(f"== negative control BUG=skip (residual gradient dropped), ln={ln}: worst median {wb:.2e}", "caught" if wb > 1e-3 else "NOT CAUGHT"); bad += wb <= 1e-3
    print("== causal mask, no future leakage"); past, fut, gworst, gpos = leak(); print(f"max |logit change| at positions < t when token t changes: {past:.1e} (must be 0.0); positions >= t change by at least {fut:.1e} (sanity, must be > 0)")
    print(f"max |d loss_i / d embedding of token at j>i| : {gworst:.1e} (must be 0.0); same for j<=i: {gpos:.1e} (sanity, must be > 0)"); bad += not (past == 0.0 and fut > 1e-6 and gworst == 0.0 and gpos > 1e-9)
    M.BUG = "nomask"; pb, _, gb, _ = leak(); M.BUG = None; print(f"== negative control BUG=nomask: past change {pb:.1e}, future-token grad {gb:.1e}", "caught" if pb > 1e-6 and gb > 1e-9 else "NOT CAUGHT"); bad += not (pb > 1e-6 and gb > 1e-9)
    ok, bpt = bpe_roundtrip(); print(f"== byte-level BPE round trip on unicode text: {'OK' if ok else 'FAILED'} ({bpt:.2f} bytes/token)"); bad += not ok
    print("RESULT", "FAILED" if bad else "PASS"); sys.exit(int(bad))
