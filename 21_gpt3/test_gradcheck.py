"""Checks for the numpy GPT-3 (GPT-2 + alternating dense / locally banded attention), float64, tiny dims, 2 layers, tied output, pre-LN.
1. finite-difference gradcheck of every tensor (median relative error per tensor, absolute floor) for attn = dense, alt (layer 0 dense, layer 1 banded), band (both banded).
2. noise vs bug: error at several eps (truncation ~eps^2 falls, roundoff ~1/eps rises, a real bug stays flat) for banded attention + negative controls that must FAIL:
   bandstale (backward uses the unbanded attention), scale, gelu, skip.
3. band structure, numerically: (a) attention weights are exactly 0 outside the band and rows sum to 1; (b) win >= T gives logits identical to dense; (c) receptive field: with L banded layers,
   changing the token at distance > L*(win-1) behind changes the logit by exactly 0.0, within that distance it changes (sanity). Negative control BUG=noband must break (c).
4. no future leakage for dense and alt (as in 20_gpt2): changing token t leaves logits at positions < t identical.
usage: python test_gradcheck.py [eps ...]"""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore", message=".*encountered in matmul")  # Accelerate raises spurious FP flags
import gpt3 as M
floor = 1e-8; V = 17
def setup(attn, win=3, L=2, T=8, seed=3):
    rng = np.random.default_rng(1); Bn, d = 3, 8; cfg = dict(d=d, h=2, L=L, drop=0.0, ln="pre", attn=attn, win=win); P = M.init(V, d, 2, 16, L, maxlen=T, seed=seed, dtype=np.float64)
    for k in P: P[k] = P[k] + rng.standard_normal(P[k].shape) * 0.3  # keep LN/attention away from degenerate init
    return rng, cfg, P, rng.integers(0, V, (Bn, T)), rng.integers(0, V, (Bn, T))
def run(eps, attn, verbose=True):
    rng, cfg, P, ids, tgt = setup(attn); f = lambda: M.loss_grads(P, cfg, ids, tgt, None, False)[0]; G = M.loss_grads(P, cfg, ids, tgt)[1]; worst = 0; meds = []
    for k in P:
        flat = P[k].reshape(-1); idx = rng.choice(flat.size, min(30, flat.size), replace=False); errs = []; fdmax = 0.0
        for i in idx:
            o = flat[i]; flat[i] = o + eps; lp = f(); flat[i] = o - eps; lm = f(); flat[i] = o
            g = G[k].reshape(-1)[i]; n = (lp - lm) / (2 * eps); fdmax = max(fdmax, abs(n)); errs.append(abs(g - n) / max(floor, abs(g) + abs(n)))
        if k.endswith(".bk"): errs = [0.0 if np.abs(G[k]).max() < 1e-12 and fdmax < 1e-8 else 1.0]  # softmax is shift-invariant in k's bias: zero gradient
        m = float(np.median(errs)); meds.append(m); worst = max(worst, m)
        if verbose: print(f"{k:12s} median {m:.2e} max {max(errs):.2e}", "OK" if m < 1e-5 else "FAIL")
    return worst, float(np.median(meds)), len(P)
def band_checks():
    rng, cfg, P, ids, tgt = setup("band", win=3, T=8); lg, xf, cache = M.logits_of(P, cfg, ids); T = ids.shape[1]; out = {}
    ii, jj = np.indices((T, T)); inband = (jj <= ii) & (ii - jj < 3); amax_out = 0.0; rowerr = 0.0
    for c in cache[2]:
        a = c[1][4]; amax_out = max(amax_out, float(a[..., ~inband].max())); rowerr = max(rowerr, float(np.abs(a.sum(-1) - 1).max()))
    out["a_outside_band"] = amax_out; out["row_sum_err"] = rowerr
    lw = M.logits_of(P, {**cfg, "win": T}, ids)[0]; ld = M.logits_of(P, {**cfg, "attn": "dense"}, ids)[0]; out["win_ge_T_vs_dense"] = float(np.abs(lw - ld).max()); out["band_vs_dense"] = float(np.abs(lg - ld).max())
    return out
def receptive(L, win=3, T=12):
    rng, cfg, P, ids, tgt = setup("band", win=win, L=L, T=T); lg0 = M.logits_of(P, cfg, ids)[0]; far = []; near = []; R = L * (win - 1)  # token j reaches position i iff i-j <= R
    for j in range(T - 1):
        i2 = ids.copy(); i2[:, j] = (i2[:, j] + 1) % V; d = np.abs(M.logits_of(P, cfg, i2)[0] - lg0).max(0).max(-1)  # (T,) change per position
        for i in range(j, T): (near if i - j <= R else far).append(float(d[i]))
    return max(far), min(near), R
def leak(attn):
    rng, cfg, P, ids, tgt = setup(attn); T = ids.shape[1]; lg0 = M.logits_of(P, cfg, ids)[0]; out = []
    for t in range(1, T):
        i2 = ids.copy(); i2[:, t] = (i2[:, t] + 1) % V; lg1 = M.logits_of(P, cfg, i2)[0]; out.append((float(np.abs(lg1[:, :t] - lg0[:, :t]).max()), float(np.abs(lg1[:, t:] - lg0[:, t:]).max())))
    return max(o[0] for o in out), min(o[1] for o in out)
def bpe_roundtrip():
    import data as D
    txt = "The café cost 12 dollars; Zoë said “hello” — 日本語 ☃ !!  \n\n x\n" * 30; tk = D.BBPE(D.learn(txt, 40)); ids = tk.encode(txt); return tk.decode(ids) == txt, len(txt.encode()) / len(ids)
if __name__ == "__main__":
    eps_list = [float(a) for a in sys.argv[1:]] or [1e-3, 1e-5, 1e-7]; bad = 0
    for at in ("dense", "alt", "band"):
        print(f"== main check, eps=1e-6, attn={at}"); w, _, n = run(1e-6, at, at != "dense"); bad += w >= 1e-5; print(f"{n} tensors, worst median {w:.2e}", "ALL OK" if w < 1e-5 else "FAILED")
    print("== noise vs bug (banded attention, attn=alt and band): error at several eps (truncation ~eps^2 falls, roundoff ~1/eps rises, a real bug stays flat)")
    for e in eps_list:
        wa, ma, _ = run(e, "alt", False); wb, mb, _ = run(e, "band", False); print(f"eps {e:.0e}: alt worst median {wa:.2e} (median of medians {ma:.2e}) | band worst median {wb:.2e} (median of medians {mb:.2e})")
    for b, at in (("bandstale", "alt"), ("bandstale", "band"), ("scale", "alt"), ("gelu", "alt"), ("skip", "alt")):
        M.BUG = b; wb, _, _ = run(1e-6, at, False); M.BUG = None; print(f"== negative control BUG={b} attn={at}: worst median {wb:.2e}", "caught" if wb > 1e-3 else "NOT CAUGHT"); bad += wb <= 1e-3
    o = band_checks(); print("== band structure:", {k: f"{v:.1e}" for k, v in o.items()})
    ok = o["a_outside_band"] == 0.0 and o["row_sum_err"] < 1e-12 and o["win_ge_T_vs_dense"] == 0.0 and o["band_vs_dense"] > 1e-6; print("   attention exactly 0 outside the band, rows sum to 1, win>=T == dense exactly, band != dense:", "OK" if ok else "FAILED"); bad += not ok
    for L in (1, 2):
        far, near, R = receptive(L); print(f"== receptive field, {L} banded layer(s), win 3 -> reach {R}: max change at distance > {R}: {far:.1e} (must be 0.0), min change at distance <= {R}: {near:.1e} (sanity, must be > 0)"); bad += not (far == 0.0 and near > 1e-9)
    M.BUG = "noband"; far, near, R = receptive(1); M.BUG = None; print(f"== negative control BUG=noband: change beyond the band {far:.1e}", "caught" if far > 1e-9 else "NOT CAUGHT"); bad += far <= 1e-9
    for at in ("dense", "alt"):
        past, fut = leak(at); print(f"== causal, attn={at}: max |logit change| at positions < t when token t changes: {past:.1e} (must be 0.0); at >= t: {fut:.1e} (sanity, > 0)"); bad += not (past == 0.0 and fut > 1e-6)
    ok, bpt = bpe_roundtrip(); print(f"== byte-level BPE round trip on unicode text: {'OK' if ok else 'FAILED'} ({bpt:.2f} bytes/token)"); bad += not ok
    print("RESULT", "FAILED" if bad else "PASS"); sys.exit(int(bad))
