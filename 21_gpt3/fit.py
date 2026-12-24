"""Aggregate logs/*.json of the ladder into the scaling-law fit, tables and figures. usage: python fit.py [logs_dir] [figures_dir] [--suffix _smoke] [--wandb]
Power law (paper Fig 3.1 form) loss = a * N^-alpha + c with N = non-embedding parameters, fitted per attention variant on runs that finished their full token budget.
5 points cannot pin 3 parameters, so: c is scanned on a grid in [0, min loss) and (a, alpha) solved by least squares in log space for each c; the SSE-best c is the point estimate;
a PARAMETRIC bootstrap redraws the 5 losses with noise sigma (pooled std over replicate seeds of the same config, else a stated fallback) and refits, giving a spread for alpha and c.
The c = 0 pure power law (2 parameters, 3 dof) is reported next to it. The spread is only the seed noise, it does not include the error of choosing this functional form."""
import sys, os, json, glob, math, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
args = [x for x in sys.argv[1:] if not x.startswith("--")]; ld = args[0] if args else "logs"; fd = args[1] if len(args) > 1 else "figures"; sfx = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else ""
os.makedirs(fd, exist_ok=True); ORDER = ["xxs", "xs", "s", "m", "l"]
R = {}
for f in glob.glob(f"{ld}/*_s[0-9]{sfx}.json"):
    d = json.load(open(f)); r = d["result"]; R[(r["size"], r["attn"], r["seed"])] = d
def final(d): return d["result"]["final_full_val"]["val_loss"]
def ok(d): return not d["result"]["stopped_early"] and d["result"]["diverged_at"] is None

def fit_c(N, L, grid=80):
    x = np.log(N); best = None
    for c in np.concatenate([[0.0], np.linspace(0, 1, grid)[1:-1] * L.min() * 0.999]):
        y = np.log(L - c); A = np.stack([np.ones_like(x), -x], 1); co, *_ = np.linalg.lstsq(A, y, rcond=None); sse = float(((A @ co - y) ** 2).sum())
        if best is None or sse < best[0]: best = (sse, math.exp(co[0]), co[1], c)
    return best  # sse, a, alpha, c
def fit0(N, L):
    x = np.log(N); y = np.log(L); A = np.stack([np.ones_like(x), -x], 1); co, *_ = np.linalg.lstsq(A, y, rcond=None); return math.exp(co[0]), co[1], float(((A @ co - y) ** 2).sum())
def sigma_seed(attn):
    s = []
    for sz in ORDER:
        v = [final(R[k]) for k in R if k[0] == sz and k[1] == attn and ok(R[k])]
        if len(v) >= 2: s.append(np.var(v, ddof=1))
    if s: return math.sqrt(np.mean(s)), "pooled over replicate seeds of %d sizes (%s)" % (len(s), attn)
    return (sigma_seed("alt")[0], "borrowed from the alt replicates (no dense replicates)") if attn != "alt" and any(k[1] == "alt" and k[2] > 0 for k in R) else (0.01, "FALLBACK 0.01 nats, no replicate seeds")

out = {}; lines = []; fig, ax = plt.subplots(1, 3, figsize=(17, 4.8)); rng = np.random.default_rng(0)
for attn, col in (("alt", "C0"), ("dense", "C1")):
    pts = sorted([(R[k]["result"]["params_nonemb"], final(R[k]), k[0]) for k in R if k[1] == attn and k[2] == 0 and ok(R[k])])
    if len(pts) < 3: lines.append(f"{attn}: only {len(pts)} finished sizes, no fit"); continue
    N = np.array([p[0] for p in pts], float); L = np.array([p[1] for p in pts]); sg, sgn = sigma_seed(attn); sse, a, al, c = fit_c(N, L); a0, al0, sse0 = fit0(N, L)
    bs = []
    for _ in range(500):
        Lb = L + rng.normal(0, sg, len(L)); bs.append(fit_c(N, Lb)[1:])
    bs = np.array(bs); q = lambda i: [float(np.percentile(bs[:, i], p)) for p in (2.5, 50, 97.5)]
    b0 = np.array([fit0(N, L + rng.normal(0, sg, len(L)))[1] for _ in range(500)])
    out[attn] = dict(n_points=len(pts), sizes=[p[2] for p in pts], N=N.tolist(), loss=L.tolist(), sigma=sg, sigma_source=sgn, a=a, alpha=al, c=c, rmse_nats=math.sqrt(sse / len(L)),
                     alpha_boot=q(1), c_boot=q(2), a_boot=q(0), frac_boot_c_at_zero=float((bs[:, 2] == 0).mean()), alpha_c0=al0, a_c0=a0, alpha_c0_boot=[float(np.percentile(b0, p)) for p in (2.5, 50, 97.5)], rmse_c0=math.sqrt(sse0 / len(L)))
    xs = np.logspace(np.log10(N.min() / 1.5), np.log10(N.max() * 3), 100)
    ax[0].plot(N, L, "o", color=col, label=f"{attn} (seed 0)"); ax[0].plot(xs, a * xs ** -al + c, "-", color=col, alpha=.6, label=f"{attn}: {a:.2f} N^-{al:.3f} + {c:.2f}"); ax[0].plot(xs, a0 * xs ** -al0, ":", color=col, label=f"{attn} c=0: alpha {al0:.3f}")
    lo = np.percentile([b[0] * xs ** -b[1] + b[2] for b in bs], 2.5, 0); hi = np.percentile([b[0] * xs ** -b[1] + b[2] for b in bs], 97.5, 0); ax[0].fill_between(xs, lo, hi, color=col, alpha=.12)
    ax[1].hist(bs[:, 1], bins=30, color=col, alpha=.5, label=f"{attn} alpha (c free)")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("non-embedding parameters N"); ax[0].set_ylabel("val loss (nats/token)"); ax[0].set_title("loss vs N, same token budget; band = 95% of parametric bootstrap (seed noise only)", fontsize=8); ax[0].legend(fontsize=7)
ax[1].set_title("bootstrap alpha with c free: wide = 5 points do not pin it", fontsize=8); ax[1].legend(fontsize=7)
for attn, col in (("alt", "C0"), ("dense", "C1")):
    ks = sorted([k for k in R if k[1] == attn and k[2] == 0 and ok(R[k])], key=lambda k: ORDER.index(k[0]))
    ax[2].plot([R[k]["result"]["params_nonemb"] for k in ks], [R[k]["ctx_sweep"][-1]["val_loss"] if R[k].get("ctx_sweep") else np.nan for k in ks], "s--", color=col, alpha=.4, label=f"{attn}: window ctx {R[ks[0]]['ctx_sweep'][-1]['ctx']}" if ks else attn) if ks else None
ax[2].set_xscale("log"); ax[2].set_title("val loss of the last sweep window per size", fontsize=8); ax[2].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{fd}/scaling_law.png", dpi=110); plt.close()

# alt vs dense table, paired by size
rows = []
for sz in ORDER:
    ra, rd = R.get((sz, "alt", 0)), R.get((sz, "dense", 0))
    if ra and rd: rows.append((sz, ra["result"]["params_nonemb"], final(ra), final(rd), final(ra) - final(rd), ra["result"]["minutes"], rd["result"]["minutes"], ok(ra) and ok(rd)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for sz in ORDER:
    for attn, col in (("alt", "C0"), ("dense", "C1")):
        d = R.get((sz, attn, 0))
        if d and d["hist"]: ax[0].plot([h["step"] for h in d["hist"]], [h["val_loss"] for h in d["hist"]], color=col, alpha=.3 + .15 * ORDER.index(sz), label=f"{sz} {attn}" if sz in ("xxs", "l") else None)
ax[0].set_ylim(top=min(7, ax[0].get_ylim()[1])); ax[0].set_xlabel("step"); ax[0].set_ylabel("val loss"); ax[0].legend(fontsize=7); ax[0].set_title("val loss during training, darker = larger", fontsize=8)
if rows: ax[1].bar(range(len(rows)), [r[4] for r in rows], color="C2"); ax[1].set_xticks(range(len(rows))); ax[1].set_xticklabels([r[0] for r in rows]); ax[1].axhline(0, color="k", lw=.5); ax[1].set_title("val loss(alt) - val loss(dense), seed 0 (negative = banded layers better)", fontsize=8)
plt.tight_layout(); plt.savefig(f"{fd}/alt_vs_dense.png", dpi=110); plt.close()

# ICL
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5)); icl_rows = []
for attn, col, mk in (("alt", "C0", "o"), ("dense", "C1", "s")):
    ks = sorted([k for k in R if k[1] == attn and k[2] == 0 and R[k]["result"].get("icl")], key=lambda k: ORDER.index(k[0]))
    if not ks: continue
    N = [R[k]["result"]["params_nonemb"] for k in ks]; I = [R[k]["result"]["icl"] for k in ks]
    for kk, ls in ((1, "-"), (2, "--")): ax[0].errorbar(N, [i[f"cloze_rel_gain_k{kk}"] for i in I], yerr=[[i[f"cloze_rel_gain_k{kk}"] - i[f"cloze_rel_gain_k{kk}_lo"] for i in I], [i[f"cloze_rel_gain_k{kk}_hi"] - i[f"cloze_rel_gain_k{kk}"] for i in I]], color=col, ls=ls, marker=mk, capsize=3, label=f"{attn} k={kk}")
    ax[1].errorbar(N, [i["cloze_copy_gain"] for i in I], yerr=[[i["cloze_copy_gain"] - i["cloze_copy_gain_lo"] for i in I], [i["cloze_copy_gain_hi"] - i["cloze_copy_gain"] for i in I]], color=col, marker=mk, capsize=3, label=attn)
    for t, ls in (("RW", "-"), ("A1", "--"), ("COPY", ":")): ax[2].plot(N, [i[f"scramble_{t}_k5_acc"] for i in I], ls, marker=mk, color=col, label=f"{attn} {t} k=5")
    for k, i in zip(ks, I): icl_rows.append((k[0], attn, R[k]["result"]["params_nonemb"], i))
ax[0].axhline(0, color="k", lw=.5); ax[0].set_xscale("log"); ax[0].set_title("cloze: loss(random prefix) - loss(related prefix), nats, 95% CI; > 0 = related passages help", fontsize=8); ax[0].legend(fontsize=7)
ax[1].axhline(0, color="k", lw=.5); ax[1].set_xscale("log"); ax[1].set_title("control: loss(no prefix) - loss(prefix = the target itself), nats", fontsize=8); ax[1].legend(fontsize=7)
if icl_rows: ax[2].axhline(icl_rows[0][3]["scramble_chance"], color="gray", ls="-.", label="chance"); ax[2].axhline(icl_rows[0][3]["scramble_prior_baseline_acc"], color="gray", ls=":", label="frequency prior")
ax[2].set_xscale("log"); ax[2].set_title("word tasks, 5 shots, rank-of-20 accuracy (n=100: +-~9 pts)", fontsize=8); ax[2].legend(fontsize=6); plt.tight_layout(); plt.savefig(f"{fd}/icl.png", dpi=110); plt.close()

with open(f"{fd}/summary.md", "w") as f:
    f.write("# Ladder summary (generated by fit.py)\n\n| size | N non-emb | val loss alt | val loss dense | alt - dense | min alt | min dense | both finished |\n|---|---|---|---|---|---|---|---|\n")
    for r in rows: f.write(f"| {r[0]} | {r[1]} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:+.4f} | {r[5]:.1f} | {r[6]:.1f} | {r[7]} |\n")
    f.write("\nReplicate seeds (val loss): " + "; ".join(f"{k[0]}/{k[1]}/s{k[2]}={final(v):.4f}" for k, v in sorted(R.items()) if k[2] > 0) + "\n\n## Power-law fits (loss = a N^-alpha + c)\n")
    for attn, o in out.items():
        f.write(f"- {attn}: {o['n_points']} points, sigma {o['sigma']:.4f} nats ({o['sigma_source']}). c free: a={o['a']:.3f} alpha={o['alpha']:.3f} c={o['c']:.3f}, rmse {o['rmse_nats']:.4f}; bootstrap alpha 95% [{o['alpha_boot'][0]:.3f}, {o['alpha_boot'][2]:.3f}], c 95% [{o['c_boot'][0]:.3f}, {o['c_boot'][2]:.3f}], c hit the 0 boundary in {o['frac_boot_c_at_zero']:.0%} of redraws. c=0: alpha={o['alpha_c0']:.3f} (95% [{o['alpha_c0_boot'][0]:.3f}, {o['alpha_c0_boot'][2]:.3f}]), rmse {o['rmse_c0']:.4f}\n")
    f.write("\n## In-context probes (seed 0)\n\n| size | attn | cloze gain rel-vs-rand k1 [95% CI] | k2 | copy gain | RW k0/k1/k5 acc | A1 k0/k1/k5 | COPY k0/k1/k5 |\n|---|---|---|---|---|---|---|---|\n")
    for sz, attn, n, i in icl_rows:
        t = lambda name: "/".join(f"{i[f'scramble_{name}_k{K}_acc']:.2f}" for K in (0, 1, 5))
        f.write(f"| {sz} | {attn} | {i['cloze_rel_gain_k1']:+.4f} [{i['cloze_rel_gain_k1_lo']:+.4f}, {i['cloze_rel_gain_k1_hi']:+.4f}] | {i['cloze_rel_gain_k2']:+.4f} [{i['cloze_rel_gain_k2_lo']:+.4f}, {i['cloze_rel_gain_k2_hi']:+.4f}] | {i['cloze_copy_gain']:+.3f} | {t('RW')} | {t('A1')} | {t('COPY')} |\n")
    if icl_rows: f.write(f"\nchance {icl_rows[0][3]['scramble_chance']:.2f}, model-free frequency prior {icl_rows[0][3]['scramble_prior_baseline_acc']:.2f}\n")
json.dump(dict(fits=out, table=rows, icl=[(a, b, c) for a, b, c, _ in icl_rows]), open(f"{ld}/ladder_fit{sfx}.json", "w"), indent=1)
print(open(f"{fd}/summary.md").read())
if "--wandb" in sys.argv:
    import wandb; w = wandb.init(project="papers-from-scratch", entity=os.environ.get("WANDB_ENTITY", "srjnupadhyay-pune-university"), group="21_gpt3", name="ladder-fit" + sfx, config=dict(fit=out))
    for attn, o in out.items(): w.summary.update({f"fit_{attn}_{k}": v for k, v in o.items() if isinstance(v, (int, float))})
    for i, (sz, attn, n, ic) in enumerate(icl_rows): w.log({f"ladder_{attn}_N": n, f"ladder_{attn}_cloze_gain_k1": ic["cloze_rel_gain_k1"], f"ladder_{attn}_copy_gain": ic["cloze_copy_gain"], f"ladder_{attn}_RW_k5": ic["scramble_RW_k5_acc"], f"ladder_{attn}_loss": final(R[(sz, attn, 0)])})
    for p in ("scaling_law", "alt_vs_dense", "icl"): w.log({p: wandb.Image(f"{fd}/{p}.png")})
    w.finish()
