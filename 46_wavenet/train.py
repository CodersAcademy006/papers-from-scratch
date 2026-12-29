"""Train one WaveNet arm on real speech (see data.py). Example:
  python train.py --arm dilated2 --steps 3000 --seed 0 --tag dilated2-s0
arms: dilated2 (2 blocks of d=1..256, RF 1024), dilated1 (1 block, RF 512), undilated (18 layers all d=1, RF 20; same parameter count as dilated2).
Saves logs/<tag>.json (curves + final metrics), logs/<tag>.npz (weights), wandb (offline unless WANDB_API_KEY)."""
import argparse, json, os, time
import numpy as np
import wavenet as wn
from data import get_data

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = {"dilated2": dict(blocks=2, max_d=256, undilated=False), "dilated1": dict(blocks=1, max_d=256, undilated=False),
        "undilated": dict(blocks=2, max_d=256, undilated=True)}
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="dilated2"); ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--B", type=int, default=2); ap.add_argument("--T", type=int, default=2047); ap.add_argument("--C", type=int, default=32); ap.add_argument("--S", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--clips", type=int, default=2000)
ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--log_every", type=int, default=10); ap.add_argument("--eval_batches", type=int, default=8)
ap.add_argument("--deadline_min", type=float, default=1e9, help="stop (and still save) when this many minutes passed, checked every step")
ap.add_argument("--tag", default=None); ap.add_argument("--out", default=HERE); ap.add_argument("--no_wandb", action="store_true")
a = ap.parse_args()
tag = a.tag or f"{a.arm}-s{a.seed}"
LOG = os.path.join(a.out, "logs"); os.makedirs(LOG, exist_ok=True)
dil = wn.dilations(**ARMS[a.arm]); RF = wn.receptive_field(dil)
rng = np.random.default_rng(a.seed)
tr, ho, clips, names, info = get_data(a.clips)
P = wn.init_params(rng, dil, a.C, a.S, dtype=np.float32)
opt = wn.Adam(P, lr=a.lr)
print(f"[{tag}] layers {len(dil)} RF {RF} ({RF / 8000 * 1000:.0f} ms) params {wn.n_params(P)} train {info['train_seconds_8k']:.0f}s heldout {info['heldout_seconds_8k']:.0f}s", flush=True)

run = None
if not a.no_wandb:
    try:
        import wandb
        os.environ.setdefault("WANDB_MODE", "online" if os.environ.get("WANDB_API_KEY") else "offline"); os.environ.setdefault("WANDB_CONSOLE", "off")
        run = wandb.init(project="papers-from-scratch", entity="srjnupadhyay-pune-university", group="46_wavenet", name=tag, dir=a.out, reinit=True,
                         config=dict(vars(a), RF=RF, layers=len(dil), params=wn.n_params(P), **{k: v for k, v in info.items() if k != "words"}))
    except Exception as e:
        print("wandb unavailable:", e, flush=True)


def batch(data, B, T, r):
    s = r.integers(0, len(data) - T - 1, B)
    seq = np.stack([data[i:i + T + 1] for i in s])
    return seq[:, :-1], seq[:, 1:]


Te = 2047; LATE = 1023  # "late" = positions with full context for the biggest arm (RF 1024); train loss and headline eval use only these
assert a.T > LATE
er = np.random.default_rng(12345)
EVAL = [batch(ho, 2, Te, er) for _ in range(a.eval_batches)]


def evaluate():
    tot_all = tot_late = acc = n = 0.0
    for x, y in EVAL:
        lg, _ = wn.forward(P, x, dil)
        lg = lg.astype(np.float64)
        z = lg - lg.max(-1, keepdims=True); ll = np.take_along_axis(z, y[..., None], -1)[..., 0] - np.log(np.exp(z).sum(-1))
        tot_all += -ll.sum(); tot_late += -ll[:, LATE:].sum(); acc += (lg.argmax(-1) == y).sum(); n += y.size
    nl = len(EVAL) * 2 * (Te - LATE)
    return tot_all / n / np.log(2), tot_late / nl / np.log(2), acc / n, lg


def evaluate_full():
    """every held-out target with 1023+ samples of context, once: crops of Te stepping by the Te-LATE scored positions."""
    st = np.arange(0, len(ho) - Te, Te - LATE); tot = acc = n = 0.0
    for i in range(0, len(st), 4):
        seq = np.stack([ho[s:s + Te + 1] for s in st[i:i + 4]]); y = seq[:, 1 + LATE:]
        lg = wn.forward(P, seq[:, :-1], dil)[0][:, LATE:].astype(np.float64)
        tot += wn.nll(lg, y) * y.size; acc += (lg.argmax(-1) == y).sum(); n += y.size
    return tot / n / np.log(2), acc / n, int(n)


def save(stopped, steps_done, final):
    """called at every eval, so a killed job still leaves its last checkpoint."""
    res = {"tag": tag, "arm": a.arm, "seed": a.seed, "RF": RF, "layers": len(dil), "params": wn.n_params(P), "args": vars(a), "stopped": stopped, "steps_done": steps_done,
           "wall_s": time.time() - t0, "curves": curves, "evals": evals, "final": final, "data": info}
    p = os.path.join(LOG, f"{tag}.json"); json.dump(res, open(p + ".tmp", "w"), default=float); os.replace(p + ".tmp", p)
    np.savez(os.path.join(LOG, f"{tag}.npz"), dil=np.array(dil), **P)
    return res


curves = {k: [] for k in ["step", "train_bits", "elapsed"]}; evals = []; done = 0
t0 = time.time(); ema = None; stopped = "steps"
for step in range(1, a.steps + 1):
    if (time.time() - t0) / 60 > a.deadline_min: stopped = "deadline"; break
    lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (step - 1) / a.steps)))
    x, y = batch(tr, a.B, a.T, rng)
    mask = np.zeros(y.shape, np.float32); mask[:, LATE:] = 1   # same targets for every arm, all with full context
    ta = time.time(); logits, cache = wn.forward(P, x, dil); loss = wn.nll(logits, y, mask)
    tb = time.time(); G = wn.backward(P, cache, y, dil, mask)
    tc = time.time()
    gn = float(np.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in G.values())))
    clip = min(1.0, 1.0 / (gn + 1e-12)) if gn > 1.0 else 1.0   # ponytail: global-norm clip at 1.0, a safety net not in the paper
    if clip < 1: G = {k: g * clip for k, g in G.items()}
    wn_before = float(np.sqrt(sum(float((v.astype(np.float64) ** 2).sum()) for v in P.values())))
    opt.step(P, G, lr); done = step
    td = time.time()
    bits = loss / np.log(2); ema = bits if ema is None else 0.98 * ema + 0.02 * bits
    if not np.isfinite(loss): raise SystemExit("loss is not finite")
    if step % a.log_every == 0 or step == 1:
        p = wn.softmax(logits[:, -256:].astype(np.float64)); ent = float(-(p * np.log2(p + 1e-12)).sum(-1).mean())
        gl = [float(np.linalg.norm(G[f"Wc0_{l}"])) for l in range(len(dil))]
        row = {"step": step, "train_bits": float(bits), "ema_bits": float(ema), "grad_norm": gn, "clip_scale": float(clip), "lr": float(lr),
               "weight_norm": wn_before, "update_ratio": float(lr / (wn_before + 1e-12)), "samples_per_s": a.B * a.T / (td - ta),
               "t_fwd_ms": (tb - ta) * 1e3, "t_bwd_ms": (tc - tb) * 1e3, "t_update_ms": (td - tc) * 1e3, "elapsed_s": td - t0,
               "pred_entropy_bits": ent, "max_prob_mean": float(p.max(-1).mean()),
               "grad_norm_embed": float(np.linalg.norm(G["E1"])), "grad_norm_head": float(np.linalg.norm(G["W2"])),
               "grad_norm_first_layer": gl[0], "grad_norm_last_layer": gl[-1], "grad_norm_layer_mean": float(np.mean(gl)),
               "act_skip_rms": float(np.sqrt((cache[2].astype(np.float64) ** 2).mean())), "act_resid_rms": float(np.sqrt((cache[1][-1][0].astype(np.float64) ** 2).mean()))}
        curves["step"].append(step); curves["train_bits"].append(float(bits)); curves["elapsed"].append(td - t0)
        if run: run.log(row, step=step)
        if step % (a.log_every * 5) == 0 or step == 1: print(f"[{tag}] step {step} bits {bits:.3f} ema {ema:.3f} gn {gn:.2f} {row['samples_per_s']:.0f} samp/s {td - t0:.0f}s", flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        ea, el, acc, lg = evaluate(); evals.append({"step": step, "eval_bits_all": ea, "eval_bits_late": el, "eval_acc": acc, "elapsed": time.time() - t0})
        save("running", step, evals[-1])
        print(f"[{tag}] EVAL step {step} bits(all) {ea:.3f} bits(late, t>=1023) {el:.3f} acc {acc:.3f}", flush=True)
        if run:
            import wandb
            run.log({"eval_bits_all": ea, "eval_bits_late": el, "eval_acc": acc, "logit_hist": wandb.Histogram(lg[0, -512:].ravel()),
                     "grad_hist_W2": wandb.Histogram(G["W2"].ravel())}, step=step)
fb, fa, fn = evaluate_full()
final = {"step": done, "eval_bits_all": evals[-1]["eval_bits_all"] if evals else None, "eval_bits_late": fb, "eval_acc": fa, "heldout_targets": fn, "elapsed": time.time() - t0}
if final["eval_bits_all"] is None: final["eval_bits_all"] = evaluate()[0]
print(f"[{tag}] FINAL full held-out bits(late) {fb:.4f} acc {fa:.3f} on {fn} targets", flush=True)
res = save(stopped, done, final)
if run: run.summary.update({f"final/{k}": v for k, v in final.items()}); run.finish()
print(f"[{tag}] done {stopped} {res['wall_s']:.0f}s final {res['final']}", flush=True)
