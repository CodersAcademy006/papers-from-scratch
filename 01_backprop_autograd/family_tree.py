"""
Family-tree task of Rumelhart, Hinton & Williams (1986), Figs. 2-4. Issue #119.

Five-layer net of logistic units: 24 person + 12 relationship inputs -> 6 + 6 (each input group has its own
6 units) -> 12 -> 6 -> 24. Settings from the paper: 1500 full-batch sweeps, eps 0.005 / alpha 0.5 for the first
20 and eps 0.01 / alpha 0.9 after, every weight shrunk by 0.2% after each change, error taken as zero for an
"on" output above 0.8 and an "off" output below 0.2. Initial weights uniform +-0.3 (the paper says "small
random weights"; 0.3 is what it states for the symmetry task).

A case is (person1, relationship) with the set of all correct person2 as target. The 4 held-out triples are
drawn from cases that have a single answer, so the held-out input never appears in training.

  python family_tree.py --smoke     1 seed, 30 sweeps
  python family_tree.py             20 seeds; logs/family_tree*.{log,json}, figures/family_tree_*.png
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
from backprop import sigmoid

HERE = Path(__file__).resolve().parent
# numpy 2 + macOS Accelerate raises spurious FP flags on finite matmuls; finiteness is asserted after every run
warnings.filterwarnings("ignore", message=".*encountered in matmul")
ENGLISH = ["Christopher", "Andrew", "Arthur", "James", "Charles", "Colin",
           "Penelope", "Christine", "Victoria", "Jennifer", "Margaret", "Charlotte"]
ITALIAN = ["Roberto", "Pierro", "Emilio", "Marco", "Tomaso", "Alfonso",
           "Maria", "Francesca", "Lucia", "Angela", "Gina", "Sophia"]   # same position = same place in the tree
RELATIONS = ["father", "mother", "husband", "wife", "son", "daughter",
             "uncle", "aunt", "brother", "sister", "nephew", "niece"]


def triples(full=False):
    """(person1, relation, person2) index triples, read "person1 has <relation> person2".
    The plain kinship rules give 56 per tree (112); the paper says 104 and does not say which it left out. To get 104
    I keep uncle/aunt by marriage (Fig. 3: Colin has two aunts) and count nephew/niece for blood uncles/aunts only.
    full=True returns all 112."""
    male = set(range(6))
    ix = ENGLISH.index
    couples = [(ix(h), ix(w)) for h, w in [("Christopher", "Penelope"), ("Andrew", "Christine"), ("Arthur", "Margaret"),
                                          ("James", "Victoria"), ("Charles", "Jennifer")]]
    parents = {ix(c): (ix(f), ix(m)) for f, m, kids in [
        ("Christopher", "Penelope", ["Arthur", "Victoria"]), ("Andrew", "Christine", ["James", "Jennifer"]),
        ("James", "Victoria", ["Colin", "Charlotte"])] for c in kids}
    spouse = {a: b for h, w in couples for a, b in ((h, w), (w, h))}
    sibs = lambda p: [q for q in parents if q != p and p in parents and parents[q] == parents[p]]
    out = set()
    for p in range(12):
        def add(rel, q):
            out.add((p, RELATIONS.index(rel), q))
        for q in parents.get(p, ()):
            add("father" if q in male else "mother", q)
        if p in spouse:
            add("husband" if spouse[p] in male else "wife", spouse[p])
        for c in (c for c, pr in parents.items() if p in pr):
            add("son" if c in male else "daughter", c)
        for s in sibs(p):
            add("brother" if s in male else "sister", s)
        for par in parents.get(p, ()):
            for s in sibs(par):                                    # uncle / aunt by blood and by marriage
                for q in [s] + ([spouse[s]] if s in spouse else []):
                    add("uncle" if q in male else "aunt", q)
    for p, r, q in list(out):
        blood = any(q in sibs(par) for par in parents.get(p, ()))
        if RELATIONS[r] in ("uncle", "aunt") and (full or blood):
            out.add((q, RELATIONS.index("nephew" if p in male else "niece"), p))
    english = sorted(out)
    assert len(english) == (56 if full else 52)
    return english + [(p + 12, r, q + 12) for p, r, q in english]


class Net:
    sizes = [36, 12, 12, 6, 24]

    def __init__(self, seed, init=0.3):
        rng = np.random.default_rng(seed)
        self.W = [rng.uniform(-init, init, (o, i)) for i, o in zip(self.sizes, self.sizes[1:])]
        self.b = [rng.uniform(-init, init, o) for o in self.sizes[1:]]
        mask = np.zeros((12, 36))
        mask[:6, :24] = 1                                          # person group -> its 6 units
        mask[6:, 24:] = 1                                          # relationship group -> its 6 units
        self.mask = [mask] + [1.0] * 3
        self.W[0] *= mask
        self.v = [np.zeros_like(p) for p in self.W + self.b]

    def forward(self, X):
        ys = [X]
        for W, b in zip(self.W, self.b):
            ys.append(sigmoid(ys[-1] @ W.T + b))
        return ys

    def backward(self, ys, D, margin=True):
        dy = ys[-1] - D
        if margin:
            dy = dy * ~(((D == 1) & (ys[-1] > 0.8)) | ((D == 0) & (ys[-1] < 0.2)))
        gW, gb = [None] * 4, [None] * 4
        for l in (3, 2, 1, 0):
            dx = dy * ys[l + 1] * (1 - ys[l + 1])
            gW[l], gb[l] = (dx.T @ ys[l]) * self.mask[l], dx.sum(0)
            dy = dx @ self.W[l]
        return gW + gb

    def step(self, grads, eps, alpha, decay=0.002):
        for p, v, g in zip(self.W + self.b, self.v, grads):
            v *= alpha
            v -= eps * g
            p += v
            p *= 1 - decay


def data(seed, full=False):
    T = triples(full)
    cases = {}
    for p, r, q in T:
        cases.setdefault((p, r), []).append(q)
    keys = sorted(cases)
    X, D = np.zeros((len(keys), 36)), np.zeros((len(keys), 24))
    for i, (p, r) in enumerate(keys):
        X[i, p] = X[i, 24 + r] = 1
        D[i, cases[p, r]] = 1
    single = [i for i, k in enumerate(keys) if len(cases[k]) == 1]
    test = np.sort(np.random.default_rng(seed).choice(single, 4, replace=False))
    train = np.setdiff1d(np.arange(len(keys)), test)
    return X, D, train, test, keys


def score(y, D):
    return dict(all_units=int(((y > 0.5) == (D == 1)).all(1).sum()),            # the bar
                top1=int((D[np.arange(len(y)), y.argmax(1)] == 1).sum()),
                margin_08_02=int((((y > 0.8) | (D == 0)) & ((y < 0.2) | (D == 1))).all(1).sum()), n=len(y))


def train(seed, sweeps=1500, log_every=50, full=False, eps2=0.01, decay=0.002):
    X, D, tr, te, keys = data(seed, full)
    net, curve = Net(seed), []
    for s in range(1, sweeps + 1):
        eps, alpha = (0.005, 0.5) if s <= 20 else (eps2, 0.9)
        net.step(net.backward(net.forward(X[tr]), D[tr]), eps, alpha, decay)
        if s % log_every == 0 or s == sweeps:
            a, b = net.forward(X[tr])[-1], net.forward(X[te])[-1]
            curve.append(dict(sweep=s, train_error=float(0.5 * ((a - D[tr]) ** 2).sum()), test_error=float(0.5 * ((b - D[te]) ** 2).sum()),
                              train=score(a, D[tr])["all_units"], test=score(b, D[te])["all_units"]))
    assert all(np.isfinite(p).all() for p in net.W + net.b)
    code = sigmoid(np.eye(36)[:24] @ net.W[0].T + net.b[0])[:, :6]              # 6-unit code of each of the 24 people
    return dict(seed=seed, train=score(net.forward(X[tr])[-1], D[tr]), test=score(net.forward(X[te])[-1], D[te]),
                held_out=[[(ENGLISH + ITALIAN)[keys[i][0]], RELATIONS[keys[i][1]]] for i in te],
                nationality_gap=np.abs(code[:12].mean(0) - code[12:].mean(0)).tolist(), curve=curve), net


def figures(runs, post, net):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for rs, color, label in ((runs, "#C44E52", "paper settings"), (post, "#4C72B0", "post hoc: no decay")):
        for r in rs:
            ax[0].plot([c["sweep"] for c in r["curve"]], [c["train_error"] for c in r["curve"]], color=color, alpha=0.3, label=label if r["seed"] == 0 else None)
    ax[0].set(xlabel="sweep", ylabel="training error E", yscale="log", xscale="log", title="20 seeds")
    ax[0].legend(fontsize=8)
    for off, rs, color in ((-0.2, runs, "#C44E52"), (0.2, post, "#4C72B0")):
        ax[1].bar([r["seed"] + off for r in rs], [r["test"]["all_units"] for r in rs], 0.4, color=color)
    ax[1].set_ylim(0, 4)
    ax[1].axhline(3, color="black", ls="--", lw=1)
    ax[1].set(xlabel="seed", ylabel="held-out triples correct (of 4)", title="bar: mean >= 3")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "family_tree_runs.png", dpi=150)
    fig, ax = plt.subplots(6, 1, figsize=(7, 7))
    for u in range(6):
        ax[u].imshow(net.W[0][u, :24].reshape(2, 12), cmap="RdBu_r", vmin=-np.abs(net.W[0]).max(), vmax=np.abs(net.W[0]).max())
        ax[u].set_yticks([0, 1], ["English", "Italian"], fontsize=7)
        ax[u].set_xticks(range(12), ENGLISH if u == 5 else [""] * 12, rotation=90, fontsize=7)
        ax[u].set_title(f"unit {u + 1}", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "family_tree_weights_posthoc_seed0.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--deadline-min", type=float, default=20)
    a = ap.parse_args()
    seeds, sweeps, tag = (1, 30, "family_tree_smoke") if a.smoke else (20, 1500, "family_tree")
    T0, runs, nets = time.time(), [], []
    (HERE / "logs").mkdir(exist_ok=True)
    with open(HERE / "logs" / f"{tag}.log", "w") as log:
        def say(s):
            print(s, flush=True)
            log.write(s + "\n")
            log.flush()
        say(f"triples {len(triples())}, cases {len(data(0)[4])}, seeds {seeds}, sweeps {sweeps}")
        for seed in range(seeds):
            if time.time() - T0 > a.deadline_min * 60:
                say("deadline reached")
                break
            r, net = train(seed, sweeps)
            runs.append(r)
            nets.append(net)
            json.dump(runs, open(HERE / "logs" / f"{tag}.json", "w"))
            say(f"seed {seed:2d} train {r['train']['all_units']}/{r['train']['n']} held-out {r['test']['all_units']}/4 top1 {r['test']['top1']}/4 "
                f"margin {r['test']['margin_08_02']}/4 max_nationality_gap {max(r['nationality_gap']):.2f}")
        test = [r["test"]["all_units"] for r in runs]
        say(f"held-out all-units mean {np.mean(test):.2f} of 4 (std {np.std(test):.2f}), top1 mean {np.mean([r['test']['top1'] for r in runs]):.2f}, "
            f"margin mean {np.mean([r['test']['margin_08_02'] for r in runs]):.2f}")
        say(f"seeds with every training case correct: {sum(r['train']['all_units'] == r['train']['n'] for r in runs)} of {len(runs)}; {time.time() - T0:.1f} s")
        runs112 = [train(seed, sweeps, full=True)[0] for seed in range(seeds) if time.time() - T0 < a.deadline_min * 60]
        say(f"sensitivity, all 112 triples ({len(runs112)} seeds, no bar): held-out mean {np.mean([r['test']['all_units'] for r in runs112]):.2f} of 4, "
            f"train all correct {sum(r['train']['all_units'] == r['train']['n'] for r in runs112)} of {len(runs112)}")
        json.dump(runs112, open(HERE / "logs" / f"{tag}_112.json", "w"))
        # post hoc, added after the paper settings failed: no weight decay, eps 0.02, longer. Picked on seed 0 training fit. No bar.
        post, post_nets = [], []
        for seed in range(seeds):
            if time.time() - T0 > a.deadline_min * 60:
                break
            r, net = train(seed, sweeps if a.smoke else 20000, log_every=500, eps2=0.02, decay=0.0)
            post.append(r)
            post_nets.append(net)
            json.dump(post, open(HERE / "logs" / f"{tag}_posthoc.json", "w"))
            say(f"post hoc seed {seed:2d} train {r['train']['all_units']}/{r['train']['n']} held-out {r['test']['all_units']}/4 top1 {r['test']['top1']}/4 "
                f"max_nationality_gap {max(r['nationality_gap']):.2f}")
        say(f"post hoc (no decay, eps 0.02, {len(post)} seeds): held-out mean {np.mean([r['test']['all_units'] for r in post]):.2f} of 4, "
            f"top1 {np.mean([r['test']['top1'] for r in post]):.2f}, train all correct {sum(r['train']['all_units'] == r['train']['n'] for r in post)} of {len(post)}, "
            f"share of training cases correct {np.mean([r['train']['all_units'] / r['train']['n'] for r in post]):.3f}; {time.time() - T0:.1f} s total")
    if not a.smoke:
        figures(runs, post, post_nets[0])


if __name__ == "__main__":
    main()
