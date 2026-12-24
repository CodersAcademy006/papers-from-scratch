"""CLIP (Radford et al. 2021, arXiv 2103.00020) at toy scale in numpy with a hand-written backward.
Image tower: conv encoder from 49_simclr (simclr.py, layers.py copied unchanged). Text tower: causal transformer built from the
attention / FFN / LayerNorm functions of 18_transformer (transformer18.py, copied unchanged), read at the EOS token.
Loss: symmetric InfoNCE over an NxN cosine matrix with a learned log-temperature (paper Fig. 3 pseudocode)."""
import os, math, re, numpy as np
import simclr as S
import transformer18 as T18

# ---------------------------------------------------------------- captions (derived from CIFAR-10 labels, see JOURNAL)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
NAMES = {0: ["airplane", "plane", "jet"], 1: ["automobile", "car", "sedan"], 2: ["bird", "songbird", "wild bird"], 3: ["cat", "kitten", "housecat"],
         4: ["deer", "stag", "fawn"], 5: ["dog", "puppy", "hound"], 6: ["frog", "toad", "bullfrog"], 7: ["horse", "pony", "stallion"],
         8: ["ship", "boat", "vessel"], 9: ["truck", "lorry", "pickup"]}   # index 0 is the CIFAR class name; the rest are synonyms used in training captions
TRAIN_T = ["a photo of a {}.", "a picture of a {}.", "an image of a {}.", "a small photo of a {}.", "a blurry photo of a {}.", "a low resolution photo of a {}.",
           "this is a {}.", "there is a {} in the picture.", "a {} in the scene.", "a close up of a {}.", "a cropped photo of a {}.", "a tiny image of a {}.",
           "i can see a {}.", "look at this {}.", "a photograph showing a {}.", "a snapshot of a {}."]
HELD_T = ["a good photo of a {}.", "a bright photo of a {}.", "a dark photo of a {}.", "a pixelated photo of a {}.", "the photo shows a {}.", "an example of a {}.", "my photo of a {}.", "a {}."]
# ponytail: article is always "a" even before a vowel ("a airplane"); a word-level model does not care.
words = lambda s: re.findall(r"[a-z]+", s.lower())
VOCAB = ["<pad>", "<sot>", "<eos>", "<unk>"] + sorted({w for t in TRAIN_T for w in words(t.replace("{}", ""))} | {w for c in NAMES.values() for n in c for w in words(n)})
W2I = {w: i for i, w in enumerate(VOCAB)}; MAXLEN = 14   # longest caption: sot + 6 template words + 2 name words + eos = 10


def encode_text(strings):
    """list of str -> (ids (N,MAXLEN) int, eos position (N,)). Words that occur only in held-out templates map to <unk>."""
    ids = np.zeros((len(strings), MAXLEN), np.int64); eos = np.zeros(len(strings), np.int64)
    for i, s in enumerate(strings):
        t = [1] + [W2I.get(w, 3) for w in words(s)] + [2]; assert len(t) <= MAXLEN, s
        ids[i, :len(t)] = t; eos[i] = len(t) - 1
    return ids, eos


def sample_captions(labels, rng, templates=TRAIN_T, syn_p=0.5):
    out = []
    for y in labels:
        nm = NAMES[int(y)][0] if rng.random() > syn_p else NAMES[int(y)][rng.integers(1, 3)]
        out.append(templates[rng.integers(len(templates))].replace("{}", nm))
    return out


# ---------------------------------------------------------------- model
class CLIP:
    def __init__(s_, rng, widths=(32, 64, 128, 128), d=64, heads=4, ff=128, L=2, e=64, log_scale0=math.log(1 / 0.07), fixed_scale=False, dtype=np.float32):
        s_.img = S.SimCLR(rng, widths, None, 0, dtype)           # encoder f -> hdim-d (GAP), no projection head
        s_.cfg = dict(d=d, h=heads, L=L, ff=ff); s_.dt = dtype; s_.fixed = fixed_scale; V = len(VOCAB)
        g = lambda *sh, sc: (rng.standard_normal(sh) * sc).astype(dtype); xav = lambda a, b: g(a, b, sc=math.sqrt(2 / (a + b)))
        P = {"emb": g(V, d, sc=d ** -.5)}
        for l in range(L):
            for w in "qkvo": P[f"t{l}.sa.W{w}"] = xav(d, d)
            for n in ("ln1", "ln2"): P[f"t{l}.{n}.g"] = np.ones(d, dtype); P[f"t{l}.{n}.b"] = np.zeros(d, dtype)
            P[f"t{l}.ff.W1"] = xav(d, ff); P[f"t{l}.ff.b1"] = np.zeros(ff, dtype); P[f"t{l}.ff.W2"] = xav(ff, d); P[f"t{l}.ff.b2"] = np.zeros(d, dtype)
        P["Wt"] = g(d, e, sc=d ** -.5)                           # text projection (no bias, as the paper)
        P["Wi"] = g(s_.img.hdim, e, sc=s_.img.hdim ** -.5)       # image projection (linear)
        P["ls"] = np.array([log_scale0], dtype)                  # log of 1/temperature, learned
        s_.P = P; s_.G = {k: np.zeros_like(v) for k, v in P.items()}

    def params(s_):
        """(name, array, grad dict, key) like simclr.Adam expects. The log-scale is dropped when the temperature is fixed."""
        return s_.img.params() + [(k, v, s_.G, k) for k, v in s_.P.items() if not (s_.fixed and k == "ls")]

    def text_forward(s_, ids, eos):
        P, cfg = s_.P, s_.cfg; d = cfg["d"]; B, T = ids.shape
        x = P["emb"][ids] * d ** .5 + T18.pos_enc(T, d).astype(s_.dt); mask = np.tril(np.ones((T, T), bool))[None, None]; cs = []
        for l in range(cfg["L"]):
            a, ca = T18.mha_f(P, f"t{l}.sa", x, x, mask, cfg["h"]); y, c1 = T18.ln_f(x + a, P[f"t{l}.ln1.g"], P[f"t{l}.ln1.b"])
            f, cf = T18.ffn_f(P, f"t{l}.ff", y); x, c2 = T18.ln_f(y + f, P[f"t{l}.ln2.g"], P[f"t{l}.ln2.b"]); cs.append((ca, c1, cf, c2))
        pooled = x[np.arange(B), eos]; s_.tc = (ids, eos, cs, pooled, x.shape); return pooled @ P["Wt"]

    def text_backward(s_, dt):
        P, G, cfg = s_.P, s_.G, s_.cfg; ids, eos, cs, pooled, xs = s_.tc; B = len(ids)
        G["Wt"] += pooled.T @ dt; dx = np.zeros(xs, s_.dt); dx[np.arange(B), eos] = dt @ P["Wt"].T
        for l in reversed(range(cfg["L"])):
            ca, c1, cf, c2 = cs[l]; dz = T18.ln_b(dx, c2, G, f"t{l}.ln2"); dy = dz + T18.ffn_b(dz, P, f"t{l}.ff", cf, G)
            dz = T18.ln_b(dy, c1, G, f"t{l}.ln1"); dq, dkv = T18.mha_b(dz, P, f"t{l}.sa", ca, G, cfg["h"]); dx = dz + dq + dkv
        np.add.at(G["emb"], ids, dx * cfg["d"] ** .5)

    def image_forward(s_, x, train=True): s_.h = s_.img.enc.forward(x, train); return s_.h @ s_.P["Wi"]
    def image_backward(s_, di): s_.G["Wi"] += s_.h.T @ di; s_.img.enc.backward(di @ s_.P["Wi"].T)

    def zero_grad(s_):
        for v in s_.G.values(): v[:] = 0


def clip_loss(zi, zt, ls, stats=False):
    """Symmetric InfoNCE (Fig. 3). logits = exp(ls) * cos(i, j), target of row/column j is j. Returns loss, dzi, dzt, dls (and stats)."""
    N = len(zi); sc = float(np.exp(ls)); ni = np.linalg.norm(zi, axis=1, keepdims=True); nt = np.linalg.norm(zt, axis=1, keepdims=True)
    ui, ut = zi / ni, zt / nt; C = ui @ ut.T; Lg = sc * C; idx = np.arange(N)
    sm = lambda A: (lambda E: E / E.sum(-1, keepdims=True))(np.exp(A - A.max(-1, keepdims=True)))
    Pr, Pc = sm(Lg), sm(Lg.T)                          # image->text softmax over columns, text->image softmax over rows
    li, lt = -np.log(Pr[idx, idx]).mean(), -np.log(Pc[idx, idx]).mean(); loss = 0.5 * (li + lt)
    a = Pr.copy(); a[idx, idx] -= 1; b = Pc.copy(); b[idx, idx] -= 1; dL = 0.5 * (a + b.T) / N      # d loss / d logits
    dC = dL * sc; dui, dut = dC @ ut, dC.T @ ui
    dzi = (dui - ui * (ui * dui).sum(1, keepdims=True)) / ni; dzt = (dut - ut * (ut * dut).sum(1, keepdims=True)) / nt
    dls = float((dL * Lg).sum())                        # d logits / d ls = logits
    if not stats: return loss, dzi, dzt, dls
    off = ~np.eye(N, dtype=bool)
    return loss, dzi, dzt, dls, dict(loss_i2t=float(li), loss_t2i=float(lt), acc_i2t=float((Pr.argmax(1) == idx).mean()), acc_t2i=float((Pr.argmax(0) == idx).mean()),
                                    pos_sim=float(C[idx, idx].mean()), neg_sim=float(C[off].mean()), pos_sims=C[idx, idx], neg_sims=C[off])


# ---------------------------------------------------------------- evaluation
def embed_images(model, xu8, bs=500):
    Z, H = [], []
    for i in range(0, len(xu8), bs):
        z = model.image_forward(S.prep(xu8[i:i + bs]), False); Z.append(z.copy()); H.append(model.h.copy())
    Z = np.concatenate(Z); return Z / np.linalg.norm(Z, axis=1, keepdims=True), np.concatenate(H)


def class_prototypes(model, templates, all_names=False):
    """Prompt-ensemble classifier (Sec 3.1.4): per class, average the l2-normalised text embeddings over templates (and optionally synonyms), renormalise."""
    W = []
    for c in range(10):
        nms = NAMES[c] if all_names else NAMES[c][:1]; ids, eos = encode_text([t.replace("{}", n) for t in templates for n in nms])
        e = model.text_forward(ids, eos); e /= np.linalg.norm(e, axis=1, keepdims=True); m = e.mean(0); W.append(m / np.linalg.norm(m))
    return np.stack(W)


PROTOCOLS = ("held_ens", "held_single", "train_ens", "all_names", "plain")


def zero_shot(model, zi, y, protocol="held_ens"):
    """held_ens: ensemble of the 8 held-out templates, class name only | held_single: mean acc over each held-out template alone |
    train_ens: ensemble of training templates | all_names: held-out templates x all synonyms | plain: the single prompt 'a {}.' (held-out)"""
    if protocol == "held_single": return float(np.mean([((zi @ class_prototypes(model, [t]).T).argmax(1) == y).mean() for t in HELD_T]))
    W = {"held_ens": lambda: class_prototypes(model, HELD_T), "train_ens": lambda: class_prototypes(model, TRAIN_T),
         "all_names": lambda: class_prototypes(model, HELD_T, True), "plain": lambda: class_prototypes(model, ["a {}."])}[protocol]()
    return float(((zi @ W.T).argmax(1) == y).mean())
