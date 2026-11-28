# 11 — An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

Dosovitskiy, Beyer, Kolesnikov, Weissenborn, Zhai, Unterthiner, Dehghani, Minderer,
Heigold, Gelly, Uszkoreit, Houlsby. Google Research, Brain Team. ICLR 2021.
arXiv:[2010.11929](https://arxiv.org/abs/2010.11929) (v2, 3 Jun 2021).

Category B (CNN / vision) — the paper that closes the section by removing the
convolution entirely.

---

## Entry 1 — Sourcing and first read (2026-11-28)

Fetched the v2 PDF with `curl -sL -f https://arxiv.org/pdf/2010.11929 -o 11_vit/vit.pdf`
and read it before writing any code, per the repo workflow rule. The PDF is a local
reading aid only and is not committed (`*.pdf` is gitignored repo-wide).

Pages actually read in full before implementation started: 1-9 (abstract through
conclusion, i.e. all of Sections 1-5 including Table 1, Table 2, Figures 1-7) and
13-17 (Table 3 training hyperparameters, Appendix A multihead self-attention,
Appendix B.1 experiment details, Appendix B.1.1 fine-tuning, Appendix C Tables 5-6,
Appendix D.1-D.4 including Table 8's positional-embedding ablation).

What the paper actually is, stated plainly so the scope decision below is honest:
**it is a scaling result, not an architecture result.** Section 3 says so outright —
"we follow the original Transformer as closely as possible", "an advantage of this
intentionally simple setup is that scalable NLP Transformer architectures and their
efficient implementations can be used almost out of the box." The architectural delta
versus Vaswani et al. 2017 is three things and nothing else:

1. cut the image into non-overlapping `P x P` patches and linearly project each one
   (Eq. 1) — this is the only place 2D structure enters the model at all;
2. prepend a learnable `[class]` token, BERT-style, whose final state is the image
   representation (Eq. 4);
3. add learnable **1D** position embeddings, deliberately not 2D-aware ones.

Everything else — pre-LN blocks, MSA, the 2-layer GELU MLP, residuals — is the 2017
encoder unchanged. So the thing worth reproducing here is not "does a transformer
work", it is the paper's actual claim about **where** it works: Section 1, "when
trained on mid-sized datasets such as ImageNet without strong regularization, these
models yield modest accuracies of a few percentage points below ResNets of comparable
size", and the explanation given, "Transformers lack some of the inductive biases
inherent to CNNs, such as translation equivariance and locality, and therefore do not
generalize well when trained on insufficient amounts of data."

That claim is the one part of this paper that is testable on a CPU in pure numpy, and
it is testable *against this repository's own 09_resnet result*, which was trained on
exactly the same CIFAR-10 subset. That comparison is the experiment. See entry 3.

A note on what cannot be reproduced and will not be faked: Table 2's headline numbers
(88.55% ImageNet, 94.55% CIFAR-100) come from ViT-H/14 pre-trained on JFT-300M, a
private 303M-image Google dataset, at a cost the paper itself quotes as 2.5k
TPUv3-core-days. Table 6 puts ViT-H/14 pre-training at 4262 exaFLOPs. There will be no
comparison drawn in this folder between anything trained here and those numbers; the
only quantitative targets taken from the paper are the qualitative orderings it
reports (entry 3), which survive a change of scale, and Table 8's ablation, which is
a controlled comparison rather than an absolute number.

---

## Entry 2 — Transcribing the mechanism from the paper (2026-11-28)

Transcribed before implementing, so the code can be checked against the paper's own
symbols rather than against recollection of how ViT is "usually" written.

### Patch embedding and the input sequence (Section 3.1, Eq. 1)

Image `x` in `R^(H x W x C)` is reshaped to `x_p` in `R^(N x (P^2 C))` where `(P, P)`
is the patch resolution and `N = HW / P^2` is the number of patches, which "also
serves as the effective input sequence length". The constant latent width across all
layers is `D`. Then:

```
z_0 = [ x_class ; x_p^1 E ; x_p^2 E ; ... ; x_p^N E ] + E_pos      (1)
      E     in R^((P^2 C) x D)
      E_pos in R^((N+1) x D)
```

Three things to get right from this one equation: `E` is shared across patches (one
projection, applied to every patch); `x_class` is a *learned parameter*, not a
function of the input; `E_pos` has `N+1` rows, so the class token gets a position
embedding too.

### Encoder (Section 3.1, Eq. 2-4), pre-LN

```
z'_l = MSA(LN(z_{l-1})) + z_{l-1}        l = 1..L      (2)
z_l  = MLP(LN(z'_l))    + z'_l           l = 1..L      (3)
y    = LN(z_L^0)                                        (4)
```

Explicitly stated in the text: "Layernorm (LN) is applied before every block, and
residual connections after every block" (citing Wang et al. 2019; Baevski & Auli
2019), and "The MLP contains two layers with a GELU non-linearity". Eq. 4 is the
detail that is easy to miss — there is a **final LN on the class-token output**
before the head, not just inside the blocks.

### Multihead self-attention (Appendix A, Eq. 5-8)

```
[q, k, v] = z U_qkv            U_qkv in R^(D x 3 D_h)          (5)
A         = softmax(q k^T / sqrt(D_h))      A in R^(N x N)     (6)
SA(z)     = A v                                                 (7)
MSA(z)    = [SA_1(z) ; SA_2(z) ; ... ; SA_k(z)] U_msa
                                U_msa in R^(k D_h x D)          (8)
```

with "`D_h` is typically set to `D/k`" to hold compute and parameter count constant as
head count `k` changes. Note Eq. 5-8 are written with **no bias terms** on `U_qkv` or
`U_msa`, and the scaling is `1/sqrt(D_h)` (per-head width), not `1/sqrt(D)`.

### Head

Section 3.1: "The classification head is implemented by an MLP with one hidden layer
at pre-training time and by a single linear layer at fine-tuning time." Appendix D.3
adds the non-linearity used: "transformed into a class prediction via a small
multi-layer perceptron (MLP) with `tanh` as non-linearity in the single hidden layer".
This run trains from scratch and does not fine-tune, so the pre-training form applies:
`Linear -> tanh -> Linear`.

Appendix D.3 also records that GAP over patch tokens instead of a class token works
just as well, "both work similarly well, but require different learning-rates"
(Figure 9) — so the class token is a choice inherited from BERT, not a load-bearing
contribution. Implemented as the paper's default (class token) with that noted.

### Regularization and optimizer (Table 3, Appendix B.1)

For the `ViT-*` row trained on ImageNet from scratch — the relevant row here, since
there is no pre-training dataset in this repo — the paper's own values are: Adam,
`beta_1 = 0.9`, `beta_2 = 0.999`, 300 epochs, base LR `3e-3`, cosine decay, weight
decay **0.3**, dropout 0.1, batch size 4096, LR warmup 10k steps, and for ImageNet
specifically "gradient clipping at global norm 1". Appendix B.1 places the dropout
precisely: "Dropout, when used, is applied after every dense layer except for the
qkv-projections and directly after adding positional- to patch embeddings."

Weight decay 0.3 is extreme by the standards of every prior paper in this repo
(5e-4 in 07/08, 1e-4 in 09). The paper flags it itself in Section 4.1: "a high weight
decay of 0.1, which we found to be useful for transfer of all models." The 0.3 figure
in Table 3 is higher still and belongs to the regularization-heavy from-scratch
ImageNet setting, which is consistent with Section 4.3's finding that the small-data
regime needs "weight decay, dropout, and label smoothing" tuned up. Whether it
transfers to this folder's much smaller scale is an empirical question, not an
assumption — see the entries below.

---

## Entry 3 — Scope decision (2026-11-28)

### What is being built

Full ViT as specified above, every piece from scratch in numpy: patch embedding,
learned class token, learned 1D position embeddings, pre-LN encoder blocks, multihead
self-attention with the exact Eq. 5-8 shapes, GELU MLP, final LN, tanh-hidden MLP
head, Adam with decoupled-from-nothing L2 weight decay, cosine schedule with linear
warmup, and global-norm gradient clipping. Nothing in the architecture is cut.

### What is scaled down, and why

The paper's own configurations (Table 1) start at ViT-Base: 12 layers, `D = 768`,
MLP 3072, 12 heads, 86M parameters, trained with batch 4096 for 300 epochs. On this
machine (Apple Silicon M5, 16GB, CPU-only pure numpy, no autograd library) that is not
a question of patience, it is several orders of magnitude out of reach.

Scaled configuration, chosen to keep every *ratio* the paper fixes while shrinking the
absolute size:

| | paper (ViT-Base) | here |
|---|---|---|
| input | 224x224x3 | 32x32x3 (CIFAR-10) |
| patch size `P` | 16 | 4 |
| sequence length `N`+1 | 197 | 65 |
| layers `L` | 12 | 4 |
| width `D` | 768 | 64 |
| heads `k` | 12 | 4 |
| `D_h = D/k` | 64 | 16 |
| MLP width | 3072 (4D) | 256 (4D) |

`MLP = 4D` and `D_h = D/k` are both held at the paper's own ratios. Patch size 4 on a
32x32 image gives 64 patches, the same order as the paper's 196, rather than the 64x
shorter sequence a naive 16x16 patch on CIFAR would give (4 patches), which would
make the self-attention mechanism nearly vacuous and the reproduction meaningless.

Dataset: CIFAR-10, same 5000-example training subset and same test set already used by
08_vggnet and 09_resnet in this repo. Keeping the subset identical is deliberate — it
is what makes the headline comparison below a controlled one rather than an anecdote.

### The experiments, and what counts as a result

1. **Gradcheck.** Every layer and the composed model, against numerical gradients.
   Pass criterion is median relative error across checked entries, for the ReLU/GELU
   kink reason established in 10_unet entry 5 (a worst-case-only criterion produces
   false failures on any net with many piecewise-nonlinear units). Figure:
   `figures/gradcheck_summary.png`.

2. **ViT from scratch vs. this repo's own ResNet-20, same data, same budget.** This is
   the reproduction of the paper's central small-data claim (Section 1, quoted in
   entry 1). 09_resnet reached 56.13% test error (best 55.42%) on this exact subset in
   8 epochs. The paper predicts ViT loses in this regime, for a stated reason
   (missing inductive bias). Either outcome is a real result and will be reported as
   measured; a ViT win would be the more interesting finding and would need explaining
   rather than celebrating.

3. **Positional-embedding ablation, mirroring Table 8.** The paper reports, on
   ImageNet 5-shot linear with ViT-B/16: no position embedding 0.61382, 1-D 0.64206,
   2-D 0.64001, relative 0.64032. The quantitative values are not reachable here, but
   the *ordering* is the claim: dropping position information entirely costs
   meaningfully more than the choice between 1-D and 2-D costs. Running none / 1-D /
   2-D at this scale tests whether that ordering survives. Figure:
   `figures/pos_embed_ablation.png`.

4. **Inspection figures mirroring Figure 7.** Position-embedding cosine-similarity
   grid (Figure 7 centre — does a 1-D embedding learn 2-D image topology?) and the
   principal components of the learned patch-projection `E` (Figure 7 left). These are
   the paper's own interpretability claims and cost nothing extra to produce from a
   trained checkpoint. Figures: `figures/pos_embed_similarity.png`,
   `figures/embedding_filters.png`.

5. **Attention maps** over the input, in the spirit of Figure 6. Figure:
   `figures/attention_maps.png`.

### Tracking

New from this paper onward: every run logs live to Weights & Biases
(project `papers-from-scratch`, entity `srjnupadhyay-pune-university`) in addition to
the committed matplotlib figures. The figures stay the artifact of record in git — the
wandb run is for watching a run while it is still going, and its URL is recorded in
the entry for that run below.

### Known gaps, stated now rather than discovered later

- No pre-training dataset, therefore no transfer experiment, therefore the paper's
  entire headline (scale is what makes ViT win) is only testable here in its negative
  half: the small-data regime where the paper itself says ViT should lose.
- No hybrid (ResNet feature maps as the patch sequence, Section 3.1).
- No fine-tuning at higher resolution with 2D-interpolated position embeddings
  (Section 3.2).
- Label smoothing, used by the paper in the small-data regularization sweep of
  Section 4.3, is not implemented.

---

## Entry 4 — Implementation notes and the decisions the paper does not make (2026-11-28)

Files, in dependency order: `layernorm.py`, `patch_embed.py`, `attention.py`,
`mlp.py`, `vit.py` (encoder block + model + loss), `optimizer.py`, `cifar_data.py`.
Each is self-contained to this folder, per the repo convention, even where that means
duplicating a layer from an earlier paper.

Things the paper states and that are easy to get wrong, all written from the equations
rather than from how ViT is usually coded:

- **No biases on `U_qkv` or `U_msa`.** Eq. 5 and Eq. 8 are written without them. Most
  implementations add them (they are free parameters that cost nothing), but the
  equations are the specification here.
- **Softmax temperature is `1/sqrt(D_h)`, not `1/sqrt(D)`.** Eq. 6. With `D = 64` and
  `k = 4` heads that is a factor-of-2 difference in logit scale, so it is not cosmetic.
- **No bias on `E` either.** Eq. 1 shows a plain projection. The common
  `Conv2d(stride=patch)` implementation of patch embedding carries a bias by default.
- **Eq. 4 is a real layer.** `y = LN(z_L^0)` means there is a final LayerNorm on the
  class token, outside all blocks, before the head. Backward therefore routes gradient
  into the class-token slot of `z_L` only; every other token position receives zero
  from the loss and is reached solely through attention in earlier blocks. This is the
  single easiest thing here to get silently wrong, and it was gradchecked specifically.
- **Dropout placement**, Appendix B.1: after every dense layer except the
  qkv-projections, and directly after adding position to patch embeddings. So: two in
  the MLP, one after `U_msa`, one on `z_0`, none on the attention matrix.

Decisions the paper leaves open, resolved here and recorded as judgment calls rather
than passed off as paper values:

1. **Initialization.** The paper gives none in text (it lives in the released Flax
   code). Chose Glorot/Xavier uniform for every projection matrix and `N(0, 0.02)` for
   the class token and position embeddings, the usual choice for embedding tables.
2. **GELU form.** numpy ships no vectorized `erf`, scipy is not a dependency of this
   repo, and `math.erf` through `np.frompyfunc` is a Python-level loop over roughly a
   million activations per batch. Used Hendrycks & Gimpel's own tanh approximation and
   differentiated it exactly, so the forward/backward pair is self-consistent under
   gradcheck. Deviation from the exact erf form is at most ~1e-3 absolute.
3. **Weight-decay form.** Table 3 says weight decay 0.3 and Section 4.1 says Adam,
   citing Kingma & Ba — not Loshchilov & Hutter. L2-into-the-gradient is therefore the
   literal reading and is the default; the decoupled AdamW update is implemented behind
   `--decoupled-wd` so the difference can be measured instead of argued about.
4. **Class-token position in the 2-D ablation arm.** Appendix D.4 describes X and Y
   embeddings of size `D/2` concatenated per patch, but a class token has no grid
   coordinate. Gave it its own free `D`-vector.
5. **No augmentation.** 09_resnet used pad-4/crop/flip because ResNet's Section 4.2
   prescribes it. The ViT paper prescribes no augmentation for from-scratch training;
   it regularizes with weight decay, dropout and label smoothing (Section 4.3). Each
   folder follows its own paper, so the ViT-vs-ResNet comparison below is *not*
   controlled for augmentation, and that is stated wherever the comparison is drawn
   rather than hidden.

## Entry 5 — Gradient check: passed on the first run (2026-11-28)

`test_gradcheck.py` checks LayerNorm, Linear, multihead self-attention, the GELU MLP,
a full encoder block, all three PatchEmbedding variants, and the composed model under
real softmax cross-entropy, by central difference on 25 randomly sampled entries per
parameter tensor (checking all 211146 parameters numerically would need 422292 forward
passes).

Gate is the median relative error, per the rule 10_unet entry 5 established after the
false failure there. Result: **every tensor passed on the first run**, medians from
1e-11 to 3.4e-9, and the worst single sampled entry anywhere in the suite was 1.4e-6 —
below even the ungated 1e-4 reference line. No bug to report. The derivations that
were most at risk (the row-wise softmax Jacobian, the head-split concatenation back
into one `U_qkv` gradient, the X/Y sum reductions for the 2-D position embedding, and
the class-token-only gradient from Eq. 4) were right as written.

Worth stating plainly because this repo's journals have reported real bugs in most
earlier papers: this time there was not one. The reason is probably that every
component here is a matmul, a softmax or a normalization — all operations whose
adjoints were already derived and gradchecked in folders 01-10 — with no new numerical
machinery of the kind 10_unet's weight maps or 09_resnet's option-A shortcuts
introduced.

Artifacts: `figures/gradcheck_summary.png`, `logs/gradcheck.log`.

## Entry 6 — Cost measurement before committing to a run (2026-11-28)

Per the discipline established across 06-09, the per-step cost was measured before
sizing the real run rather than assumed. `python train.py --no-wandb --max-steps 20`
under `/usr/bin/time -l`:

- **0.253 s/step** at batch 64, sequence length 65, L=4, D=64, 4 heads, 211146 params.
- **2.52 GB peak memory footprint.**

78 steps/epoch on the 5000-example subset is therefore about 20 s of training per
epoch, plus a full 10000-image test evaluation and one attention-statistics pass, for
roughly 35 s/epoch end to end. 30 epochs lands near 17 minutes, which is the budget
chosen. Memory is a non-issue at this scale, which matters on a 16GB machine that has
been pushed into a force-shutdown by a different project this month.

For scale, the paper's own from-scratch ImageNet row is 300 epochs at batch 4096 on
1.28M images. This run is roughly five orders of magnitude cheaper. That is the whole
reason the comparison drawn here is against 09_resnet on an identical subset rather
than against anything printed in the paper.

---

## Entry 7 — The first full run died, and the reason is Adam, not the number (2026-11-28)

### What happened

30 epochs at Table 3's literal from-scratch recipe: Adam, base LR 3e-3, weight decay
0.3, dropout 0.1, cosine decay after 10% warmup, gradient clipping at global norm 1,
batch 64, 5000-example CIFAR-10 subset.

```
epoch   1/30  train_loss 2.3956  test_acc 0.2135  grad_norm 3.801  clipped 78/78
epoch   2/30  train_loss 2.0910  test_acc 0.2100  grad_norm 2.417  clipped 78/78
epoch   3/30  train_loss 2.1474  test_acc 0.1636  grad_norm 1.499  clipped 64/78
epoch   6/30  train_loss 2.2569  test_acc 0.1658  grad_norm 0.886  clipped 22/78
epoch   7/30  train_loss 2.2944  test_acc 0.1000  grad_norm 0.307  clipped  1/78
epoch   8/30  train_loss 2.3026  test_acc 0.1000  grad_norm 0.113  clipped  0/78
...
epoch  30/30  train_loss 2.3023  test_acc 0.1000  grad_norm 0.117  clipped  0/78
done in 21.8 min. final test_err 0.9000, best test_err 0.7865
```

It learned something real in the first two epochs — 21.35% test accuracy against a
10% chance baseline, while the warmup ramp still held the LR low — then got worse
every epoch from 3 to 6 as the LR reached its full 3e-3, and from epoch 7 onward sat
at **exactly** 10.00% accuracy with a loss of 2.3026. `ln(10) = 2.302585`. A loss
equal to `ln(n_classes)` to four decimal places is not a model that is learning
slowly, it is a model emitting a constant vector.

### Root cause

Loaded `checkpoints/vit_main.npz` and compared every tensor's norm against a fresh
initialization of the same architecture and seed:

| tensor | initial norm | final norm | ratio |
|---|---|---|---|
| `embed.E` | 7.4114 | 0.000000 | 0.0000 |
| `embed.cls` | 0.1856 | 0.000000 | 0.0000 |
| `embed.pos` | 1.2904 | 0.000000 | 0.0000 |
| `block0.attn.U_qkv` | 9.7589 | 0.000000 | 0.0000 |
| `block0.attn.U_msa` | 8.0026 | 0.000000 | 0.0000 |
| `block0.mlp.fc1.W` | 10.1348 | 0.000000 | 0.0000 |
| `head2.W` | 3.9390 | 0.000000 | 0.0000 |
| `block0.ln1.gamma` | 8.0000 | 0.003739 | 0.0005 |
| `ln_f.gamma` | 8.0000 | 0.003741 | 0.0005 |

Every weight was **exactly zero**. The model was not diverging and it was not stuck in
a bad minimum — it had been erased, and then it stayed erased, because the gradient of
the loss with respect to a weight matrix that is identically zero, behind LayerNorm
gains that are also ~zero, is itself ~zero. The dead state is a fixed point.

The mechanism is the interaction between Adam and L2-as-gradient, which is exactly the
thing Loshchilov & Hutter's decoupled weight decay exists to fix. With `g_total =
g_loss + wd * p`, Adam divides the whole thing by `sqrt(v)`. Once `wd * p` dominates
`g_loss` — which happens as soon as the loss gradient gets small — the normalized
update is approximately `-lr * sign(p)`, i.e. a shrink of about `lr` per step
*regardless of how small p already is*. At `lr = 3e-3` over 2340 steps that is a
budget of ~7.0 in absolute parameter distance, against weight entries of order 0.1.
The weights hit zero long before the schedule ends, and the "grad_norm 0.117, clipped
0/78" rows from epoch 8 onward are the fingerprint: that residual norm is the decay
term acting on nothing.

### The diagnostic, not the guess

`attempts/investigate_weight_decay.py` — five 4-epoch arms, identical seed so all five
see identical batches, one decision changed per arm, parameter global norm logged per
epoch alongside the loss:

| arm | final train loss | final param norm | test error |
|---|---|---|---|
| `wd0.3_l2` (Table 3, literal) | 2.1931 | 13.98 | 80.15% |
| `wd0.3_decoupled` | **1.7011** | 41.89 | **64.25%** |
| `wd0.3_nodecaynorm` (L2, gains/tokens exempt) | 2.1365 | 25.24 | 80.30% |
| `wd0.03_l2` (decay cut 10x) | 1.9768 | 14.31 | 73.35% |
| `wd0.0` (control) | 1.6932 | 47.92 | 63.25% |

Three things this settles that an assumption would have got wrong:

1. **It is the coupling, not the value.** At the paper's own 0.3, the decoupled update
   trains fine (64.25% error at 4 epochs, within a point of the no-decay control)
   while the L2 form is already failing.
2. **Exempting LayerNorm gains and the class/position tokens does not save it.**
   `wd0.3_nodecaynorm` is 80.30% — no better than plain L2. This was the hypothesis I
   expected to be the fix, since a zero gain alone explains the constant output, and
   it is wrong: the projections die regardless, and exempting the gains just means the
   model emits a constant through live gains instead of dead ones.
3. **Cutting the decay 10x only delays it.** `wd0.03_l2` is still shrinking at epoch 4
   (47.9 -> 14.3) and still clearly worse than no decay at all.

### Decision

Adopt **decoupled weight decay at the paper's own 0.3** for the real run, i.e. keep the
paper's hyperparameter value and change the form of the update. The paper's text is
genuinely ambiguous here: Section 4.1 says "Adam" and cites Kingma & Ba, while Table 3
lists a weight-decay column, and nothing in the text says which of the two updates the
column means. Entry 4 flagged this as an open question before any run happened; this
is the measurement that answers it.

What is *not* claimed: that the paper used decoupled decay. That would need its
released code, not its text. What is claimed is narrower and supported by the table
above: at this scale, with this LR and this step budget, the L2-in-gradient reading of
Table 3 destroys the model, and the decoupled reading does not.

### Instrumentation added so this cannot hide again

`train.py` now logs the total parameter global norm every epoch — to the log line, to
wandb, and onto the third panel of the training figure. The collapse was visible in
that single number at epoch 3; without it, it took a 22-minute run and a checkpoint
autopsy. Figure: `figures/weight_decay_investigation.png`.

---

## Entry 8 — The real run, and the comparison this folder was built for (2026-11-28)

Same configuration as the dead run, with the one change entry 7 measured into place:
decoupled weight decay at the paper's own 0.3.

```
epoch   1/30  train_loss 2.2214  test_err 0.7405  param_norm 44.95  clipped 78/78
epoch   8/30  train_loss 1.6366  test_err 0.6116  param_norm 36.21  clipped 76/78
epoch  15/30  train_loss 1.4462  test_err 0.5735  param_norm 32.88  clipped 78/78
epoch  20/30  train_loss 1.3000  test_err 0.5593  param_norm 32.07  clipped 78/78
epoch  30/30  train_loss 1.1132  test_err 0.5434  param_norm 31.56  clipped 78/78
done in 20.9 min. final test_err 0.5434, best test_err 0.5424
```

**Final: 54.34% test error, best 54.24%, 211146 parameters, 20.9 minutes CPU.**

The parameter norm now settles at 31-41 instead of walking to zero, and the gradient
norm stays above the clip threshold for essentially the whole run (78/78 steps clipped
in most epochs), which says Table 3's clip at global norm 1 is binding at this scale
rather than acting as a rare safety net.

### Against 09_resnet, on the identical subset

| | 09_resnet (ResNet-20) | 11_vit (this) |
|---|---|---|
| test error | 56.13% final, 55.42% best | **54.34% final, 54.24% best** |
| epochs | 8 | 30 |
| parameters | ~272k | 211k |
| augmentation | pad-4 / crop / flip | none |
| test error at epoch 8 | 56.13% | 61.16% |

Read carefully, because the headline comparison and the controlled comparison point
in opposite directions, and only the second one is evidence about the paper:

- **At equal epochs, ResNet wins and it is not close.** At epoch 8 the ViT is at
  61.16% against ResNet's 56.13%. That is the paper's Section 1 claim reproduced:
  without convolution's locality and translation equivariance, the transformer needs
  more to get to the same place on a small dataset.
- **Given 3.75x the epochs, the ViT passes it** — 54.34% against 56.13%. This is a
  real measured number, not a claim about the architectures being equally good: the
  ResNet was never run for 30 epochs on this subset, so what this says is that ViT
  keeps improving past the point the ResNet run stopped, not that it beats a ResNet
  trained equally long.
- **The comparison is not controlled for augmentation** (entry 4, decision 5). The
  ResNet had pad-4/crop/flip; the ViT had none, because each folder follows its own
  paper. Augmentation generally helps the small-data regime, so this cuts against the
  ViT rather than for it, which makes the equal-epoch gap the conservative statement
  and the 30-epoch win the fragile one.

The honest summary: at this scale the paper's inductive-bias argument shows up clearly
in the early-epoch behaviour, and nothing here is evidence about the paper's actual
headline, which is a statement about pre-training on 300M images.

### What the model learned, from the Section 4.5 figures

- **Patch projection E** (`figures/embedding_filters.png`): the spectrum is flat. Top-5
  explained variance 0.128 / 0.111 / 0.085 / 0.069 / 0.066, i.e. no dominant
  components and a long tail. The paper's Figure 7 left shows clean, interpretable
  basis functions; these are visibly noisier and closer to structured noise. With 5000
  images and 211k parameters that is the expected outcome, and it is the first place
  where "this is a scaling paper" shows up as a picture.
- **Position embeddings** (`figures/pos_embed_similarity.png`): each patch's similarity
  map does have a bright point at its own grid location, so the 1-D embeddings did
  learn *something* positional with no 2-D prior given to them. But the neighbourhood
  halo the paper describes is weak and the row/column banding it reports is not
  visible. Quantified: correlation between embedding cosine similarity and grid
  distance is **-0.2482** — the right sign for the paper's claim, far from the strong
  structure its Figure 7 centre shows.
- **Attention** (`figures/attention_maps.png`, `figures/attention_distance.png`):
  logged per epoch during training as mean attention distance in pixels, per layer.
  This is the Section 4.5 / Figure 7 right measurement, and the per-layer curves are
  in the figure rather than summarized here.

---

## Entry 9 — Table 8 ablation: right ordering, no signal (2026-11-28)

Three arms, 15 epochs each, identical seed so all three see identical batches,
`--decoupled-wd` throughout, only `--pos-mode` differing. Evaluated on 2000 test
images to pay for three runs instead of one.

| arm | final test error | best test error | final train loss | paper Table 8 (5-shot acc) |
|---|---|---|---|---|
| none | 55.25% | 55.25% | 1.3065 | 0.61382 |
| 1-D | 55.15% | **54.80%** | 1.2979 | **0.64206** |
| 2-D | 55.20% | 55.20% | 1.2999 | 0.64001 |

**The ordering matches the paper exactly** — 1-D best, 2-D essentially tied with it,
no position embedding worst — and **the result is nonetheless not evidence of
anything**, because the spread is 0.45 points and the binomial standard error on a
2000-image test split at this accuracy is 1.11 points. Three arms separated by less
than half a standard error, at one seed each, is noise that happens to be sorted
correctly. Reporting the ordering as a reproduction would be reading a coin flip.

This is worth stating plainly rather than quietly presenting the table and letting the
ordering speak: the paper's own gap is 2.8 accuracy points between no-position and
1-D, measured on ImageNet 5-shot linear with a 86M-parameter model pre-trained on
JFT-300M. The experiment that would actually test it here needs 5+ seeds per arm and
the full 10000-image test split, which is roughly 5x the compute this ablation used.
That is affordable (about 1.5 hours) and is the first thing to do if this folder gets
revisited — logged in entry 10 rather than silently skipped.

One result that *is* solid and worth keeping: **all three arms train to within half a
point of each other**, meaning that at this scale the model is not bottlenecked on
position information at all. A bag-of-patches transformer with no positional input
whatsoever gets 55.25% on CIFAR-10, against 54.80% for the paper's own choice. The
mechanism the paper says matters (patches must learn their spatial relations) is
simply not yet the binding constraint when there are 5000 images to learn from.
That is consistent with entry 8's reading of the position-embedding similarity map,
where the learned 1-D embeddings showed only a weak (-0.2482) relationship to grid
distance: the model never needed to learn the geometry, so it mostly did not.

Figure: `figures/pos_embed_ablation.png`. The comparison panel plots the paper's own
Table 8 accuracies on a separate axis, and says in its own title that it is an
ordering check, not a value comparison — different task, different data scale,
opposite metric direction.

## Entry 10 — What this folder got, and what it would need to do better (2026-11-28)

### Results

- Full ViT from scratch in numpy, no autograd library: patch embedding (Eq. 1),
  learned class token, three position-embedding variants, pre-LN encoder blocks
  (Eq. 2-3), multihead self-attention exactly as Appendix A writes it, GELU MLP,
  final LN on the class token (Eq. 4), tanh-hidden pre-training head, Adam with
  warmup/cosine/clipping. 211146 parameters.
- Gradcheck passes on every layer and the composed model, first run, median relative
  error 1e-11 to 3.4e-9 (entry 5).
- **54.34% test error** on the 5000-example CIFAR-10 subset, 30 epochs, 20.9 minutes
  CPU (entry 8).
- The paper's small-data claim reproduced in the form that is actually testable here:
  at equal epochs, this repo's own ResNet-20 beats this ViT by 5 points (entry 8).
- A real failure found, root-caused with a controlled five-arm diagnostic, and fixed:
  Adam + L2-in-gradient at weight decay 0.3 erases the model to exactly zero weights
  (entry 7).

### Honest gaps

1. **Single seed everywhere.** Entry 9's ablation is below its own noise floor because
   of it. 5 seeds per arm on the full test split is the first fix, ~1.5 hours.
2. **No pre-training, therefore no transfer experiment.** The paper's actual claim —
   that ViT overtakes CNNs when pre-trained at 14M-300M images — is untouched and
   untouchable here. Everything in this folder lives in the regime the paper says ViT
   should lose in.
3. **The ResNet comparison is not controlled for augmentation or epoch count.** A
   clean version would run ResNet-20 for 30 epochs with no augmentation, and the ViT
   with ResNet's augmentation, i.e. four runs instead of two.
4. **No hybrid architecture** (Section 3.1: ResNet feature maps as the patch
   sequence), **no higher-resolution fine-tuning with 2-D interpolated position
   embeddings** (Section 3.2), **no relative position embeddings** (the fourth arm of
   Table 8 — it biases attention logits rather than the input, a different mechanism),
   **no label smoothing**, and **no masked-patch-prediction self-supervision**
   (Appendix B.1.2).
5. **GELU is the tanh approximation, not exact erf** (entry 4). Self-consistent and
   gradchecked, but not literally the paper's function.
6. **Attention is the naive quadratic implementation.** At N=65 that is irrelevant;
   at the paper's N=197, with no fused kernel and no autograd, it would dominate.
7. **The decoupled-vs-L2 question is answered empirically, not textually.** What the
   paper's released Flax code actually does was not checked, only what its text says
   and what each reading does at this scale.

---

## Figures

Every script in this folder saves what it computed. All six are rendered inline here
so the results are readable on GitHub without opening files.

### Gradient check (entry 5)
![gradcheck summary](figures/gradcheck_summary.png)

### Why the first run died (entry 7)
![weight decay investigation](figures/weight_decay_investigation.png)

### Main run, 30 epochs (entry 8)
![training curve](figures/training_curve.png)

### Mean attention distance and entropy per layer, during training (Section 4.5)
![attention distance](figures/attention_distance.png)

### Class-token attention to image patches, per layer (Figure 6)
![attention maps](figures/attention_maps.png)

### Principal components of the learned patch projection E (Figure 7 left)
![embedding filters](figures/embedding_filters.png)

### Position-embedding cosine similarity on the patch grid (Figure 7 centre)
![position embedding similarity](figures/pos_embed_similarity.png)

### Positional-embedding ablation (entry 9, Table 8)
![pos embed ablation](figures/pos_embed_ablation.png)

## Weights & Biases runs

Live logging, project `papers-from-scratch`, entity `srjnupadhyay-pune-university`.

| run | what it is |
|---|---|
| [`ih8v53p0`](https://forge.coreweave.com/wandb/srjnupadhyay-pune-university/papers-from-scratch/runs/ih8v53p0) | first 30-epoch run, Table 3 literal, collapsed to chance (entry 7) |
| [`47j5ofz1`](https://forge.coreweave.com/wandb/srjnupadhyay-pune-university/papers-from-scratch/runs/47j5ofz1) | main 30-epoch run with decoupled decay, 54.34% test error (entry 8) |
| group `11_vit_wd_investigation` | the five weight-decay diagnostic arms (entry 7) |
| group `11_vit_pos_ablation` | the three position-embedding arms (entry 9) |

Series logged per run: `train/loss_step`, `train/loss`, `train/acc`, `train/lr`,
`train/grad_global_norm`, `train/grad_norm_epoch_mean`, `train/clipped_frac`,
`train/param_global_norm`, `test/loss`, `test/acc`, `test/err`, `time/epoch_sec`, and
`attn_dist/layer{0..3}` plus `attn_entropy/layer{0..3}` — 20 series in total.
