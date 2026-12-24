# 22 - LoRA: Low-Rank Adaptation of Large Language Models

Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen. 2021. arXiv:[2106.09685](https://arxiv.org/abs/2106.09685). Issue #17.

Category E (Transformer / LLM core).

---

## Entry 1 - Read the paper, plan (2026-12-24)

Read Sections 1-4 and the empirical-study part of Section 7.

- Frozen pretrained W0 (d x k). Update is a low-rank product: h = W0 x + (alpha/r) B A x, B (d x r), A (r x k), r << min(d, k).
- Init: A random Gaussian, B = 0, so delta W = BA = 0 at step 0 and the adapted model starts exactly at the pretrained one.
- Scale alpha/r (Sec 4.1): alpha is set to the first r tried and not tuned, so changing r needs little lr re-tuning.
- Merge for deployment: W = W0 + BA, no extra inference latency (the advantage over adapters). Switching tasks = subtract BA, add another.
- Paper applies LoRA to attention Wq, Wv of GPT-3 / RoBERTa. Its Section 7 finds delta W has very low intrinsic rank (r = 1-4 already competitive).

**Setup chosen (deviation, on purpose).** A numpy transformer of useful size would not fit the CPU budget, and the thing being tested is the low-rank update and its merge, not attention. So: MLP 784-256-256-10, pretrained on MNIST digits 0-44999, adapted to MNIST rotated by 90 degrees (same labels) using a small adaptation set. LoRA is placed on all three weight matrices; biases are frozen under LoRA. Arms: full finetune, last layer only, LoRA r in {1,2,4,8} with alpha = 16 fixed. Learning rate per arm picked on a held-out rotated validation split (never on test). Ablations: alpha in {4, 64} at r=4, and a nonzero B init (std 0.1) to show why B=0 matters. Adaptation-size sweep N in {200, 500, 2000, 8000}.

## Entry 2 - Implementation and gradcheck (2026-12-24)

Files: `lora.py` (Lin with LoRA path, MLP, Adam, CE), `mnist_data.py`, `test_gradcheck.py`, `run_experiment.py`.

Manual backward for y = x W0^T + b + s (x A^T) B^T: dB = s dy^T h, dA = (s dy B)^T x, dx = dy W0 + (s dy B) A, with h = x A^T.

**Gradcheck** (`logs/gradcheck.log`, float64, 3-layer MLP, r=3, alpha=6, nonzero B so dA is not trivially zero). Every tensor incl. frozen W0 and b: worst per-tensor median relative error 1.35e-10; dx 1.4e-10; full and last-layer modes also about 1e-10.

**Noise vs bug** (eps sweep): worst median 2.0e-5 (eps 1e-2), 2.0e-7 (1e-3), 2.0e-9 (1e-4), 9.4e-11 (1e-5), 2.0e-9 (1e-6), 1.5e-8 (1e-7), 8.8e-7 (1e-9). That is a U: truncation error falls as eps^2, roundoff rises as 1/eps. A flat floor would mean a bug.

**Negative control**: dropping the alpha/r factor in dB gives worst median 0.33 and the check fails, so it can fail.

Other checks (all in the same script): B=0 init gives output identical to the base model (max diff 0.0); merged W0+sBA logits match unmerged to 5e-15; numerical rank of delta W is 3 for r=3; trainable count equals sum r(in+out) over layers.

## Entry 3 - Smoke on real data (2026-12-24)

`run_experiment.py --mode smoke` on real MNIST (5000 pretrain images, 200 adapt, 2 epochs) hits every code path: pretrain, lr sweep, 6 main arms, 3 ablations, N sweep, merge check, figures, wandb (offline, group `22_lora_smoke`). Numbers there mean nothing (2 epochs).

Quick local check at real scale (not saved as a result): after 3 pretrain epochs, 2000 rotated examples, 40 epochs, alpha 16: LoRA r=1 lr 1e-2 gives 0.81 shifted test acc, r=4 gives 0.875, r=8 gives 0.893, and r=4 at lr 3e-2 diverges to chance (0.089). Last-layer-only reached 0.93 val and full finetune 0.96 val in the first part of the lr sweep. So the experiment has signal, and the lr sweep matters.

Numpy on this Mac prints spurious "divide by zero / overflow encountered in matmul" RuntimeWarnings (Accelerate on macOS, numpy 2.1); results are finite and gradcheck passes with them, so they are noise, not bugs.

## Entry 4 - Full run, local Mac (2026-12-24)

`python3 run_experiment.py --mode full --deadline 150`, 33.4 min on the Mac (offline wandb, single-thread BLAS). Raw log `logs/local_full.out`, numbers `logs/results_full.json`, tables `logs/results_full.md`, figures `figures/*_full.png`. 5 seeds main arms, 3 seeds ablation and N sweep, 10,000 shifted test images. The Kaggle copy of this run (`pfs22-lora-cpu`) is still going; if it finishes it gets its own entry.

Pretrained MLP: 97.24% on original MNIST, 11.7% on the rotated test set. Shifted test accuracy after adapting on 2000 rotated images:

| arm | trainable | shifted test acc | original-task acc after |
|---|---|---|---|
| full FT | 269,322 (100%) | 0.9270 +- 0.0015 | 0.552 |
| last layer only | 2,570 (1.0%) | 0.9006 +- 0.0027 | 0.163 |
| LoRA r=1 | 1,818 (0.7%) | 0.8390 +- 0.0094 | 0.309 |
| LoRA r=2 | 3,636 (1.4%) | 0.8791 +- 0.0059 | 0.360 |
| LoRA r=4 | 7,272 (2.7%) | 0.9017 +- 0.0060 | 0.311 |
| LoRA r=8 | 14,544 (5.4%) | 0.9168 +- 0.0030 | 0.286 |

What it says, including the parts that do not flatter LoRA:
- Accuracy rises with rank (0.839 to 0.917). LoRA r=8 gets within 1 point of full fine-tuning with 5.4% of the parameters. r=4 only ties the last-layer-only baseline (0.9017 vs 0.9006, within the seed spread), so on this task LoRA does not clearly beat the cheapest baseline at equal budget. Full fine-tuning is best everywhere.
- At N=200 adaptation images r=4 and r=8 edge past full FT (0.766 / 0.782 vs 0.762); from N=500 up full FT is ahead or tied. Seeds: 3, gaps at N=200 are within noise.
- The paper's claim that LoRA forgets less is NOT supported here: original-task accuracy collapses for every arm (0.16 to 0.55). Full FT keeps the most. The task shift (rotation) conflicts with the original task, so all methods overwrite it.
- Merge check passes: W0 + sBA matches the unmerged forward to max logit diff 1e-13 for every rank.
- Merged vs unmerged latency in the table is wall time on a loaded Mac, not a clean benchmark. Direction (merged faster) matches expectation; do not quote the ms values.
- Ablation (r=4): alpha 4 / 16 / 64 gives 0.9009 / 0.9017 / 0.8946; B init 0.1 gives 0.9045. All inside about 1 point, no clear winner from 3 seeds.
- lr sweep was seed 0 on a 2000-image validation split; lr 0.03 diverges for r>=2 (val 0.095, chance).

Deviation from the paper unchanged: MLP on rotated MNIST, not attention in a transformer.


## Re-verification (2026-12-24, after merge)

These gradchecks were not re-run by me before merging. Re-run from a clean checkout of main: `logs/gradcheck_rerun_1224.log`. GRADCHECK PASS; negative control fails as it should, merge diff 5e-15.
