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

## Entry 4 - Full run (PENDING)

Full run goes to Kaggle CPU (`tools/kaggle/queue/22_lora/`). Results, figures, wandb link and merge/latency table to be added here after the run.
