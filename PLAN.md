# HANDOFF 2026-12-23 night (main session)

## 12_yolo (issue #7)
- Done: paper read, JOURNAL entries 1-2, layers + Eq.3 loss + encode/NMS/mAP, gradcheck green, train.py, smoke + 64-img overfit ok.
- RUNNING on Kaggle: srijan1upadhyay/yolo-voc112-train (40 epochs, offline wandb, 9h deadline). Dataset srijan1upadhyay/yolo-voc112-code.
- Next: `kaggle kernels status srijan1upadhyay/yolo-voc112-train`, then `kaggle kernels output srijan1upadhyay/yolo-voc112-train -p 12_yolo/kaggle_out`; copy logs/train_main.json, plot curves + sample detections, `wandb sync` the offline run, finish JOURNAL (results, deviations: 112px input, small channels, val split not test, 856/7844 GT lost to cell collisions), tick README, close #7.

## 14_lstm
- Done: gradcheck vs truncated gradient green, Reber sweep script, remember-first-symbol sanity (lr0.5 solves in ~12k seqs).
- Problem: 4-1 arch, lr 0.1/0.2/0.5, 0 of 8 trials reach all-correct in 60k seqs (paper solves in ~10-20k). Failure is always the last-memory position (net predicts T for P). Sweep killed. Results so far in logs/results.json.
- Next: scratchpad/diag.py tests input-gate bias -1 and 3-2 arch; suspect gate/drift init, then rerun sweep. No journal entry 2+ yet.

## Read-ahead notes written (entry 1 only): 13, 15, 16, 17, 18. PDFs for 36 arXiv papers sit in each folder as paper.pdf (gitignored). 14 and 20 PDFs fetched too.

## Agents (worktrees, branches pushed by them): paper/24-word2vec, paper/25-bpe, paper/26-gan, paper/28-vae. Each leaves HANDOFF.md in its folder. README not ticked for any.

## Not committed on purpose: PROPOSED_150_PAPERS.md (agent hunt, only 5 of 150 ids verified).

## Agent hand-back: 26_gan (branch paper/26-gan, issue #21, see 26_gan/HANDOFF.md on that branch)
- Done: maxout layers, D and G-through-D backward, minimax + non-saturating losses, train.py, Parzen/NN/diversity metrics, gradchecks green, JOURNAL entries 1-6.
- Measured: lr 0.1 diverged in 67 iters, lr 0.05 D wins, lr 0.01/0.005 balanced. Parzen baselines: blurred reals 236 nats > real train images 145 (metric unreliable).
- RUNNING on Kaggle, no results yet: srijan1upadhyay/gan26-a-nonsat-lr01, gan26-b-minimax-lr01, gan26-c-nonsat-k2, gan26-d-nonsat-lr02 (offline wandb, needs wandb sync).
- Next: fetch kernel outputs, run `python figures.py <tag>`, finish JOURNAL, merge branch after review.

## Agent hand-back: 25_bpe (branch paper/25-bpe, issue #20, see 25_bpe_tokenizer/HANDOFF.md on that branch)
- Done: bpe.py (Algorithm 1 verbatim + heap/inverted-index learner + encode/decode), 11/11 tests on real Europarl de-en, merges and held-out segmentation identical to subword-nmt 0.3.8 on 5k lines / 300 merges, JOURNAL entries 1-5, Kaggle dataset srijan1upadhyay/bpe25-europarl-code.
- Deviations: tie-break max (freq, pair) not first-max (changes Fig.1 toy merges; verbatim rule kept in naive fn), regex tokenizer instead of Moses.
- Blocked: Kaggle refused push, "Maximum batch CPU session count of 5 reached". No full run, figures, online wandb or results yet.
- Next: when a CPU slot frees, push kernel srijan1upadhyay/bpe25-run.
- NOTE: Kaggle account srijan1upadhyay has a 5 concurrent CPU session cap, 5 already busy (yolo + 4 gan). Use another account or wait.

## Agent hand-back: 28_vae (branch paper/28-vae, issue #23, see 28_vae/HANDOFF.md on that branch)
- Done: vae.py (Gaussian enc, Bernoulli dec, analytic KL, reparam, Adagrad, hand backward), train.py with wandb, manifold.py, marginal_ll.py (HMC), run_fig2.py all smoke-tested on real MNIST. Gradcheck green first run (median ~1e-9, KL closed form 2.8374 vs MC 2.8399).
- Measured: Adagrad lr 0.01 best (train ELBO -153.5 after 2 epochs), 0.02 -158.3, 0.1 diverged. HMC vs importance sampling marginal LL agree within 0.06 nats on 8 test images, both above ELBO.
- Not done: full Fig.2 runs (Nz 3/5/10/20/200), 2-D manifold, binarised run, Nz=3 marginal LL, JOURNAL.md.
- Blocked: all 3 Kaggle pushes refused (5 CPU session cap on srijan1upadhyay). Dataset srijan1upadhyay/vae28-code exists. Next: `kaggle kernels push -p kA` then kB, kC from 28_vae/kaggle once slots free.
- Deviations: wake-sleep baseline skipped, gray-valued MNIST targets plus planned binarised run, init sd 0.01, ~60 epochs not 1e8 samples.

## Agent hand-back: 24_word2vec (branch paper/24-word2vec, issue #19, see 24_word2vec/HANDOFF.md on that branch)
- Done: numpy skip-gram + CBOW, each with negative sampling or Huffman hierarchical softmax, hand backward; data/vocab/subsampling; Google analogy + WordSim353 eval; train.py (wandb, timeouts); Kaggle driver kaggle/run_kaggle.py. Gradcheck green on all 4 variants (median 2e-8 to 9e-8). Smoke runs on real text8 hit every code path.
- Measured: local 2M-token pilot (killed at 83%) WordSim rho 0.17, analogy ~0.001, so it learns, scale is the limit.
- Not done: Kaggle dataset + kernel, full run, JOURNAL.md.
- Deviations: minibatch SGD (2048, summed duplicate rows) not hogwild; t=1e-4, dim 100, window 5, 5 negatives; SGD with linear lr decay.
- Next: build the Kaggle dataset, push kaggle/run_kaggle.py as script kernel (steps in HANDOFF.md), then write JOURNAL.md. Needs a free CPU slot (cap 5).
