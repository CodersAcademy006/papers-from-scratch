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
