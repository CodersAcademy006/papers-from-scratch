# 24 Word2Vec journal

## 2026-12-25 results from the Kaggle run (CPU, 4 variants in parallel, 3 epochs each)

### Deviations first
- Corpus is text8 (17M tokens, 71,290 words at min_count 5, 16.7M in-vocab tokens), not the billion-word news corpora of the papers. Absolute accuracies are not comparable to the papers' tables. Only the ordering of variants on the same data is informative.
- Plain minibatch SGD (batch 2048 pairs, duplicate rows summed), not per-example hogwild SGD. lr 0.025 linearly decayed to 0, dim 100, window 5 (dynamic), 5 negatives, subsampling t=1e-4 (paper 2 uses 1e-5 on far more data). Chosen for text8 size, not taken from the papers.
- CBOW is a much weaker setup here than skip-gram for a mechanical reason: one CBOW example is one centre word (about 25M examples over 3 epochs, 12.4k optimizer steps) while skip-gram makes one example per (centre, context) pair (about 152M examples, 74k steps). With the same epochs and the same lr, CBOW gets 6x fewer updates. The CBOW numbers below measure that under-training as much as the CBOW architecture. They do not show CBOW is worse in general.
- Single seed (0) for each variant. No error bars. Gaps of a few points are not established.
- Two accuracy numbers are reported. "covered" = only questions whose four words are all in vocab (17,827 of 19,544). "uncovered=wrong" counts the other 1,717 as wrong. "top-30k" restricts the answer search and the questions to the 30,000 most frequent words (12,268 questions), which is the usual text8 convention and gives higher numbers. WordSim353 uses the 351 pairs in vocab.
- Housekeeping: the two Kaggle kernels were named by paper (pfs24, pfs27) but the outputs pulled from them came back swapped (the pfs24 slug held the DCGAN output, the pfs27 slug held the word2vec output). I assigned by file content, which is unambiguous (w2v logs vs dcgan.py and MNIST).

### Setup
One numpy sigmoid-output kernel with hand-written backward covers skip-gram and CBOW, each with negative sampling or Huffman hierarchical softmax (code in `w2v.py`). Gradcheck (float64, real text8 batch, all four variants, Win and Wout): median relative error 2e-8 to 9e-8, worst 7e-6 (`logs/gradcheck.log`, `figures/gradcheck_summary.png`). The Kaggle notebook ran gradcheck, a smoke of all four variants, then the four full runs. Wall time 2,133 s (sg_ns), 5,449 s (sg_hs), 957 s (cbow_ns), 1,709 s (cbow_hs). None hit the deadline.

### Results (Google analogy, 3CosAdd, full vocab, covered questions; plus WordSim353)
| variant | sem | syn | all | all, uncovered=wrong | top-30k all | WordSim rho | examples |
|---|---|---|---|---|---|---|---|
| sg_ns | 0.146 | 0.260 | 0.213 | 0.194 | 0.286 | 0.657 | 151.7M |
| sg_hs | 0.326 | 0.239 | 0.275 | 0.251 | 0.354 | 0.694 | 151.8M |
| cbow_ns | 0.019 | 0.024 | 0.022 | 0.020 | 0.028 | 0.358 | 25.3M |
| cbow_hs | 0.125 | 0.128 | 0.127 | 0.116 | 0.163 | 0.529 | 25.3M |

Figure: `figures_kaggle/comparison_variants.png` (accuracy and rho during training, per-section bars). Per-variant curves and section plots: `figures_kaggle/*_curves.png`, `*_sections.png`. Raw: `logs_kaggle/*_results.json`, `*.log`, table `logs_kaggle/results_table.md` (built by `make_comparison.py`).

What the numbers say, with limits:
- Skip-gram beats CBOW on analogies by a wide margin here (0.21-0.28 vs 0.02-0.13). Given the 6x update gap above, this is confounded with training amount. A fair test would equalize updates (more CBOW epochs or per-example updates). Not done.
- On skip-gram, hierarchical softmax beat negative sampling on semantic questions (0.326 vs 0.146) and slightly lost on syntactic (0.239 vs 0.260). This is the reverse of the usual claim that NS wins at scale, plausibly because text8 is small and 3 epochs with t=1e-4 is not tuned for NS. One seed; I would not call the semantic gap robust until a second seed agrees. The per-section bars show where it comes from: capital-world 0.349 vs 0.134, city-in-state 0.275 vs 0.094, capital-common-countries 0.601 vs 0.387, all in HS's favour.
- HS was 2.6x slower than NS for the same examples.
- Both skip-gram variants have the strongest sections on nationality-adjective (0.60-0.61) and capital-common-countries; weak on opposite (0.05-0.07), adjective-to-adverb (0.06-0.09), superlative (0.06-0.10).

### Nearest neighbours (skip-gram NS, full tables for the other three in `logs_kaggle/results_table.md`)
- france: belgium spain italy netherlands alsace vichy napol napoleon
- january: march december february april september november july june
- two: three zero five four six one seven eight
- dog: keeshond dogs breed cat hound breeds hounds rat
- computer: computers hardware programmable edvac computing bootstrap bios minicomputer
- king: pretender valdemar wenceslaus canute anjou lothair fealty pepin
- good: bad luck everybody egun surely damn everyone deadlines (weak, text8 has little sentiment text)
- paris: rodin venice montparnasse bordeaux bologna conservatoire france louvre (mixed: Paris the city and Paris-related names)

Skip-gram neighbours are semantically clean for common nouns, months and numbers, and noisier for rare words (keeshond, egun) because text8 has few occurrences of them. CBOW neighbours are broader topically (france -> spain poland italy russia germany) and noisier on the NS variant (dog -> quixote shirt ain wanna), consistent with under-training.

### Not established
- No seed repeats, no equal-update CBOW comparison, no hyperparameter sweep, no billion-word corpus. Nothing here reproduces the paper's absolute accuracies.
- wandb ran offline inside the notebook; runs were not synced from this session.

## 2026-12-23 earlier state
Implementation, gradcheck and local smoke on real text8 were done before the Kaggle run (see `HANDOFF.md`, kept for history). The local 2M-token pilot of sg_ns moved WordSim rho from -0.03 to 0.17 in one epoch, which matches the full run's early curve shape.
