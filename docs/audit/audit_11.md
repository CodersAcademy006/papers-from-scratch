# Audit: papers 11, 13, 15-20 (read-only; nothing trained or run; 12 and 14 excluded)

Grades: 0 REPRODUCED, 7 PARTIAL, 1 FAILED. Headline numbers match committed logs for all 8.
Hours are rough estimates, not measured. CuPy ports do not exist yet; porting time is not included.

| # | Paper | Grade | Headline matches log? (file) | Code gaps vs paper | Smallest run that raises grade |
|---|---|---|---|---|---|
| 11 | ViT | PARTIAL | Yes: 54.34% test err (`logs/train_vit_main.log`) | hybrid; hi-res fine-tune with pos-emb interpolation; relative pos emb; label smoothing; self-supervised; exact GELU | ViT vs ResNet-20, matched aug/schedule, 5k/15k/50k images, 3 seeds, to show gap closing with data. T4 (CuPy), 4-6 h. JFT/ImageNet-21k headline: INFEASIBLE (private 303M data; TPU-scale compute) |
| 13 | Faster R-CNN | FAILED | Yes: mAP 0.55% alt / 2.92% joint (`logs_kaggle/alt_s0.json`, `joint_s0.json`) | ImageNet-pretrained ZF/VGG trunk; 600 px; paper N_cls/lambda/proposal counts; RoI 7x7 and 4096 FC; VOC07 test; anchor ablation; Selective Search comparison | Load pretrained ZF (or VGG16) weights into the NumPy layers, ~600 px, joint training 40k+ iters, VOC07 test. T4 (CuPy), 10-14 h incl. eval, may need 2 sessions. From-scratch trunk at this budget is unlikely to get there |
| 15 | GRU enc-dec | PARTIAL (near fail on the claim) | Yes: BLEU 10.35 (`logs/test_bleu.json`) | phrase-pair scoring inside SMT (the central claim); CSLM; phrase/word embedding plots; paper init | Small SMT baseline (Moses, or own phrase table + decoder) with and without GRU phrase score on Europarl de-en. Moses on Kaggle CPU + GRU on T4, 6-10 h; Moses build is the main risk. Full WMT14 348M words with 1000 units: INFEASIBLE |
| 16 | Seq2Seq | PARTIAL | Yes: 6.05 vs 5.54 greedy; 5.96 vs 5.67 beam 5 (`logs/test_bleu_{forward,reversed}.json`) | 4x1000 layers; paper LR schedule; ensembles; SMT n-best rescoring; beam only on 500 pairs; no held-out perplexity | Seeds 1-4 for both arms (8 runs, ~53 min each), beam on all 2000, add test perplexity. Kaggle CPU, ~8 h serial, ~3 h if 3-4 parallel. Grade rises only if the gain holds its sign |
| 17 | Bahdanau | PARTIAL | Yes: 11.73 vs 10.35 (`logs/test_bleu.json`) | beam search; length-30/50 training regimes; long sentences (central claim, Fig. 2); paper dims | Corpus with sentences to 50 words, fixed-vector vs attention, BLEU by length. T4 (CuPy), 8-12 h |
| 18 | Transformer | PARTIAL (closest to REPRODUCED) | Yes: 13.74 (`logs/base.json`) | beam + length penalty; checkpoint averaging; three-way tying/BPE; most Table 3 ablations; parsing | 3 seeds each of Transformer and RNNsearch, matched wall-clock, to convergence. Kaggle CPU, ~5-6 h |
| 19 | BERT | PARTIAL | Yes: ppl 178.0 / 166.6, NSP 64.0% (`logs/main.json`, `noNSP.json`) | fine-tuning GLUE/SQuAD (the paper's evidence); WordPiece; attention dropout; no-NSP arm is not the paper's ablation | Longer pretrain (~30k steps), then fine-tune on SST-2 (small labelled subset), pretrained vs random init, 3 seeds. T4 (CuPy), 3-5 h. Params from the old run are not in the repo, so pretrain again |
| 20 | GPT-2 | PARTIAL | Yes: ppl 35.71 / 33.93 / 35.05 (`logs_kaggle_long/train_*.log`, step 5000 EVAL) | zero-shot tasks (the central claim); WebText; model-size sweep; full-val, context curve and samples never produced | (a) Completeness only: raise `final` timeout (900 s) and print SWEEP before the full-val pass; Kaggle CPU ~5 h; grade stays PARTIAL. (b) To raise: 3 model sizes (~1M-20M) with a zero-shot probe (e.g. CBT/LAMBADA-style) showing gain with size. T4 (CuPy), 9-12 h, outcome uncertain. Paper-level zero-shot (117M-1.5B on 40 GB): INFEASIBLE |

## Notes

- 11: central claim untested. ViT vs ResNet inconclusive (ResNet test error swings 15 points between epochs). Position-embedding spread 0.1 point vs SE 1.1. First collapsed run has no committed log. Journal entry 10 still says small-data claim "reproduced"; report correctly contradicts it.
- 13: report is honest. RPN beats random at top-5 (17.5% vs 3.5%), barely at 64 (33 vs 27%). Joint run used ~10 of 117 available minutes, so budget was badly underused.
- 15: standalone translation, not the paper's experiment. Report says so.
- 16: one seed; gain comparable to epoch-to-epoch val noise (sd 0.3-0.4). LR-decay CLI args not logged; a faster-decay first pair stalled (kept in `logs/run1_fast_decay/`).
- 17: one seed; 24 effective epochs with optimiser restart; margin appears only in last 8 epochs (ep-16 checkpoint scored 10.27, below baseline). Journal entry says baseline "does not fall off", so length claim untested.
- 18: beats both recurrent models, but one seed, all runs deadline-stopped in epoch 5, baselines differ in optimiser and budget. 1-head beat 4-head (14.09 vs 13.74). Positional-encoding ablation is not a paper row.
- 19: one seed; no-NSP beats main on MLM. Full-run console logs not committed, JSON only.
- 20: all three long runs ended rc 1 on the final stage; reported numbers use 16,384 val tokens against full-split bigram baseline (65.0). No result json or params.
- Common: corpus for 15-18 is not committed (`15_gru/data`); any rerun must upload it or Europarl to Kaggle first. No weights committed for any of the 8, so evaluation-only fixes are not possible without retraining (unless Kaggle outputs still hold params).
