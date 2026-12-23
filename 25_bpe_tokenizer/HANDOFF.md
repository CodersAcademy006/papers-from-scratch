# HANDOFF 25_bpe_tokenizer (branch paper/25-bpe, issue #20)

## Done
- bpe.py: Algorithm 1 verbatim (learn_bpe_naive), incremental learner (learn_bpe, heap + inverted index), BPE encode/decode, eow "separate" (paper) and "fused" (subword-nmt).
- test_bpe.py: 11/11 pass on real Europarl de/en (log in logs/test_bpe.log): Fig.1 order, fast==naive, determinism, round trip on held-out text, unseen words, edge cases.
- compare_subword_nmt.py: de 5000 lines / 300 merges -> identical merges and 0 segmentation disagreements (logs/compare_subword_nmt_de_5000_300.json).
- run_experiments.py: smoke passed locally (all paths, offline wandb). kaggle_main.py: Kaggle runner.
- Kaggle dataset srijan1upadhyay/bpe25-europarl-code created (code + de.txt/en.txt, ready).
- JOURNAL.md entries 1-5 written (sourcing, algorithm, data, design, failures).

## Half done / NOT done
- Kaggle kernel srijan1upadhyay/bpe25-run PUSHED 12-23 (version 1, smoke gates then full; 7h deadline). Check `kaggle kernels status srijan1upadhyay/bpe25-run`. Pull output NOT done yet. Metadata is in scratchpad kern/ (main.py = kaggle_main.py, kernel-metadata.json, dataset_sources above); recreate if scratchpad is gone.
- No full run, no figures in figures/, no wandb online runs, no full-scale subword-nmt compare (200k lines x 10k merges), JOURNAL entries 6+ (results, joint-vs-separate, what could be improved) missing.

## Next command
mkdir -p /tmp/kern && cp 25_bpe_tokenizer/kaggle_main.py /tmp/kern/main.py, write kernel-metadata.json (id srijan1upadhyay/bpe25-run, code_file main.py, kernel_type script, enable_gpu false, enable_internet true, dataset_sources [srijan1upadhyay/bpe25-europarl-code]) then `kaggle kernels push -p /tmp/kern` when a CPU session slot is free. Fetch with `kaggle kernels output srijan1upadhyay/bpe25-run -p out`, copy out/logs and out/figures into 25_bpe_tokenizer/, `wandb sync out/wandb/*` (kernel logs offline), then finish JOURNAL.

## Open questions
- Kaggle account at 5-session cap (other agents); which slot to free?
- Local disk was ~2 GB free; data/ (gitignored, 340 MB incl. zip) can be trashed after the Kaggle run.
