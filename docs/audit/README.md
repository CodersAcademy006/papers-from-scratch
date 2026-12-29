# Reproduction audit, 2026-12-29

Read-only review of each report, journal and log. Nothing was retrained. Run hours in the detail files are estimates.
REPRODUCED means the paper's central claim is shown with evidence at a stated, usually much smaller, scale.

| Grade | Count | Papers |
|---|---|---|
| Reproduced | 12 | 03, 23, 24, 28, 33, 38, 40, 41, 42, 44, 46, 49 |
| Partial | 27 | 01, 02, 05, 06, 10, 11, 14, 15, 16, 17, 18, 19, 20, 22, 25, 26, 27, 31, 32, 35, 36, 37, 39, 43, 45, 48, 50 |
| Failed | 11 | 04, 07, 08, 09, 12, 13, 21, 29, 30, 34, 47 |

12 and 14 are graded from their own reports, not by this audit. 33, 40, 44 and 49 are weak passes (see notes).

## Updates since the audit

- 01: family-tree experiment run, both bars missed (PR #121). Moved to partial.
- 43: Citeseer 72.98 +/- 0.62 with the authors' feature dropout, bar met (PR #120). Attention stays near uniform, so still partial.
- 48: pretraining benefit held in 3 of 3 seeds, diversity-loss bar missed (PR #122). Still partial.
- 38: synthetic Fig 1 and 2 and a 30-seed CartPole test all met their bar (PR #127). Moved to reproduced.
- 39: TRPO sweep run, interior-lambda bar missed (PR #126). Still partial.
- 14: 1M-sequence run, 3x2 best 18 of 30 against a bar of 90%. Moved from failed to partial.
- 46: 20k-step rerun, dilation bar met (4.574 vs 4.675 bits, 2 seeds). Moved from failed to reproduced, narrow.
- 27: discriminator-feature probe met its bar (95.82 vs about 93 random, MNIST). No guideline ablation, still partial.

Details: [01-10](audit_01.md), [11-20](audit_11.md), [21-30](audit_21.md), [31-40](audit_31.md), [41-50](audit_41.md).
