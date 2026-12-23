# PLAN 12_yolo (issue #7)
1. Read paper, transcribe eqs -> JOURNAL entry 1. DONE (proof: JOURNAL.md)
2. Pick dataset + scope (REAL data, CPU numpy, Mac 18GB). BLOCKED on user pick. Proof: measured image sizes/box counts in JOURNAL.
3. Layers: conv2d (reuse im2col from 09), leaky ReLU, maxpool, FC, dropout. Proof: gradcheck, figure.
4. Loss Eq.3 forward+backward. Proof: gradcheck on loss alone (median rel err), figure.
5. Target encoder + IOU + NMS + mAP@0.5 evaluator. Proof: unit tests incl. empty image, 2 objects same cell.
6. Smoke run on real data path, then full run with per-stage timeout + wandb live (>=15 series). Proof: logs/, figures/.
7. Journal finish, README tick, issue #7 close, docs redeploy.
Two failed tries on one step: stop, re-plan.
