# 13 Faster R-CNN, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs13-faster-rcnn-cpu (CPU, internet on, private). Source of truth: branch paper/13-faster-rcnn, folder 13_faster_rcnn/.
Rebuild after any code change (repo root):
    python tools/make_notebook.py tools/kaggle/queue/13_faster_rcnn/pfs13-faster-rcnn-cpu.ipynb 13_faster_rcnn "boxes.py conv2d.py dense.py frcnn.py maxpool.py optimizer.py roi_pool.py voc_data.py train.py test_gradcheck.py figures.py run_kaggle.py" 13_faster_rcnn "test_gradcheck.py --fast" "run_kaggle.py --smoke" "run_kaggle.py --full DEADLINE" 150
then patch it: BLAS threads = 1, WANDB_CONSOLE=off, gradcheck timeout 1800, wandb sync + wandb_offline.zip + checkpoints.zip. The patched notebook in this folder is the current one.

## Launch
    cd tools/kaggle/queue/13_faster_rcnn && kaggle kernels push -p .
Optional Kaggle secret WANDB_API_KEY (else offline, zipped). Accelerator None.

## What runs
install -> embed files -> wandb fallback -> gradcheck --fast (20 param tensors, eps sweep with the RoI-pool bug; the full 3-bug sweep log is committed from the Mac) ->
REAL-data smoke (downloads VOC2007 trainval 460 MB from pjreddie.com, builds the 112px cache, alt + joint at tiny size, figures) ->
full: alternating (4-step) and joint training in PARALLEL, 1 thread each, 300 iters per stage (joint = 1200 steps), batch 8, lr 0.01, 500 val images, then figures.
Every training loop checks a time slice; train.py reserves 15% of its deadline for the evals (3 for alt, 1 for joint). Notebook deadline 150 min, hard kill at left*60+600 s.
Estimate: gradcheck 10-15 min, smoke + download 8-10 min, full up to ~110 min => about 130-150 min total. If Kaggle is slower than ~3.5x the Mac the time slices cut stages short (log prints "stopped by time slice"): fewer steps, no crash.

## Checked locally
Gradcheck PASS (Mac, full). Smoke of both schemes plus figures on real VOC (about 15 s each). Embedded files byte-identical to the folder. Every code cell parses.
NOT checked: the notebook was not executed end to end locally (standing rule: no local runs beyond gradcheck and a 60 s smoke), and the VOC download path (voc_data.ensure_voc) is untested because the tar was already cached on the Mac.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs13-faster-rcnn-cpu -p 13_faster_rcnn/kaggle_out
out.zip (logs/alt_s0.json joint_s0.json *.log gradcheck.* driver_summary.json), figs.zip (figures/main_*.png), wandb_offline.zip, checkpoints.zip.
Check first: logs/driver_summary.json (any rc != 0) and the *.log files for "stopped by time slice".
Then commit alt_s0.json, joint_s0.json, driver_summary.json, *.log and figures/main_*.png (not smoke_*) and add JOURNAL entry 5 with the numbers.
