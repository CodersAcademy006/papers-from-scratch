# 12 YOLO eval, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs12-yolo-eval-cpu (CPU, internet on, private). Source: branch paper/12-yolo-eval, folder 12_yolo/.
What it does: standalone VOC07 val mAP@0.5 of the trained checkpoint (33 epochs, tools/kaggle/out/yolo-voc112-train). No training.
The checkpoint is embedded as float32 (9 MB; the float64 original is 18 MB). On 150 val images float32 and float64 gave the same mAP (0.0174).
Rebuild: scratch dir with the 12_yolo code files + train_main.json + main_f32.npz, then
  python tools/make_notebook.py OUT.ipynb PDIR "conv2d.py dense.py dropout.py maxpool.py optimizer.py yolo_loss.py yolo_net.py yolo_utils.py voc_data.py eval_map.py test_eval.py test_gradcheck.py train_main.json main_f32.npz" 12_yolo "test_gradcheck.py" "eval_map.py --ckpt main_f32.npz --n-val 100 --n-train 30 --full-variants --tag smoke_eval --deadline-min 8" "eval_map.py --ckpt main_f32.npz --n-train 500 --full-variants --tag kaggle_eval --deadline-min DEADLINE" 60
then patched: BLAS threads 1, WANDB_CONSOLE=off, test_eval.py before the smoke, smoke timeout 1500 (VOC download), wandb_offline.zip.
Stages: install, embed, wandb fallback, gradcheck (~5 min), test_eval + real-data smoke (downloads VOC07 trainval 460 MB, builds val/train 112px caches, 100 val imgs), full (2510 val imgs, 6 decode variants, 500 train imgs), wandb sync, zip.
Estimate: 15-25 min on Kaggle CPU (Mac smoke: 100 val + 6 variants = 6 s). Notebook deadline 60 min.
Launch: cd tools/kaggle/queue/12_yolo_eval && kaggle kernels push -p .
Pull: kaggle kernels output srijan1upadhyay/pfs12-yolo-eval-cpu -p /tmp/pfs12eval ; files out.zip (logs/kaggle_eval.json, smoke_eval.json), figs.zip (kaggle_eval.png), wandb_offline.zip.
Checked locally: gradcheck PASS (Mac), test_eval OK, real-data smoke on cached VOC val. Notebook cells run locally only for embed + unpack + test_eval + smoke (not gradcheck or full, per the 60 s rule). NOT checked: the VOC download path (tar was cached), wandb online.
Expected result: mAP near the training-time numbers (0.005-0.016 at epochs 24-32), so the model barely detects; this eval documents that, it does not rescue it.
