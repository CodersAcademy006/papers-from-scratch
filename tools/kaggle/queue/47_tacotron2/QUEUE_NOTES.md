# 47 Tacotron 2 (numpy spectrogram predictor), Kaggle CPU notebook (queued, NOT launched)

Kernel srijan1upadhyay/pfs47-tacotron2-cpu (CPU, internet on, private). Source: branch paper/47-tacotron2, folder 47_tacotron2/ (embeds audio.py prep_data.py tacotron2.py train.py figures.py test_gradcheck.py run_kaggle.py).
Rebuild: python tools/make_notebook.py tools/kaggle/queue/47_tacotron2/pfs47-tacotron2-cpu.ipynb 47_tacotron2 "audio.py prep_data.py tacotron2.py train.py figures.py test_gradcheck.py run_kaggle.py" 47_tacotron2 "test_gradcheck.py" "run_kaggle.py --smoke" "run_kaggle.py --full DEADLINE" 120
then python patch_nb.py <notebook> (threads=1, WANDB_CONSOLE=off, stage timeouts gradcheck 300 / smoke 1200 / full left*60+180, wandb sync of src/logs/wandb + wandb_offline.zip). The notebook here is the patched one.

Launch: cd tools/kaggle/queue/47_tacotron2 && kaggle kernels push -p .   (optional secret WANDB_API_KEY, else offline)

Stages: install -> files -> gradcheck -> REAL-data smoke (curl-streams LJSpeech tar.bz2, keeps 60 short clips, 12 steps, eval, free run, figures, Griffin-Lim wavs) -> full -> wandb sync -> zip.
Full: stream-download short utterances (<=50 chars, 1218 clips; tar order is random so about the whole 2.7 GB is read; the Mac got 498 clips in the 15 min cap, Kaggle cap is 25 min), then TWO runs in parallel (1 BLAS thread each): location-sensitive attention (paper) and no-location ablation, until the 120 min deadline (checked inside the batch loop), eval every 200 steps, figures for both.
Estimate 100-120 min (deadline-bound), a few thousand steps per arm. Open question: whether alignment emerges in that budget.
Verified locally: gradcheck PASSED, real-data smoke via run_kaggle.py --smoke SMOKE OK (248 s on a loaded Mac incl. download), every notebook cell compiles. NOT done: whole-notebook end-to-end local dry run (user stopped local compute), no training run anywhere yet.
Pull when COMPLETE: kaggle kernels output srijan1upadhyay/pfs47-tacotron2-cpu -p /tmp/pfs47 ; unzip out.zip (logs/) and figs.zip into 47_tacotron2/, commit logs, figures, logs/audio/*.wav, add a JOURNAL entry.
