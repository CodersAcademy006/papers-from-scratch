# 32 Latent Diffusion, Kaggle CPU notebook (queued, NOT launched)

Kernel id srijan1upadhyay/pfs32-latent-diffusion-cpu (CPU, internet on, private). Files: pfs32-latent-diffusion-cpu.ipynb, kernel-metadata.json.
Source of truth: branch paper/32-latent-diffusion, folder 32_latent_diffusion/. Rebuild after code change (repo root), then re-apply the two cell patches (BLAS=1/WANDB_CONSOLE=off in cell 1, wandb zip in last cell):
    python tools/make_notebook.py tools/kaggle/queue/32_latent_diffusion/pfs32-latent-diffusion-cpu.ipynb 32_latent_diffusion "layers.py mnist_data.py unet.py autoencoder.py ddpm.py evalnet.py common.py train_ae.py train_diff.py compare.py test_gradcheck.py run_kaggle.py" 32_latent_diffusion "test_gradcheck.py" "run_kaggle.py --smoke" "run_kaggle.py --full DEADLINE" 150

## Launch
    cd tools/kaggle/queue/32_latent_diffusion && kaggle kernels push -p .
Accelerator None. Optional secret WANDB_API_KEY (else offline, zipped).

## What it runs
install -> files -> wandb fallback -> gradcheck (float64, eps sweep, 3 negative controls) -> REAL-MNIST smoke (AE, pixel DDPM, latent DDPM, compare) -> full:
AE 1500 steps (<=12 min) -> pixel DDPM (800 steps, bs64, T=250) and latent DDPM (3200 steps) as two parallel processes -> Frechet distance in classifier-feature space at checkpoints (n=48 mid, n=96 final) -> compare.py figures + logs/results_table.md.
Deadline 150 min whole notebook; training deadline = remaining - 45 min (reserve for pixel sampling); stages have timeouts (gradcheck 1500 s, smoke 900 s).
Estimate: ~110-130 min (pixel steps ~4.5 s each on Kaggle CPU by the 30_ddpm measurement = 60 min, pixel sampling ~14 s/img = 34 min). If slower, the deadline cuts pixel steps (logged) and the journal must say so.
Verified locally: gradcheck passes; run_kaggle.py --smoke exits 0 in 55 s on real MNIST. NOT verified: the full grid and the parallel branch (user rule: no local trials), the notebook was not executed end to end; cells were compiled only.

## Pull when COMPLETE
    kaggle kernels output srijan1upadhyay/pfs32-latent-diffusion-cpu -p /tmp/pfs32
Files: out.zip (logs/*.json, results_table.md, ae_main.npz, latents_main.npz 61MB), figs.zip, wandb_offline.zip.
Check first: logs/diff_pixel.json and diff_latent.json exist, hist last step, evals list. Then unzip into 32_latent_diffusion/, fill JOURNAL entry 3 (results), commit logs/*.json (not npz) and figures, push git push origin HEAD:paper/32-latent-diffusion.
