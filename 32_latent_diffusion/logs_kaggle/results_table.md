| metric | pixel DDPM | latent DDPM |
|---|---|---|
| unet params | 414,016 | 415,744 |
| data shape per sample | 1x32x32 = 1024 | 4x8x8 = 256 |
| training steps | 800 | 3200 |
| train wall s / step (bs64, this machine) | 4.698 | 0.289 |
| unet fwd MACs / sample | 1.15e+08 | 7.35e+06 |
| sampling MACs / image (T steps + decoder) | 2.87e+10 | 1.84e+09 |
| sampling wall s / image | 6.915 | 0.439 |
| final Frechet distance (n=96) | 108.72 | 30.18 |
| classifier confidence | 0.751 | 0.741 |
| class entropy (max 2.303) | 1.943 | 2.156 |

Autoencoder: test reconstruction mse 0.0174 (data in [-1,1]), latent [4, 8, 8], 31,712 params, scale factor 0.636, AE training 11.6 min wall.
Real-test reference confidence 0.974, class entropy 2.298.
