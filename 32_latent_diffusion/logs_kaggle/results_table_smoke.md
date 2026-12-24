| metric | pixel DDPM | latent DDPM |
|---|---|---|
| unet params | 414,016 | 415,744 |
| data shape per sample | 1x32x32 = 1024 | 4x8x8 = 256 |
| training steps | 3 | 3 |
| train wall s / step (bs64, this machine) | 0.509 | 0.044 |
| unet fwd MACs / sample | 1.15e+08 | 7.35e+06 |
| sampling MACs / image (T steps + decoder) | 1.15e+10 | 7.42e+08 |
| sampling wall s / image | 2.320 | 0.274 |
| final Frechet distance (n=4) | 642.44 | 106.53 |
| classifier confidence | 0.870 | 0.392 |
| class entropy (max 2.303) | 0.562 | 1.040 |

Autoencoder: test reconstruction mse 0.1899 (data in [-1,1]), latent [4, 8, 8], 31,712 params, scale factor 0.564, AE training 0.4 min wall.
Real-test reference confidence 0.923, class entropy 2.297.
