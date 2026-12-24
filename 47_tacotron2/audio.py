"""Numpy mel front end + Griffin-Lim. No librosa. sr 11025, n_fft 1024, hop 512, 40 mels (paper: 24 kHz, 50 ms/12.5 ms, 80 mels)."""
import numpy as np, wave
SR, NFFT, HOP, NMEL = 11025, 1024, 512, 40
WIN = np.hanning(NFFT + 1)[:-1]


def hz2mel(f): return 2595 * np.log10(1 + f / 700)
def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)


def mel_fb(sr=SR, nfft=NFFT, nmel=NMEL, fmin=50., fmax=None):
    fmax = fmax or sr / 2; pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), nmel + 2)); fr = np.linspace(0, sr / 2, nfft // 2 + 1)
    fb = np.zeros((nmel, len(fr)))
    for i in range(nmel):
        lo, c, hi = pts[i:i + 3]; fb[i] = np.maximum(0, np.minimum((fr - lo) / (c - lo), (hi - fr) / (hi - c)))
    return fb * (2 / (pts[2:] - pts[:-2]))[:, None]  # slaney area norm


FB = mel_fb()


def stft(x):
    x = np.pad(x, (NFFT // 2, NFFT // 2), mode="reflect"); n = 1 + (len(x) - NFFT) // HOP
    fr = np.lib.stride_tricks.as_strided(x, (n, NFFT), (x.strides[0] * HOP, x.strides[0])) * WIN
    return np.fft.rfft(fr, axis=1)  # (frames, bins)


def istft(S):
    fr = np.fft.irfft(S, axis=1) * WIN; L = NFFT + HOP * (len(fr) - 1); y = np.zeros(L); w = np.zeros(L)
    for i, f in enumerate(fr): y[i * HOP:i * HOP + NFFT] += f; w[i * HOP:i * HOP + NFFT] += WIN ** 2
    y = y / np.maximum(w, 1e-8); return y[NFFT // 2: L - NFFT // 2]


def logmel(x): return np.log(np.maximum(np.abs(stft(x)) @ FB.T, 1e-5)).astype(np.float32)  # (frames, NMEL) magnitude mel, log compression


def griffin_lim(lm, iters=60, seed=0):
    """lm: log-mel (frames, NMEL) in the raw log scale. Mel -> linear by pinv(FB), then Griffin-Lim phase recovery."""
    mag = np.maximum(np.exp(lm) @ np.linalg.pinv(FB).T, 0); ph = np.exp(2j * np.pi * np.random.default_rng(seed).random(mag.shape))
    for _ in range(iters):
        y = istft(mag * ph); S = stft(y)[:len(mag)]; ph = S / np.maximum(np.abs(S), 1e-8)
    return istft(mag * ph)


def save_wav(path, y):
    y = y / max(1e-6, np.abs(y).max()) * 0.9
    with wave.open(path, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y * 32767).astype("<i2").tobytes())
