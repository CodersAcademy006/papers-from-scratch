"""Europarl v8 de-en (OPUS, moses format), real bilingual text.
train = lines [0, N_TRAIN), held out = lines [HELD_START, HELD_START+N_HELD),
a later stretch of the same corpus, never seen during learning."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
N_TRAIN, HELD_START, N_HELD = 200_000, 300_000, 10_000


def load(lang, n_train=N_TRAIN, n_held=N_HELD):
    with open(os.path.join(D, f"{lang}.txt"), encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    return lines[:n_train], lines[HELD_START:HELD_START + n_held]
