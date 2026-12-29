"""Audio augmentation for both channels of one conversation. Training only. It keeps timing, so labels still hold."""

import numpy as np
from scipy.signal import lfilter, oaconvolve

RATE = 24000


def augment(a, b, rng, rate=RATE):
    """a, b: the two speakers' audio. Returns augmented copies of the same length."""
    channels = [a.astype(np.float32), b.astype(np.float32)]
    # Room echo: direct sound plus a decaying noise tail, only ever after the source.
    for i, x in enumerate(channels):
        if rng.random() < 0.3:
            t = np.arange(int(rate * rng.uniform(0.1, 0.4))) / rate
            tail = rng.standard_normal(len(t)) * np.exp(-6.9 * t / t[-1])
            tail *= rng.uniform(0.1, 0.5) / np.linalg.norm(tail)
            tail[0] = 1
            channels[i] = oaconvolve(x, tail.astype(np.float32))[: len(x)]
    clean = list(channels)
    # Speech level: RMS of the loudest tenth, since most of each channel is silence.
    level = [np.sqrt(np.mean(np.sort(np.square(x[::10]))[-max(len(x) // 100, 1):])) + 1e-6 for x in clean]
    for i, x in enumerate(clean):
        if rng.random() < 0.6:  # the other speaker leaking into this microphone
            delay = int(rng.integers(rate // 200))
            other = np.concatenate([np.zeros(delay, np.float32), clean[1 - i][: len(x) - delay]])
            x = x + 10 ** (rng.uniform(-30, -15) / 20) * other
        if rng.random() < 0.7:  # background noise, white to rumbly
            noise = lfilter([1], [1, -rng.uniform(0, 0.95)], rng.standard_normal(len(x))).astype(np.float32)
            x = x + noise * (level[i] * 10 ** (-rng.uniform(10, 30) / 20) / noise.std())
        if rng.random() < 0.3:  # dropped packets
            x = x.copy()
            packet = rate // 50
            for start in np.flatnonzero(rng.random(len(x) // packet) < rng.uniform(0.005, 0.03)):
                x[start * packet : (start + 1) * packet] = 0
        channels[i] = np.clip(x * 10 ** (rng.uniform(-10, 6) / 20), -1, 1).astype(np.float32)
    return channels
