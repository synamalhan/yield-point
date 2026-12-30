"""Time one live 80 ms step: Mimi on both channels, then every ensemble member.

    python bench.py aug-s0 aug-s1
"""

import sys
import time

import numpy as np
import torch

from features import DEVICE, FRAME, load_mimi, padding_cache
from predict import load_run
from train import CROP

WARMUP = 20


@torch.no_grad()
def main(runs, steps=1000):
    mimi, models = load_mimi(), [load_run(r).eval() for r in runs]
    padding, past = padding_cache(mimi), None
    # Start with a full window, the slowest case: no model state is cached, the window is recomputed.
    window = torch.zeros(2, CROP, 512, device=DEVICE)
    audio = torch.randn(2, 1, FRAME, device=DEVICE) * 0.1
    times = []
    for _ in range(steps + WARMUP):
        start = time.perf_counter()
        x = mimi.encoder(audio, padding_cache=padding)
        hidden = mimi.encoder_transformer(x.transpose(1, 2), past_key_values=past, use_cache=True)
        past = hidden.past_key_values
        new = mimi.downsample(hidden.last_hidden_state.transpose(1, 2), padding_cache=padding).transpose(1, 2)
        window = torch.cat([window[:, 1:], new], dim=1)
        for model in models:
            model(window, window[[1, 0]])[:, -1].sigmoid().cpu()  # .cpu() waits for the device
        times.append(1000 * (time.perf_counter() - start))
    times = times[WARMUP:]
    print(f"{DEVICE}, {len(runs)} model(s), {steps} steps: median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms")


if __name__ == "__main__":
    main(sys.argv[1:])
