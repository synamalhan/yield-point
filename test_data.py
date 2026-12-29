"""Checks for data prep. Downloads the public Mimi weights on first run."""

import numpy as np
import torch

from augment import augment
from features import FRAME, SAMPLE_RATE, encode, load_mimi
from prepare import parse_srt, split_speakers


def test_srt():
    text = "1\n00:00:01,300 --> 00:00:02,700\n[Normal Turn] Hi.\n\n2\n01:00:03,000 --> 01:00:03,500\n[Laughter]\n"
    assert parse_srt(text) == [(1.3, 2.7, "Normal Turn", "Hi."), (3603.0, 3603.5, "Laughter", "")]


def test_split():
    pairs = [("a", "b")] * 3 + [("c", "d")] * 3 + [("b", "c")]
    splits = split_speakers(pairs, val_conversations=3)
    held = {s for p, x in zip(pairs, splits) if x == "val" for s in p}
    kept = {s for p, x in zip(pairs, splits) if x == "train" for s in p}
    assert splits.count("val") >= 3 and not held & kept


def test_mimi_streaming_and_causal():
    torch.manual_seed(0)
    mimi = load_mimi("cpu")
    wav = torch.randn(40 * FRAME) * 0.1
    whole = encode(mimi, wav, SAMPLE_RATE, chunk_frames=40)
    assert whole.shape == (40, 512)
    torch.testing.assert_close(encode(mimi, wav, SAMPLE_RATE, chunk_frames=7), whole, atol=1e-3, rtol=1e-3)
    altered = wav.clone()
    altered[25 * FRAME:] = torch.randn(15 * FRAME)
    after = encode(mimi, altered, SAMPLE_RATE, chunk_frames=40)
    torch.testing.assert_close(after[:25], whole[:25], atol=1e-3, rtol=1e-3)
    assert not torch.allclose(after[25:], whole[25:])


def test_augment_keeps_length_and_timing():
    a, b = np.random.default_rng(0).standard_normal((2, 48000)).astype(np.float32) * 0.1
    for seed in range(12):
        x, y = augment(a, b, np.random.default_rng(seed))
        for before, after in ((a, x), (b, y)):
            assert len(after) == 48000 and np.isfinite(after).all()
            # Best match between input and output is at zero lag, so labels still line up.
            lags = [np.dot(before[100:-100], np.roll(after, -lag)[100:-100]) for lag in range(-50, 51)]
            assert int(np.argmax(lags)) == 50, seed


if __name__ == "__main__":
    test_augment_keeps_length_and_timing()
    test_srt()
    test_split()
    test_mimi_streaming_and_causal()
    print("ok")
