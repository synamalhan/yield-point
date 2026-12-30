# yield-point

Streaming end-of-turn and interruption detection, scored on [TurnBench v2](https://github.com/SesameAILabs/turnbench/blob/main/docs/V2.md).

## How the model works

- **Input:** the two speakers' channels, each resampled to 24 kHz and encoded by the frozen
  [Mimi](https://huggingface.co/kyutai/mimi) encoder, streamed (512 features every 80 ms).
- **Model:** a 4-layer causal transformer (256 wide, 4 heads, 20 s attention window per layer) over both
  channels, with two outputs: end of turn and interruption. Swapping the channels gives the other speaker.
- **Training data:** 342 conversations (85 h) of
  [otoSpeech-full-duplex-turn-104h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-turn-104h)
  ([oto Speech License v1.0](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-turn-104h/blob/main/LICENSE.md)),
  plus one augmented copy (room echo, channel leak, noise, dropped packets, gain).
- **Labels:** the benchmark's own decision-point code; loss only at those points, positives weighted by
  the square root of the negative/positive ratio.
- **Selection:** 41 validation conversations sharing no speaker with training. The submitted output is the
  average of two seeds.
- **Causality:** tests alter future audio and check that past outputs do not change. One exception: the
  offline 48 to 24 kHz resampler looks under 1 ms ahead.
- **Thresholds:** none declared.

## Setup

    python3.11 -m venv .venv
    .venv/bin/pip install torch torchaudio transformers soundfile numpy scipy huggingface_hub \
        "turnbench @ git+https://github.com/SesameAILabs/turnbench@74fde1c4db2bad25ffd57ce4652034ca289cc2b9"
    .venv/bin/python test_model.py && .venv/bin/python test_data.py
    .venv/bin/python prepare.py dev    # also: train (145 GB download, resumable), test

## Status

- Done: data prep, audio-branch model, training, augmentation, class weighting, causality tests.
- Done: test predictions (`python predict.py aug-s0 aug-s1`), ready to submit.
- Next: text branch and fusion, serving, demo.

## Dev results (AUC at +200 ms, same items for every model)

| Model | End of turn | Interruption |
|---|---|---|
| **ours, submitted (average of 2 augmented seeds)** | **0.848** | **0.785** |
| ours, augmented, `--pos-power 0.5` (mean of 2 seeds) | 0.846 | 0.780 |
| ours, baseline training (mean of 2 seeds) | 0.845 | 0.760 |
| vap | 0.804 | 0.760 |
| wavlm_large_anchor | 0.713 | 0.793 |
| mimi_endpointer | 0.759 | 0.668 |

Checkpoints and settings are picked on validation speakers, not dev. Test is not scored yet.
The interruption gain (+0.02) is smaller than the 0.03 gap between the two baseline seeds, so treat it as unproven.

Reproduce:

    .venv/bin/python prepare.py train --augment
    .venv/bin/python train.py --name aug --augment --pos-power 0.5 --steps 3500 --dev

## Weighting sweep (validation AUC at +200 ms, mean of 2 seeds, no augmentation)

| Setting | End of turn | Interruption |
|---|---|---|
| baseline | 0.799 | 0.867 |
| `--int-weight 3` | 0.797 | 0.865 |
| `--pos-power 0.5` | 0.791 | 0.883 |
| both | 0.802 | 0.873 |
| `--pos-power 0.5 --augment` | 0.803 | 0.889 |

## Numbers to beat (TurnBench v2 test, AUC at +200 ms)

| Model | End of turn | Interruption |
|---|---|---|
| vap | 0.822 | 0.801 |
| wavlm_large_anchor | 0.723 | 0.812 |
| mimi_endpointer | 0.801 | 0.678 |
| vad_logistic | 0.718 | 0.745 |

## Benchmark constraints

- A silence threshold scores chance on end of turn: every item is read after the same 200 ms of silence.
  Keep it for the user-experience metrics only. For the same reason, silence length adds nothing to fusion at this point.
- Logistic regression and published baselines already exist in the TurnBench repo; reuse them.
- Never publish test probabilities (no repo, release or model hub). Submit by private link to turnbench@sesame.com,
  with a public write-up.
- Data licenses are non-commercial and forbid voice cloning. Read them before publishing weights or a demo.
