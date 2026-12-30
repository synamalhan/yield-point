# yield-point

Streaming turn-taking detection for two-way voice conversations. Every 80 ms, for each speaker, it predicts:

- **End of turn:** is this speaker giving up the floor, or only pausing?
- **Interruption:** is the listener taking the floor, or only saying "mm-hm"?

## Results

AUC 200 ms after the event on the [TurnBench v2](https://github.com/SesameAILabs/turnbench/blob/main/docs/V2.md)
**dev set** (38 conversations), computed with the benchmark's scorer on the same items for every model:

| Model | End of turn | Interruption |
|---|---|---|
| **yield-point** (audio only, 2-model average) | **0.848** | **0.785** |
| vap | 0.804 | 0.760 |
| wavlm_large_anchor | 0.713 | 0.793 |
| mimi_endpointer | 0.759 | 0.668 |

The baselines are the benchmark's published outputs. These are dev scores, not leaderboard (test) scores.

**Speed:** median 33 to 36 ms and 95th percentile about 46 ms of compute per 80 ms step, for both channels and
both models, on an Apple M3 Pro laptop (`python bench.py aug-s0 aug-s1`). Audio capture and network time
are not included.

## How it works

```
speaker A audio ─► Mimi encoder (frozen) ─┐
                                          ├─► causal transformer ─► P(end of turn), P(interruption)
speaker B audio ─► Mimi encoder (frozen) ─┘
```

- **Features:** each channel is resampled to 24 kHz and encoded by the frozen
  [Mimi](https://huggingface.co/kyutai/mimi) encoder, streamed (512 values every 80 ms).
- **Model:** 4-layer causal transformer, 3.4 M trainable parameters, 20 s attention window per layer.
  Swapping the two channels gives the other speaker's predictions.
- **Training:** 342 conversations (85 h), plus one augmented copy (room echo, channel leak, noise,
  dropped packets, gain). Loss at the benchmark's decision points, with positives up-weighted.
- **Selection:** 41 validation conversations that share no speaker with training. The dev set is not used
  to pick checkpoints or settings. No decision thresholds are declared.
- **Causality:** tests alter future audio and check that past outputs do not change. One exception: the
  offline 48 to 24 kHz resampler looks under 1 ms ahead.

## What moved the numbers

Validation AUC, mean of two seeds:

| Training setting | End of turn | Interruption |
|---|---|---|
| baseline | 0.799 | 0.867 |
| interruption loss weight ×3 | 0.797 | 0.865 |
| softer positive weight | 0.791 | 0.883 |
| both of the above | 0.802 | 0.873 |
| softer positive weight + augmentation | 0.803 | 0.889 |

On dev, the last row improves interruption over the baseline by 0.02 (0.760 to 0.780). The two baseline
seeds alone differ by 0.03, so this gain is not established.

## Limitations

- Interruption detection is still behind the best published baseline, and much weaker at the moment of
  onset (0.67 AUC) than 500 ms later (0.88).
- One small dev set and two seeds; differences of a few hundredths may be noise.
- Audio only: no transcript or language model yet.
- Evaluated on recorded English conversations, not in a live voice agent.

## Reproduce

The three datasets are gated; request access on Hugging Face and log in first.

```sh
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python test_model.py && python test_data.py && python test_train.py

python prepare.py dev
python prepare.py test
python prepare.py train              # 145 GB download, resumable; only features are kept
python prepare.py train --augment    # downloads the training audio again

python train.py --name aug-s0 --seed 0 --augment --pos-power 0.5 --steps 3500 --dev
python train.py --name aug-s1 --seed 1 --augment --pos-power 0.5 --steps 3500 --dev
python predict.py aug-s0 aug-s1      # average of both, in the benchmark's submission format
```

| File | Purpose |
|---|---|
| `features.py` | streaming Mimi features |
| `prepare.py`, `augment.py` | data download, labels, augmentation |
| `model.py`, `train.py` | model, training, inference |
| `predict.py` | submission files |
| `bench.py` | per-step latency |

## Data and licenses

Trained on [otoSpeech-full-duplex-turn-104h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-turn-104h)
under the [oto Speech License v1.0](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-turn-104h/blob/main/LICENSE.md)
(non-commercial research), and evaluated on TurnBench
([dev](https://huggingface.co/datasets/mundo-ai/turn-benchmark-dev),
[test](https://huggingface.co/datasets/mundo-ai/turn-benchmark-test)). No audio, features, model weights or
predictions are included in this repository.
