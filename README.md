# yield-point

Streaming end-of-turn and interruption detection, scored on [TurnBench v2](https://github.com/SesameAILabs/turnbench/blob/main/docs/V2.md).

## Setup

    python3.11 -m venv .venv
    .venv/bin/pip install torch torchaudio transformers soundfile numpy scipy huggingface_hub \
        "turnbench @ git+https://github.com/SesameAILabs/turnbench@74fde1c4db2bad25ffd57ce4652034ca289cc2b9"
    .venv/bin/python test_model.py && .venv/bin/python test_data.py
    .venv/bin/python prepare.py dev    # also: train (145 GB download, resumable), test

## Status

- Done: data prep, audio-branch model, training (`python train.py`), causality tests.
- Next: better interruption score, test predictions, text branch and fusion, serving, demo.

## Dev results (AUC at +200 ms, same items for every model)

| Model | End of turn | Interruption |
|---|---|---|
| ours, audio only (1 seed) | 0.847 | 0.742 |
| vap | 0.804 | 0.760 |
| wavlm_large_anchor | 0.713 | 0.793 |
| mimi_endpointer | 0.759 | 0.668 |

The checkpoint is picked on validation speakers, not dev. Test is not scored yet.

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
