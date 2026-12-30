"""Write the four TurnBench v2 submission files from one run, or the average of several.

    python predict.py aug-s0 aug-s1      # -> runs/submission/probs[-test]-{eot,int}.json
    python predict.py aug-s0 aug-s1 --val   # validation AUC only, to choose what to submit

Test files must never be published; runs/ is git-ignored.
"""

import argparse
import json

import numpy as np
import torch
from turnbench.durations import load_durations

from features import DEVICE
from model import TurnModel
from train import FPS, ROOT, at_primary_offset, auc, load, predict


def load_run(name):
    model = TurnModel().to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "runs" / name / "model.pt", map_location=DEVICE))
    return model


def ensemble(models, features):
    return np.mean([predict(m, features) for m in models], axis=0)


def fit_length(p, frames):
    """Trim, or repeat the last value, so there is exactly one row per benchmark frame."""
    assert abs(p.shape[1] - frames) <= 2, (p.shape[1], frames)
    return np.pad(p, ((0, 0), (0, max(frames - p.shape[1], 0)), (0, 0)), mode="edge")[:, :frames]


def validation(models):
    manifest = [json.loads(line) for line in (ROOT / "data/train/manifest.jsonl").read_text().splitlines()]
    labels, scores = [[], []], [[], []]
    for cid in (r["id"] for r in manifest if r["split"] == "val"):
        features, y, mask = at_primary_offset(cid, load("train", cid))
        p = ensemble(models, features)
        for task in (0, 1):
            keep = mask[..., task] == 1
            labels[task].append(y[..., task][keep])
            scores[task].append(p[..., task][keep])
    return [auc(np.concatenate(labels[t]), np.concatenate(scores[t])) for t in (0, 1)]


def main():
    args = argparse.ArgumentParser()
    args.add_argument("runs", nargs="+")
    args.add_argument("--val", action="store_true")
    args = args.parse_args()
    models = [load_run(name) for name in args.runs]
    if args.val:
        print("val_auc eot %.4f int %.4f" % tuple(validation(models)))
        return
    out = ROOT / "runs/submission"
    out.mkdir(parents=True, exist_ok=True)
    for split, prefix in (("dev", "probs"), ("test", "probs-test")):
        probs = {}
        for cid, duration in load_durations(split).items():
            probs[cid] = fit_length(ensemble(models, load(split, cid)[0]), int(np.floor(duration * FPS)))
        for task, name in enumerate(("eot", "int")):
            entries = [
                {"conversation_id": cid, **{f"speaker_{s + 1}": {"prob": p[s, :, task].round(4).tolist()} for s in (0, 1)}}
                for cid, p in probs.items()
            ]
            (out / f"{prefix}-{name}.json").write_text(
                json.dumps({"schema_version": 1, "task": name, "frame_rate_hz": FPS, "probs": entries})
            )
    (out / "runs.json").write_text(json.dumps(args.runs))
    print("wrote", out)


if __name__ == "__main__":
    main()
