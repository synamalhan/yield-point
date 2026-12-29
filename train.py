"""Train the audio branch on the benchmark's decision points, then score dev.

    python train.py [--name audio] [--int-weight 1] [--pos-power 1] [--augment] [--seed 0] [--dev]

Picks the checkpoint by validation AUC at +200 ms (training speakers only). Pass --dev only for the
configuration already chosen on validation.
Writes runs/<name>/: config.json, model.pt, log.txt, probs-eot.json, probs-int.json.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch.nn.functional import binary_cross_entropy_with_logits

from features import DEVICE
from model import TurnModel
from prepare import TRAIN_REPO, TRAIN_REVISION, points_array, srt_tracks

ROOT = Path(__file__).parent
FPS = 12.5
CROP = 500  # frames (40 s); inference uses the same windows, so train and test see equal context


def targets(points, frames):
    """(2 speakers, frames, 2 tasks) labels and mask. A point is read at the last frame ending by it."""
    y, mask = np.zeros((2, frames, 2), np.float32), np.zeros((2, frames, 2), np.float32)
    for speaker, task, time_s, label in points:
        i = min(max(int(np.floor(time_s * FPS + 1e-9)) - 1, 0), frames - 1)
        y[int(speaker) - 1, i, int(task)] = label
        mask[int(speaker) - 1, i, int(task)] = 1
    return y, mask


def load(split, cid):
    """Features are memory-mapped from .npy copies so the whole set need not fit in RAM."""
    cache = ROOT / "data" / split / "mmap"
    paths = [cache / f"{cid}.{s}.npy" for s in (1, 2)]
    with np.load(ROOT / "data" / split / f"{cid}.npz") as z:
        if not all(p.exists() for p in paths):
            cache.mkdir(exist_ok=True)
            for s, p in zip((1, 2), paths):
                np.save(p, z[f"features{s}"])
        points = z["points"]
    a, b = (np.load(p, mmap_mode="r") for p in paths)
    return (a, b), *targets(points, len(a))


def batch(convs, weights, size, rng):
    xs, others, ys, masks = [], [], [], []
    for c in rng.choice(len(convs), size, p=weights):
        features, y, mask = convs[c]
        s = rng.integers(2)
        start = rng.integers(max(len(features[0]) - CROP, 0) + 1)
        window = slice(start, start + CROP)
        xs.append(features[s][window])
        others.append(features[1 - s][window])
        ys.append(y[s][window])
        masks.append(mask[s][window])
    return [torch.from_numpy(np.stack(v).astype(np.float32)).to(DEVICE) for v in (xs, others, ys, masks)]


@torch.no_grad()
def predict(model, features):
    """(2 speakers, frames, 2) probabilities: half-overlapping windows, keeping each new half."""
    model.eval()
    x = torch.from_numpy(np.stack(features).astype(np.float32)).to(DEVICE)
    frames, out, done = x.shape[1], [], 0
    while done < frames:
        start = max(min(done + CROP // 2, frames) - CROP, 0)
        end = min(start + CROP, frames) if done == 0 else min(done + CROP // 2, frames)
        logits = model(x[:, start:end], x[[1, 0], start:end])
        out.append(logits[:, done - start:].sigmoid().cpu())
        done = end
    return torch.cat(out, dim=1).numpy()


def auc(labels, scores):
    """Probability a positive outranks a negative (ties count half)."""
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    positive = labels == 1
    n = positive.sum()
    return (ranks[positive].sum() - n * (n + 1) / 2) / (n * (len(labels) - n))


def validate(model, convs):
    """AUC per task; convs carry only the +200 ms points, the offset the benchmark ranks."""
    labels, scores = [[], []], [[], []]
    for features, y, mask in convs:
        p = predict(model, features)
        for task in (0, 1):
            keep = mask[..., task] == 1
            labels[task].append(y[..., task][keep])
            scores[task].append(p[..., task][keep])
    return [auc(np.concatenate(labels[t]), np.concatenate(scores[t])) for t in (0, 1)]


def at_primary_offset(cid, conv):
    """The same conversation with only the +200 ms decision points as targets."""
    meta_dir = snapshot_download(TRAIN_REPO, repo_type="dataset", revision=TRAIN_REVISION,
                                 allow_patterns=["*/metadata.json", "*/*.srt"], local_files_only=True)
    features = conv[0]
    frames = len(features[0])
    return features, *targets(points_array(frames / FPS, srt_tracks(meta_dir, cid), offset=0.2), frames)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--name", default="audio")
    args.add_argument("--steps", type=int, default=6000)
    args.add_argument("--batch", type=int, default=16)
    args.add_argument("--lr", type=float, default=2e-4)
    args.add_argument("--every", type=int, default=500)
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--int-weight", type=float, default=1.0, help="loss weight of interruption items vs end of turn")
    args.add_argument("--pos-power", type=float, default=1.0, help="positive weight = (negatives / positives) ** this")
    args.add_argument("--augment", action="store_true", help="also train on data/train_aug")
    args.add_argument("--dev", action="store_true", help="score dev with the chosen checkpoint")
    args = args.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)

    manifest = [json.loads(line) for line in (ROOT / "data/train/manifest.jsonl").read_text().splitlines()]
    ids = {s: [r["id"] for r in manifest if r["split"] == s] for s in ("train", "val")}
    train = [load("train", cid) for cid in ids["train"]]
    if args.augment:
        train += [load("train_aug", cid) for cid in ids["train"]]  # fails loudly if not all prepared
    val = [at_primary_offset(cid, load("train", cid)) for cid in ids["val"]]
    weights = np.array([len(c[0][0]) for c in train], float)
    weights /= weights.sum()
    positives = sum((y * m).sum((0, 1)) for _, y, m in train)
    pos_weight = torch.tensor((sum(m.sum((0, 1)) for _, _, m in train) - positives) / positives, device=DEVICE) ** args.pos_power
    task_weight = torch.tensor([1.0, args.int_weight], device=DEVICE)

    code = {p: hashlib.sha1((ROOT / p).read_bytes()).hexdigest()[:10] for p in ("model.py", "train.py", "prepare.py", "features.py", "augment.py")}
    config = {**vars(args), "crop": CROP, "pos_weight": pos_weight.tolist(), "data_version": manifest[0]["version"], "code": code}
    (run / "config.json").write_text(json.dumps(config, indent=2))

    model = TurnModel().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps, pct_start=0.1)
    best, log = 0, (run / "log.txt").open("w")
    for step in range(1, args.steps + 1):
        model.train()
        x, other, y, mask = batch(train, weights, args.batch, rng)
        weight = mask * task_weight
        loss = binary_cross_entropy_with_logits(model(x, other), y, weight, pos_weight=pos_weight, reduction="sum") / weight.sum().clamp(min=1)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % args.every == 0 or step == args.steps:
            eot, interruption = validate(model, val)
            line = f"step {step} loss {loss.item():.3f} val_auc eot {eot:.4f} int {interruption:.4f}"
            if eot + interruption > best:
                best = eot + interruption
                torch.save(model.state_dict(), run / "model.pt")
                line += " saved"
            print(line, flush=True)
            print(line, file=log, flush=True)

    if args.dev:
        model.load_state_dict(torch.load(run / "model.pt", map_location=DEVICE))
        score_dev(model, run)


def score_dev(model, run):
    dev = ROOT / "data/dev"
    probs = {}
    for line in (dev / "manifest.jsonl").read_text().splitlines():
        cid = json.loads(line)["id"]
        probs[cid] = predict(model, load("dev", cid)[0])
    for task, name in enumerate(("eot", "int")):
        entries = [
            {"conversation_id": cid, **{f"speaker_{s + 1}": {"prob": p[s, :, task].round(4).tolist()} for s in (0, 1)}}
            for cid, p in probs.items()
        ]
        (run / f"probs-{name}.json").write_text(json.dumps({"schema_version": 1, "task": name, "frame_rate_hz": FPS, "probs": entries}))
    subprocess.run([sys.executable, "-m", "turnbench.v2.score", "--eot", run / "probs-eot.json", "--int", run / "probs-int.json"], check=True)


if __name__ == "__main__":
    main()
