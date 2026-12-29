"""Download each split, keep Mimi features and benchmark decision points, drop the audio.

    python prepare.py train|dev|test [--limit N] [--augment]

--augment (train only) writes an augmented copy of the training conversations to data/train_aug/.

Writes data/<split>/<id>.npz (features1, features2, points) and data/<split>/manifest.jsonl.
Finished conversations are skipped, so an interrupted run can simply be restarted.
points columns: speaker, task (0 = end of turn, 1 = interruption), time_s, label.
"""

import argparse
import io
import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from turnbench.data import ANNOTATORS, DEV_REVISION, Conversation
from turnbench.v2.points import conversation_gold, points_for_conversation

from augment import augment
from features import SAMPLE_RATE, encode, load_mimi

VERSION = 1
TRAIN_REPO = "otoearth/otoSpeech-full-duplex-turn-104h"
TRAIN_REVISION = "928cf987c9f81756850e039d6ceb599fdb1c340f"
EVAL = {
    "dev": ("mundo-ai/turn-benchmark-dev", DEV_REVISION),
    "test": ("mundo-ai/turn-benchmark-test", "0c12a77a0134449757e4fd4144913bfcff0c376d"),
}
CUE = re.compile(r"(\d+):(\d\d):(\d\d),(\d{3}) --> (\d+):(\d\d):(\d\d),(\d{3})\s*\n\[([^\]]+)\]\s*(.*)")


def parse_srt(text):
    events = []
    for m in CUE.finditer(text):
        t = [int(g) for g in m.groups()[:8]]
        start, end = (h * 3600 + mi * 60 + s + ms / 1000 for h, mi, s, ms in (t[:4], t[4:]))
        events.append((start, end, m[9], m[10].strip()))
    assert len(events) == text.count("-->"), "unparsed SRT cue"
    return events


def split_speakers(pairs, val_conversations=40):
    """Grow a tightly linked speaker set as validation, so few conversations straddle the split."""
    speakers = sorted({s for pair in pairs for s in pair})
    val = set()
    while sum(a in val and b in val for a, b in pairs) < val_conversations:
        def gain(s):
            new = val | {s}
            inside = sum(a in new and b in new for a, b in pairs)
            cut = sum((a in new) != (b in new) for a, b in pairs)
            return (inside - cut, inside)

        val.add(max((s for s in speakers if s not in val), key=gain))
    return ["val" if a in val and b in val else "train" if a not in val and b not in val else "unused" for a, b in pairs]


def points_array(duration_s, tracks, offset=None):
    """tracks: {(speaker, annotator): events}. Uses the benchmark's own labelling code."""
    gold = conversation_gold(Conversation("", duration_s, tracks, {}))
    rows = [(p.speaker, p.task == "int", p.time_s, p.label) for p in points_for_conversation(gold) if offset in (None, p.offset_s)]
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def srt_tracks(meta_dir, cid):
    tracks = {}
    for s in (1, 2):
        events = parse_srt((Path(meta_dir) / cid / f"speaker_{s}_annotation_a.srt").read_text(encoding="utf-8-sig"))
        # One annotator here: repeating the track makes the 2-of-3 consensus keep exactly it.
        tracks.update({(s, a): events for a in ANNOTATORS})
    return tracks


def save(path, mimi, audio, points, rng=None):
    """audio: {speaker: path or file object}. With rng, the audio is augmented first."""
    waves = {}
    for speaker, source in audio.items():
        wav, rate = sf.read(source, dtype="float32")
        waves[speaker] = torchaudio.functional.resample(torch.from_numpy(wav), rate, SAMPLE_RATE).numpy()
    if rng:
        n = min(map(len, waves.values()))
        waves = dict(zip((1, 2), augment(waves[1][:n], waves[2][:n], rng)))
    features = {f"features{s}": encode(mimi, w, SAMPLE_RATE).numpy().astype(np.float16) for s, w in waves.items()}
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, points=points, **features)
    partial.rename(path)
    print(path, flush=True)


def prepare_train(out, limit, augmented=False):
    meta_dir = snapshot_download(
        TRAIN_REPO, repo_type="dataset", revision=TRAIN_REVISION, allow_patterns=["*/metadata.json", "*/*.srt"]
    )
    meta = sorted((json.loads(p.read_text()) for p in Path(meta_dir).glob("*/metadata.json")), key=lambda m: int(m["task_id"]))
    splits = split_speakers([(m["speaker_1_actor_id"], m["speaker_2_actor_id"]) for m in meta])
    write_manifest(out, [
        {"id": m["task_id"], "speakers": [m["speaker_1_actor_id"], m["speaker_2_actor_id"]],
         "type": m["conversation_type"], "source": f"{TRAIN_REPO}@{TRAIN_REVISION}",
         "license": "oto-speech-license-v1.0", "split": split, "version": VERSION}
        for m, split in zip(meta, splits)
    ])
    if augmented:
        meta = [m for m, split in zip(meta, splits) if split == "train"]
    mimi = load_mimi()
    for m in meta[:limit]:
        cid = m["task_id"]
        if (out / f"{cid}.npz").exists():
            continue
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            audio = {
                s: hf_hub_download(TRAIN_REPO, f"{cid}/speaker_{s}_audio.wav", repo_type="dataset",
                                   revision=TRAIN_REVISION, local_dir=tmp)
                for s in (1, 2)
            }
            points = points_array(sf.info(audio[1]).duration, srt_tracks(meta_dir, cid))
            save(out / f"{cid}.npz", mimi, audio, points, np.random.default_rng(int(cid)) if augmented else None)


def prepare_eval(split, out, limit):
    repo, revision = EVAL[split]
    shards = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision) if f.endswith(".parquet"))
    mimi, manifest = load_mimi(), []
    for shard in shards:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            table = pq.ParquetFile(hf_hub_download(repo, shard, repo_type="dataset", revision=revision, local_dir=tmp))
            for batch in table.iter_batches(batch_size=1):
                if limit is not None and len(manifest) >= limit:
                    break
                row = batch.to_pylist()[0]
                cid = row["conversation_id"]
                manifest.append({"id": cid, "metadata": row["metadata"], "source": f"{repo}@{revision}",
                                 "license": "dataset-public-license-v1.0", "split": split, "version": VERSION})
                if (out / f"{cid}.npz").exists():
                    continue
                audio = {s: io.BytesIO(row[f"speaker_{s}_audio"]["bytes"]) for s in (1, 2)}
                points = np.zeros((0, 4))
                if split == "dev":
                    tracks = {
                        (s, a): [(e["start_s"], e["end_s"], e["label"], e["text"]) for e in row[f"speaker_{s}_annotation_{a}"]]
                        for s in (1, 2) for a in ANNOTATORS
                    }
                    duration = sf.info(io.BytesIO(row["speaker_1_audio"]["bytes"])).duration
                    points = points_array(duration, tracks)
                save(out / f"{cid}.npz", mimi, audio, points)
        if limit is not None and len(manifest) >= limit:
            break
    write_manifest(out, manifest)


def write_manifest(out, rows):
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("split", choices=["train", "dev", "test"])
    args.add_argument("--limit", type=int)
    args.add_argument("--augment", action="store_true")
    args = args.parse_args()
    assert not args.augment or args.split == "train", "only training data is augmented"
    out = Path(__file__).parent / "data" / (args.split + "_aug" * args.augment)
    out.mkdir(parents=True, exist_ok=True)
    if args.split == "train":
        prepare_train(out, args.limit, args.augment)
    else:
        prepare_eval(args.split, out, args.limit)
