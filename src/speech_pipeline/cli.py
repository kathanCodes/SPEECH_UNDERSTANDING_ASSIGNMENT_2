"""Command-line interface: ``speech-pipeline {lid,ipa,translate,boundaries}``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

SR = 16_000
FRAME_SEC = 1.0
HOP_SEC = 0.5
_REPO_WEIGHTS = (
    Path(__file__).resolve().parents[2] / "B23CM1063_SPEECH_ASSIGNMENT_2" / "models" / "lid_weights.npz"
)


def _cmd_lid(args: argparse.Namespace) -> int:
    import librosa

    from .features import extract_frame_features, spectral_subtraction
    from .lid import LIDModel, switch_events

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"error: LID weights not found at {weights} (pass --weights)", file=sys.stderr)
        return 2
    model = LIDModel.from_npz(weights)
    # chroma_stft warns on near-silent frames; the features are still well defined.
    warnings.filterwarnings("ignore", message="Trying to estimate tuning from empty frequency set")
    y, _ = librosa.load(args.audio, sr=SR, mono=True, duration=args.max_seconds)
    if args.denoise:
        y = spectral_subtraction(y, SR)
    feats, times = extract_frame_features(y, SR, int(FRAME_SEC * SR), int(HOP_SEC * SR))
    if len(feats) == 0:
        print("error: audio is shorter than one 1-second frame", file=sys.stderr)
        return 1
    scores = model.decision_function(feats)
    preds = (scores > 0).astype(int)
    events = switch_events(preds, times)
    summary = {
        "audio": str(args.audio),
        "duration_s": round(len(y) / SR, 2),
        "frames": int(len(preds)),
        "english_share": round(float(preds.mean()), 4),
        "switch_events": len(events),
    }
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["start_s", "label", "decision_score"])
            for t, p, s in zip(times, preds, scores, strict=True):
                writer.writerow([f"{t:.3f}", "English" if p else "Hindi", f"{s:.4f}"])
        summary["frames_csv"] = str(args.csv)
    if args.events:
        with open(args.events, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["time_s", "from_lang", "to_lang"])
            writer.writeheader()
            writer.writerows(events)
        summary["events_csv"] = str(args.events)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ipa(args: argparse.Namespace) -> int:
    from .g2p import hinglish_to_ipa

    print(hinglish_to_ipa(" ".join(args.text)))
    return 0


def _cmd_translate(args: argparse.Namespace) -> int:
    from .translate import load_corpus, translate_to_santhali

    corpus = load_corpus(args.corpus)
    text, oov = translate_to_santhali(" ".join(args.text), corpus)
    print(text)
    if args.show_oov and oov:
        print(f"OOV ({len(set(oov))}): {', '.join(sorted(set(oov)))}", file=sys.stderr)
    return 0


def _read_times(path: str) -> list[float]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "time_s" not in reader.fieldnames:
            raise SystemExit(f"error: {path} needs a 'time_s' column")
        return [float(row["time_s"]) for row in reader]


def _cmd_boundaries(args: argparse.Namespace) -> int:
    from .metrics import boundary_f1

    score = boundary_f1(_read_times(args.reference), _read_times(args.hypothesis), args.tolerance)
    print(json.dumps(score.__dict__, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="speech-pipeline", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    lid = sub.add_parser("lid", help="frame-level Hindi/English identification of an audio file")
    lid.add_argument("audio", help="WAV/FLAC/MP3 file (resampled to 16 kHz mono)")
    lid.add_argument("--weights", default=str(_REPO_WEIGHTS), help="path to lid_weights.npz")
    lid.add_argument("--denoise", action="store_true", help="apply spectral subtraction first")
    lid.add_argument("--max-seconds", type=float, default=None, help="only analyse the first N seconds")
    lid.add_argument("--csv", help="write per-frame labels and scores to this CSV")
    lid.add_argument("--events", help="write switch events to this CSV")
    lid.set_defaults(func=_cmd_lid)

    ipa = sub.add_parser("ipa", help="convert Hinglish text to IPA")
    ipa.add_argument("text", nargs="+")
    ipa.set_defaults(func=_cmd_ipa)

    tr = sub.add_parser("translate", help="translate technical English terms to Santhali")
    tr.add_argument("text", nargs="+")
    tr.add_argument("--corpus", help="alternative corpus JSON (default: bundled 226-entry corpus)")
    tr.add_argument("--show-oov", action="store_true", help="list untranslated words on stderr")
    tr.set_defaults(func=_cmd_translate)

    b = sub.add_parser("boundaries", help="score predicted switch times against a reference (±tolerance)")
    b.add_argument("reference", help="CSV with a time_s column (e.g. hand annotation)")
    b.add_argument("hypothesis", help="CSV with a time_s column (e.g. output of `lid --events`)")
    b.add_argument("--tolerance", type=float, default=0.2, help="seconds (default 0.2)")
    b.set_defaults(func=_cmd_boundaries)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
