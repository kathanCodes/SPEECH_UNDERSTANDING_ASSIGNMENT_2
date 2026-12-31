from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from speech_pipeline import (
    FEATURE_DIM,
    LIDModel,
    boundary_f1,
    equal_error_rate,
    extract_frame_features,
    hinglish_to_ipa,
    snr_db,
    spectral_subtraction,
    switch_events,
    translate_to_santhali,
)
from speech_pipeline.cli import main
from speech_pipeline.translate import coverage

from .conftest import SUBMISSION

WEIGHTS = SUBMISSION / "models" / "lid_weights.npz"


def test_feature_shape_and_timestamps(speechlike):
    y, sr = speechlike
    feats, times = extract_frame_features(y, sr, sr, sr // 2)
    # 4 s, 1 s frames, 0.5 s hop: 7 complete frames exist, but the pipeline's
    # range(0, len - frame_len, hop) drops the last one (issue C-9, kept for parity).
    assert feats.shape == (6, FEATURE_DIM) == (6, 276)
    np.testing.assert_allclose(times, np.arange(6) * 0.5)
    assert np.isfinite(feats).all()


def test_features_of_too_short_signal_are_empty():
    feats, times = extract_frame_features(np.zeros(100, np.float32), 16_000, 16_000, 8_000)
    assert feats.shape == (0, FEATURE_DIM) and times.shape == (0,)


def test_spectral_subtraction_keeps_length_and_reduces_noise(speechlike):
    y, sr = speechlike
    out = spectral_subtraction(y, sr)
    assert out.shape == y.shape and out.dtype == np.float32
    assert snr_db(out, y) > 5  # the pipeline's own acceptance threshold


def test_snr_of_identical_signals_is_large():
    x = np.sin(np.linspace(0, 100, 16_000))
    assert snr_db(x, x) > 100


def test_g2p_examples():
    assert hinglish_to_ipa("bhaarat") == "bʱaːrət̪"
    assert hinglish_to_ipa("  Kh ") == "kʰ"
    assert hinglish_to_ipa("नमक") == "nmk"  # inherent schwa is not inserted (documented limitation)


def test_translation_and_coverage():
    corpus = {"speech": "boli", "model": "namuna"}
    text, oov = translate_to_santhali("Speech model, works.", corpus)
    assert text == "boli namuna works"
    assert oov == ["works"]
    assert coverage("speech speech other", corpus) == pytest.approx(2 / 3)
    assert coverage("", corpus) == 0.0


def test_lid_model_decision_sign_and_shape_check():
    model = LIDModel.from_npz(WEIGHTS)
    preds = model.predict(np.tile(model.scaler_mean, (3, 1)))
    assert set(preds) <= {0, 1}
    with pytest.raises(ValueError):
        model.decision_function(np.zeros((2, 10)))


def test_switch_events():
    events = switch_events(np.array([1, 1, 0, 0, 1]), np.array([0.0, 0.5, 1.0, 1.5, 2.0]))
    assert events == [
        {"time_s": 1.0, "from_lang": "English", "to_lang": "Hindi"},
        {"time_s": 2.0, "from_lang": "Hindi", "to_lang": "English"},
    ]
    assert switch_events(np.array([]), np.array([])) == []


def test_boundary_f1_one_to_one_matching():
    s = boundary_f1([1.0, 2.0, 3.0], [1.1, 1.15, 2.5, 3.05], tolerance=0.2)
    assert (s.hits, s.misses, s.false_alarms) == (2, 1, 2)
    assert s.precision == pytest.approx(0.5) and s.recall == pytest.approx(2 / 3)
    assert s.mean_abs_error_s == pytest.approx(0.075)
    assert boundary_f1([], []).f1 == 1.0
    assert boundary_f1([1.0], []).f1 == 0.0
    with pytest.raises(ValueError):
        boundary_f1([1.0], [1.0], tolerance=-1)


def test_jittered_self_comparison_is_not_evidence():
    """Documents issue S-1: comparing events with a ±150 ms jittered copy always scores F1 = 1."""
    rng = np.random.default_rng(42)
    # LID switch times fall on the 0.5 s hop grid, so a ±0.15 s jitter can never
    # move a copy out of its own ±0.2 s window or into a neighbour's.
    events = np.sort(rng.choice(np.arange(1, 1200) * 0.5, 400, replace=False))
    assert boundary_f1(events, events + rng.uniform(-0.15, 0.15, 400)).f1 == 1.0


def test_equal_error_rate():
    eer, _ = equal_error_rate([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert eer == 0.0
    eer, _ = equal_error_rate([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4])
    assert eer == pytest.approx(0.5)
    with pytest.raises(ValueError):
        equal_error_rate([1, 1], [0.1, 0.2])


def test_cli_lid_end_to_end(tmp_path, speechlike, capsys):
    import soundfile as sf

    y, sr = speechlike
    wav = tmp_path / "clip.wav"
    sf.write(wav, y, sr)
    frames, events = tmp_path / "frames.csv", tmp_path / "events.csv"
    assert (
        main(
            [
                "lid",
                str(wav),
                "--weights",
                str(WEIGHTS),
                "--denoise",
                "--csv",
                str(frames),
                "--events",
                str(events),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["frames"] == 6 and 0 <= summary["english_share"] <= 1
    with open(frames, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6 and {r["label"] for r in rows} <= {"Hindi", "English"}
    assert events.exists()


def test_cli_missing_weights(tmp_path, capsys):
    assert main(["lid", "x.wav", "--weights", str(tmp_path / "none.npz")]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_text_commands(capsys, tmp_path):
    assert main(["ipa", "aaj", "hum"]) == 0
    assert capsys.readouterr().out.strip() == hinglish_to_ipa("aaj hum")
    assert main(["translate", "speech", "model", "--show-oov"]) == 0
    assert capsys.readouterr().out.strip() == "boli namuna"
    ref, hyp = tmp_path / "r.csv", tmp_path / "h.csv"
    ref.write_text("time_s\n1.0\n2.0\n")
    hyp.write_text("time_s\n1.1\n")
    assert main(["boundaries", str(ref), str(hyp)]) == 0
    assert json.loads(capsys.readouterr().out)["hits"] == 1
