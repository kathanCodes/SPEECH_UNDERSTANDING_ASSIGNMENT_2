"""The library must behave exactly like the code that produced the submitted results."""

from __future__ import annotations

import json

import numpy as np

from speech_pipeline import (
    HINDI_IPA,
    extract_frame_features,
    hinglish_to_ipa,
    load_corpus,
    snr_db,
    spectral_subtraction,
    translate_to_santhali,
)

from .conftest import SUBMISSION, load_pipeline_definitions


def test_g2p_table_and_function_match_pipeline():
    ns = load_pipeline_definitions("HINDI_IPA", "hinglish_to_ipa")
    assert ns["HINDI_IPA"] == HINDI_IPA
    for text in ["aaj hum log speech processing ke baare mein baat karenge", "नमस्ते दुनिया", "MFCC, cepstrum!"]:
        assert hinglish_to_ipa(text) == ns["hinglish_to_ipa"](text)


def test_corpus_matches_pipeline_and_export():
    ns = load_pipeline_definitions("PARALLEL_CORPUS_ST", "translate_to_santhali")
    corpus = load_corpus()
    assert corpus == ns["PARALLEL_CORPUS_ST"]
    exported = json.loads((SUBMISSION / "Other" / "corpus_santhali.json").read_text(encoding="utf-8"))
    assert corpus == exported
    text = "The hidden Markov model, and the MFCC features (cepstrum)."
    assert translate_to_santhali(text, corpus) == ns["translate_to_santhali"](text, corpus)


def test_dsp_helpers_match_pipeline(speechlike):
    y, sr = speechlike
    ns = load_pipeline_definitions("snr_db", "spectral_subtraction", "extract_frame_features")
    np.testing.assert_array_equal(spectral_subtraction(y, sr), ns["spectral_subtraction"](y, sr))
    clean = spectral_subtraction(y, sr)
    assert snr_db(clean, y) == float(ns["snr_db"](clean, y))
    ours, t_ours = extract_frame_features(y[: 2 * sr], sr, sr, sr // 2)
    theirs, t_theirs = ns["extract_frame_features"](y[: 2 * sr], sr, sr, sr // 2)
    np.testing.assert_array_equal(ours, theirs)
    np.testing.assert_array_equal(t_ours, t_theirs)
