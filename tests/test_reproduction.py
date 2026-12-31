"""Regenerate CPU-only submitted artefacts from the submitted transcript and weights."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

from speech_pipeline import LIDModel, hinglish_to_ipa, load_corpus, translate_to_santhali

from .conftest import SUBMISSION

OTHER = SUBMISSION / "Other"
MODELS = SUBMISSION / "models"


@pytest.fixture(scope="module")
def transcript() -> str:
    return (OTHER / "transcript_full.txt").read_text(encoding="utf-8")


def test_ipa_transcript_is_reproduced(transcript):
    # pipeline cell 7: ipa_full = hinglish_to_ipa(full_transcript[:1000])
    expected = (OTHER / "ipa_transcript.txt").read_text(encoding="utf-8")
    assert hinglish_to_ipa(transcript[:1000]) == expected


def test_santhali_translation_is_reproduced(transcript):
    # pipeline cell 7: translate_to_santhali(full_transcript[:3000], PARALLEL_CORPUS_ST)
    expected = (OTHER / "translated_santhali.txt").read_text(encoding="utf-8")
    translated, _ = translate_to_santhali(transcript[:3000], load_corpus())
    assert translated == expected


def test_npz_model_matches_submitted_pickle():
    pytest.importorskip("sklearn")
    model = LIDModel.from_npz(MODELS / "lid_weights.npz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # InconsistentVersionWarning: trained with sklearn 1.6.1
        with open(MODELS / "lid_weights.pkl", "rb") as fh:
            bundle = pickle.load(fh)  # noqa: S301 - trusted artefact from this repository
    scaler, clf = bundle["scaler"], bundle["classifier"]
    rng = np.random.default_rng(0)
    X = scaler.mean_ + rng.standard_normal((400, model.feature_dim)) * scaler.scale_ * 1.2
    np.testing.assert_allclose(
        model.decision_function(X), clf.decision_function(scaler.transform(X)), atol=1e-9
    )
    np.testing.assert_array_equal(model.predict(X), clf.predict(scaler.transform(X)))


def test_model_metadata_is_consistent():
    import json

    meta = json.loads((MODELS / "lid_weights_meta.json").read_text())
    model = LIDModel.from_npz(MODELS / "lid_weights.npz")
    assert model.feature_dim == meta["feature_dim"] == 276
    assert len(model.dual_coef) == meta["n_support_vectors"]
    assert model.intercept == pytest.approx(meta["intercept"][0])
