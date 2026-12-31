"""Reusable, tested components of the Speech Understanding Assignment 2 pipeline.

The submitted Colab export (``B23CM1063_SPEECH_ASSIGNMENT_2/pipeline.py``) is the
reference implementation. The functions here reproduce its pure, CPU-only parts
exactly (parity is enforced by ``tests/test_parity.py``), so they can be
imported, tested and run from the command line without a GPU, Whisper or TTS.
"""

from .features import FEATURE_DIM, extract_frame_features, snr_db, spectral_subtraction
from .g2p import HINDI_IPA, hinglish_to_ipa
from .lid import LIDModel, switch_events
from .metrics import boundary_f1, equal_error_rate
from .translate import load_corpus, translate_to_santhali

__all__ = [
    "FEATURE_DIM",
    "HINDI_IPA",
    "LIDModel",
    "boundary_f1",
    "equal_error_rate",
    "extract_frame_features",
    "hinglish_to_ipa",
    "load_corpus",
    "snr_db",
    "spectral_subtraction",
    "switch_events",
    "translate_to_santhali",
]

__version__ = "1.1.0"
