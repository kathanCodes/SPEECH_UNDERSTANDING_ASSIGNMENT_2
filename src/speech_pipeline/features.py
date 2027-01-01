"""Signal-level helpers and the 276-dimensional LID frame features (pipeline cells 4-5)."""

from __future__ import annotations

import librosa
import numpy as np

#: 40 MFCC x (mean, std) x (static, delta, delta-delta) + 12 chroma x 2 + 12 scalars.
FEATURE_DIM = 40 * 2 * 3 + 12 * 2 + 12


def snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR of ``clean`` against the residual ``noisy - clean`` in dB (as in pipeline cell 4)."""
    n = noisy[: len(clean)] - clean
    return float(10 * np.log10(np.mean(clean**2) / (np.mean(n**2) + 1e-12)))


def spectral_subtraction(
    signal: np.ndarray, sr: int, noise_frames: int = 80, alpha: float = 0.6, beta: float = 0.05
) -> np.ndarray:
    """Conservative magnitude spectral subtraction.

    The noise profile is the per-bin median of the first ``noise_frames`` STFT
    frames; ``alpha`` scales the subtracted estimate and ``beta`` sets a spectral
    floor relative to the input magnitude (limits musical noise). ``sr`` is kept
    for API symmetry with the pipeline.
    """
    del sr
    S = librosa.stft(signal, n_fft=2048, hop_length=512)
    mag, ph = np.abs(S), np.angle(S)
    noise_est = np.median(mag[:, :noise_frames], axis=1, keepdims=True)
    mag_clean = np.maximum(mag - alpha * noise_est, beta * mag)
    return librosa.istft(mag_clean * np.exp(1j * ph), hop_length=512, length=len(signal)).astype(np.float32)


def extract_frame_features(
    signal: np.ndarray, sr: int, frame_len: int, hop_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Frame-level LID features, identical to ``extract_frame_features`` in pipeline cell 5.

    Returns ``(features, start_times_s)`` with ``features.shape == (n_frames, FEATURE_DIM)``.
    A trailing partial frame is dropped, as in the pipeline.
    """
    features, timestamps = [], []
    for start in range(0, len(signal) - frame_len, hop_len):
        chunk = signal[start : start + frame_len]
        mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=40, n_fft=512, hop_length=128)
        d1 = librosa.feature.delta(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2)
        sc = librosa.feature.spectral_centroid(y=chunk, sr=sr, hop_length=128)[0]
        sb = librosa.feature.spectral_bandwidth(y=chunk, sr=sr, hop_length=128)[0]
        sr_f = librosa.feature.spectral_rolloff(y=chunk, sr=sr, hop_length=128)[0]
        zcr = librosa.feature.zero_crossing_rate(chunk, hop_length=128)[0]
        rms = librosa.feature.rms(y=chunk, hop_length=128)[0]
        chroma = librosa.feature.chroma_stft(y=chunk, sr=sr, hop_length=128)
        try:
            f0 = librosa.yin(chunk, fmin=60, fmax=400, sr=sr)
            f0_voiced = f0[f0 > 0]
            f0_mean = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else 0.0
            f0_std = float(np.std(f0_voiced)) if len(f0_voiced) > 0 else 0.0
        except Exception:
            f0_mean, f0_std = 0.0, 0.0

        feat = np.concatenate(
            [
                mfcc.mean(1), mfcc.std(1),
                d1.mean(1), d1.std(1),
                d2.mean(1), d2.std(1),
                chroma.mean(1), chroma.std(1),
                [
                    sc.mean(), sc.std(),
                    sb.mean(), sb.std(),
                    sr_f.mean(), sr_f.std(),
                    zcr.mean(), zcr.std(),
                    rms.mean(), rms.std(),
                    f0_mean, f0_std,
                ],
            ]
        )  # fmt: skip
        features.append(feat)
        timestamps.append(start / sr)
    if not features:
        return np.empty((0, FEATURE_DIM), dtype=np.float32), np.empty(0)
    return np.array(features, dtype=np.float32), np.array(timestamps)
