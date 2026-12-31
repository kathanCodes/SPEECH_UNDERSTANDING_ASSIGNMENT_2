# Code-Switched Speech Processing Pipeline (Hinglish → Santhali)

[![CI](https://github.com/kathanCodes/SPEECH_UNDERSTANDING_ASSIGNMENT_2/actions/workflows/ci.yml/badge.svg)](https://github.com/kathanCodes/SPEECH_UNDERSTANDING_ASSIGNMENT_2/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-3776ab)
![Coursework](https://img.shields.io/badge/type-coursework-6c757d)

Speech Understanding, Assignment 2 (Kathan Zula, B23CM1063). This is an end-to-end pipeline for a 10-minute Hindi–English ("Hinglish") recording. It covers:

- denoising
- frame-level language identification (LID)
- term-biased Whisper transcription
- Hinglish to IPA conversion
- English to Santhali term translation
- zero-shot voice cloning with DTW prosody transfer
- anti-spoofing
- an adversarial attack on the LID

> **About this repository.** The submitted work lives in [`B23CM1063_SPEECH_ASSIGNMENT_2/`](B23CM1063_SPEECH_ASSIGNMENT_2/): the code, the trained weights, every output, the audio, the report and the implementation note. Its **results are kept exactly as submitted**. The repository root adds `speech_pipeline`, a tested library and CLI. It reproduces the CPU-only parts of the pipeline bit-for-bit and runs the trained LID model without pickle or a GPU. [docs/REPORT.md](docs/REPORT.md) is a frank review of the methods, including which reported numbers are measurements and which are not.

## Features

| Module | What it does | Status |
|--------|--------------|--------|
| Denoising | Median-noise spectral subtraction (α 0.6, β 0.05), then DeepFilterNet or one gentle noisereduce pass, with SNR guards | ✅ in pipeline and library |
| Language ID | 276-dim MFCC/Δ/ΔΔ/chroma/F0/spectral features per 1 s frame, RBF-SVM (C 50) | ✅ pipeline, plus pickle-free inference in the library and `speech-pipeline lid` |
| Transcription | Whisper-medium with a syllabus prompt and a +2.5 logit bias on technical-term tokens (forward hook) | ✅ pipeline (GPU recommended) |
| Hinglish → IPA | Greedy longest-match grapheme table, espeak-ng for English | ✅ pipeline, library and `speech-pipeline ipa` |
| English → Santhali | 226-entry technical-term dictionary, word-by-word | ✅ pipeline, library and `speech-pipeline translate` |
| Voice cloning | MFCC-statistics speaker vector; DTW-warped F0/energy; YourTTS → gTTS → VITS → DSP fallbacks; spectral-envelope matching | ✅ pipeline (GPU) |
| Anti-spoofing | LFCC + CQCC features, RBF-SVM, EER | ✅ pipeline; EER helper in the library |
| Adversarial | Spectral-tilt perturbation sweep against the LID (SNR > 40 dB constraint) | ✅ pipeline |
| Evaluation | Metrics JSON, 21 figures | ✅ pipeline; correct boundary-F1 in the library |

**Submitted results** ([`Other/metrics_summary.json`](B23CM1063_SPEECH_ASSIGNMENT_2/Other/metrics_summary.json)): LID macro-F1 0.858 and AUC 0.941 against pseudo-labels, 403 switch events, MCD 5.80 dB, anti-spoof EER 0 %, 25 % LID flip rate at ε = 0.0003 (SNR 49.5 dB). The report's §4 and §8 explain how to read each of these. Several are agreement with the pipeline's own heuristics rather than accuracy against ground truth.

## Tech stack

Python · NumPy · SciPy · librosa · scikit-learn · openai-whisper · Coqui TTS (YourTTS/VITS) · DeepFilterNet / noisereduce · dtw-python · phonemizer + espeak-ng · pytest · Ruff · GitHub Actions

## Architecture

```mermaid
flowchart LR
  A[Lecture WAV] --> B[Denoise<br/>spectral subtraction + DFNet/noisereduce]
  B --> C[LID<br/>276-dim features, RBF-SVM]
  B --> D[Whisper-medium<br/>prompt + logit bias]
  D --> E[Hinglish → IPA]
  D --> F[English → Santhali<br/>226-term dictionary]
  R[Student reference WAV] --> G[Speaker vector + DTW prosody]
  B --> G
  D --> H[YourTTS / fallbacks<br/>+ envelope matching]
  G --> H
  H --> I[Anti-spoofing<br/>LFCC+CQCC SVM]
  C --> J[Spectral perturbation attack]
  subgraph lib [speech_pipeline library and CLI, CPU only, tested]
    C
    E
    F
  end
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # 21 tests: parity, reproduction, units

# Language ID on any recording, using the submitted weights
speech-pipeline lid lecture.wav --denoise --events switches.csv
speech-pipeline ipa "aaj hum speech processing ke baare mein baat karenge"
speech-pipeline translate "hidden markov model features" --show-oov
speech-pipeline boundaries reference.csv switches.csv --tolerance 0.2
```

To rerun the full pipeline (Whisper, TTS; a CUDA GPU is recommended), see [SETUP.md](SETUP.md#2-full-pipeline).

## Project structure

```
.
├── B23CM1063_SPEECH_ASSIGNMENT_2/   # submission, results unchanged
│   ├── pipeline.py                  # Colab export, 12 cells
│   ├── models/                      # LID weights (.npz/.pkl/.json), speaker vector, DTW arrays
│   ├── Other/                       # transcript, IPA, translation, corpus, CSVs, metrics, plots/
│   ├── audio.zip                    # lecture segment, reference, synthesis, adversarial clip
│   ├── report.pdf · implementationNote.pdf · requirements.txt · README.md
├── src/speech_pipeline/             # library + CLI (features, lid, g2p, translate, metrics, cli)
├── tests/                           # parity with pipeline.py, artefact reproduction, unit tests
├── docs/REPORT.md                   # academic review report
├── SETUP.md                         # how to run
├── pyproject.toml                   # package, Ruff, pytest config
└── .github/workflows/ci.yml
```

## Testing

- **Parity:** `tests/test_parity.py` compiles the actual functions and tables from `pipeline.py` (via the AST, because the file runs the whole pipeline on import). It asserts that the library gives identical outputs: the G2P table and function, the corpus and translation, spectral subtraction, SNR, and the 276-dim features.
- **Reproduction:** `tests/test_reproduction.py` regenerates `Other/ipa_transcript.txt` and `Other/translated_santhali.txt` byte-for-byte from the submitted transcript. It also checks that NumPy inference from `lid_weights.npz` equals the submitted scikit-learn pickle (to 1e-9, with identical labels).
- **Units and CLI:** features, denoising, boundary-F1 matching, EER and every CLI command.
- **Real data (manual):** `speech-pipeline lid` on the submitted `original_segment.mp3` gives 407 switch events. 382 of the 403 submitted events match exactly (boundary F1 0.94), despite the MP3 round-trip and the skipped noisereduce pass.

CI runs Ruff, a compile check of `pipeline.py`, the tests and a CLI smoke test on Python 3.11 and 3.13.

## Deployment

Not deployed. The full pipeline needs Whisper-medium and Coqui TTS (several GB of models and, in practice, a GPU), which free Vercel or Render tiers cannot host. The CPU-only parts are a library and CLI, not a web app. Reasons and options are in [docs/REPORT.md §7](docs/REPORT.md#7-deployment).

## Roadmap

- Hand-annotate language switches for a few minutes of audio, then report a real boundary F1 with `speech-pipeline boundaries`.
- Train and evaluate the LID on labelled speech, with a speaker- and recording-disjoint split, instead of on spectral pseudo-labels.
- Evaluate anti-spoofing on a standard corpus (e.g. ASVspoof) with disjoint train and test recordings.
- Replace the MFCC-statistics speaker vector with ECAPA-TDNN, and synthesise the Santhali text rather than the English transcript.

## Documentation

- [SETUP.md](SETUP.md): installation, CLI, full pipeline, troubleshooting
- [docs/REPORT.md](docs/REPORT.md): features, issues and resolutions, industry expectations, testing, limitations
- [Submission README](B23CM1063_SPEECH_ASSIGNMENT_2/README.md), [report.pdf](B23CM1063_SPEECH_ASSIGNMENT_2/report.pdf) and [implementationNote.pdf](B23CM1063_SPEECH_ASSIGNMENT_2/implementationNote.pdf)

## Licence and use

This is university coursework, submitted for Speech Understanding. No open-source licence is granted. The report is marked "Assignment Submission — Not for Public Distribution". The audio includes a third-party recording and a voice clone, so don't reuse or redistribute it.

## Author

Kathan Zula (B23CM1063) · GitHub [@kathanCodes](https://github.com/kathanCodes)
