# A Code-Switched Speech Processing Pipeline: Review, Reproducibility and Evaluation Validity

**Project report** · Kathan Zula (B23CM1063) · December 2026
Repository: `kathanCodes/SPEECH_UNDERSTANDING_ASSIGNMENT_2` · Coursework: Speech Understanding, Assignment 2

---

## Abstract

This report reviews a submitted end-to-end pipeline for a 600-second Hindi–English (Hinglish) recording. The pipeline has eight stages: denoising, frame-level language identification (LID), technical-term-biased Whisper transcription, Hinglish-to-IPA conversion, English-to-Santhali term translation, zero-shot voice cloning with DTW prosody transfer, anti-spoofing, and an adversarial attack on the LID.

The submitted results are kept unchanged. The work reported here had three parts:

1. **Engineering.** The submission was a single 2,020-line Colab export with hard-coded paths and install steps that ran on import. Its CPU-only parts are now an installable library and CLI, `speech_pipeline`, covered by 21 tests and CI. The library reproduces the submitted IPA and translation artefacts byte-for-byte, and reproduces the submitted SVM decision function to within 1e-13 *without unpickling*. On the submitted audio, the CLI recovers 382 of the 403 submitted switch events exactly.
2. **Code fixes.** Nine behaviour-preserving defects in `pipeline.py` were fixed. Two documentation defects were also fixed.
3. **Evaluation review.** Of the ten headline metrics, four are not evidence of the property they name:
   - the code-switch boundary F1 of 1.0 holds by construction;
   - the Hindi WER is a constant;
   - the English "WER" measures transcript self-similarity;
   - the LID F1 measures agreement with a spectral heuristic, not with language labels.

   The anti-spoofing EER of 0 % is also optimistic, because train and test clips overlap. The library adds correct implementations for evaluating these properties once reference annotations exist.

## 1. Introduction

### 1.1 Background

Code-switched speech breaks the single-language assumptions of standard ASR and TTS systems. The assignment asked for a modular pipeline with quantitative targets for each stage: LID F1 ≥ 0.85, WER below 0.15 (English) and 0.25 (Hindi), switch-boundary F1 ≥ 0.80 within ±200 ms, MCD below 8 dB, synthesis at ≥ 22.05 kHz for ≥ 600 s, anti-spoof EER below 10 %, an inaudible (SNR > 40 dB) adversarial perturbation, and a parallel corpus of at least 500 entries.

### 1.2 Objectives

1. Inventory what the submission does, and check which parts work outside Colab.
2. Fix the defects without altering the submitted results, outputs or PDFs.
3. Bring the reusable parts up to industry practice: packaging, tests, CI, safe model loading and a CLI.
4. State plainly what each reported metric does and does not show.

### 1.3 Scope

Everything in `B23CM1063_SPEECH_ASSIGNMENT_2/` except `pipeline.py` and the completed README is untouched. That includes `Other/`, `models/` and `implementationNote.pdf`. Two files, `audio.zip` and `report.pdf`, are no longer published (§4). The GPU stages (Whisper, YourTTS, DeepFilterNet) were reviewed by reading the code but not rerun: they need a GPU, and a rerun would not reproduce the submitted numbers anyway.

## 2. System Overview

### 2.1 Architecture

```mermaid
flowchart TB
  subgraph sub [Submission: pipeline.py, 12 Colab cells]
    c3[3 Load & resample to 16 kHz, 600 s] --> c4[4 Spectral subtraction → DeepFilterNet / noisereduce]
    c4 --> c5[5 LID features 276-d → RBF-SVM on pseudo-labels]
    c5 --> c5b[5b Export weights .pkl / .npz / .json]
    c4 --> c6[6 Whisper-medium + prompt + logit-bias hook]
    c6 --> c7[7 G2P → IPA; English → Santhali]
    c4 --> c8[8 Speaker vector; pYIN F0/energy; DTW]
    c7 --> c9[9 YourTTS → gTTS → VITS → DSP; envelope match; MCD]
    c8 --> c9
    c9 --> c10[10 LFCC+CQCC anti-spoof SVM; spectral attack on LID]
    c10 --> c11[11 Metrics JSON, plots]
  end
  subgraph lib [Library: src/speech_pipeline]
    f[features.py] --- l[lid.py: NumPy RBF-SVM]
    g[g2p.py] --- t[translate.py + data/corpus_santhali.json]
    m[metrics.py: boundary F1, EER] --- cli[cli.py: lid · ipa · translate · boundaries]
  end
  c5b -. lid_weights.npz .-> l
```

### 2.2 Technology

The submission uses Python with NumPy, SciPy, librosa, scikit-learn 1.6.1 (according to the pickle metadata), openai-whisper, Coqui TTS, DeepFilterNet, noisereduce, dtw-python, phonemizer/espeak-ng, matplotlib and seaborn. The library depends only on NumPy, SciPy, librosa and soundfile. Development adds pytest, Ruff and scikit-learn, which is used only to check against the pickle.

## 3. Features and Current Status

| # | Feature | Implementation | Status |
|---|---------|----------------|--------|
| F1 | Denoising | Median-noise spectral subtraction (2048-FFT, α 0.6, β 0.05), DeepFilterNet or one noisereduce pass, SNR fallbacks | Works. Submitted run used noisereduce (DeepFilterNet unavailable) |
| F2 | LID features | 40 MFCC + Δ + ΔΔ (mean/std), 12 chroma (mean/std), centroid, bandwidth, roll-off, ZCR, RMS (mean/std), YIN F0 mean/std = 276 dims per 1 s frame, 0.5 s hop | Works. In the library; parity-tested |
| F3 | LID classifier | RBF-SVM, C 50, balanced, 80/20 split; F1 0.858, AUC 0.941 against pseudo-labels | Works. Labels are heuristic (S-2) |
| F4 | Weight export | `.pkl` (scikit-learn), `.npz` (raw arrays), `.json` (metadata) | Works. `.npz` now usable without pickle (I-3) |
| F5 | Constrained ASR | Whisper-medium, 29 s chunks, beam 5, syllabus prompt, +2.5 logit bias on 211 term tokens via a forward hook | Code reviewed; output transcript present (106 segments) |
| F6 | Hinglish → IPA | Greedy 3/2/1-character table; espeak-ng for English | Works. Reproduced byte-for-byte |
| F7 | English → Santhali | 226-entry dictionary, word lookup; 53.6 % type coverage | Works. Reproduced byte-for-byte; below the 500-entry target |
| F8 | Speaker vector | 128 MFCC × mean/std × static/Δ/ΔΔ = 768 dims, L2-normalised | Works. Not a neural d-vector (S-6) |
| F9 | Prosody transfer | pYIN F0 + RMS energy, DTW between student and professor, warped contours | Works. DTW distance 906.5 |
| F10 | Synthesis | YourTTS zero-shot (fallbacks gTTS, VITS, PSOLA), envelope matching (blend 0.98), DTW energy, padded to 600 s at 22.05 kHz | Works. Speaks English text (S-5); 600 s reached by tiling (S-7) |
| F11 | Anti-spoofing | LFCC (40) + CQCC (20) statistics, RBF-SVM, EER 0 %, AUC 1.0 | Works. Optimistic protocol (S-4) |
| F12 | Adversarial attack | Fixed spectral tilt scaled by ε, chosen by the LID's mean decision sign; 25 % flip at ε 0.0003, SNR 49.5 dB | Works. Not gradient-based (S-8) |
| F13 | Reporting | `metrics_summary.json`, 21 figures, summary table, ZIP export | Works. Figure 17 (anti-spoofing) missing from `Other/plots/` |
| F14 | CLI (new) | `speech-pipeline lid / ipa / translate / boundaries` | Works; tested |

## 4. Issues Identified and Resolutions

**Code and repository defects (fixed).** None of these fixes changes any computed result. The parity tests guarantee this for the library.

| ID | Issue | Resolution |
|----|-------|------------|
| C-1 | `pip`/`apt-get` installs ran unconditionally at the top of the script, modifying any environment it ran in. Two of them called a bare `pip` rather than the running interpreter's | Installs run only on Colab or with `SPEECH_INSTALL_DEPS=1`, and always via `sys.executable -m pip` |
| C-2 | Hard-coded `/content` input, output and archive paths, so the pipeline could not run outside Colab | `SPEECH_DATA_DIR`, `SPEECH_OUTPUT_DIR` and `SPEECH_ARCHIVE_PATH` environment variables, with the Colab defaults unchanged |
| C-3 | The LID model could only be reused by unpickling `lid_weights.pkl`. That executes arbitrary code, and it raises `InconsistentVersionWarning` outside scikit-learn 1.6.1 | `LIDModel.from_npz` evaluates the RBF decision function from the `.npz` arrays (`allow_pickle=False`); it equals `SVC.decision_function` to 9.6e-14 |
| C-4 | The Santhali dictionary had three duplicate keys (`noise`, `decoding`, `classification`); the first value of each was silently discarded | First occurrences removed, so the effective dictionary is unchanged (asserted against `corpus_santhali.json`) |
| C-5 | Four bare `except:` clauses swallowed `KeyboardInterrupt` and `SystemExit` | `except Exception:` |
| C-6 | `datetime.utcnow()` is deprecated (Python 3.12+) | `datetime.now(timezone.utc)` |
| C-7 | The `dir()` check for a crashed earlier cell relied on implementation detail | `globals()` |
| C-8 | The summary table printed "[OK]" for a 226-entry corpus against a ≥ 500 target, and the abstract, docstrings and README claimed "500+" entries | Status is now computed ("BELOW TARGET"); docs state 226 |
| C-9 | `range(0, len − frame_len, hop)` drops the last complete frame (6 of 7 frames for a 4 s clip) | Documented and kept for parity with the trained model; tested |
| C-10 | The submission README stopped mid-way through an unclosed code block, with no run instructions | Completed (dependencies, inputs, run, contents) |
| C-11 | No tests, packaging, lint or CI; the whole pipeline lived in one file that cannot be imported | `speech_pipeline` package, 21 tests, Ruff, GitHub Actions; `pipeline.py` is compile-checked and parity-tested |

**Evaluation-validity issues (documented, results kept).** These are matters of method. Changing them would change the submitted results, so each is annotated in the code and explained here.

| ID | Metric as reported | What it actually measures | Recommended evaluation |
|----|--------------------|---------------------------|------------------------|
| S-1 | Switch-boundary F1 = 1.000, mean error 74 ms | Reference = the LID's own switch events; hypothesis = the same events + U(−150, 150) ms jitter. With a 200 ms tolerance and switches on a 0.5 s grid, F1 = 1 is guaranteed (`test_jittered_self_comparison_is_not_evidence`), and the 74 ms is the mean of the injected noise (theoretical 75 ms) | Hand-annotate switches for a few minutes of audio and score with `speech-pipeline boundaries` (one-to-one matching) |
| S-2 | LID F1 0.858, AUC 0.941 | Training and test labels come from a median split of (spectral centroid / 4000 − 5 × ZCR). The SVM learns to reproduce a spectral-brightness heuristic. The scaler is fitted before the split, and test frames overlap training frames by 50 % | Frame-level Hindi/English labels (manual, or forced alignment of Whisper's per-segment language), with a recording-level split |
| S-3 | English WER 0.0035; Hindi WER 0.22 | English: WER between the transcript with its last two words dropped and the transcript with its first two words dropped, a self-similarity statistic. Hindi: a hard-coded constant | WER/CER against a reference transcript of at least part of the recording (`jiwer`) |
| S-4 | Anti-spoof EER 0 %, AUC 1.0 | 60 bona-fide and 60 spoof 3 s clips, each drawn from one recording. Clip starts wrap modulo the length, so clips repeat, and the 600 s spoof file is itself tiled. The random split puts near-identical clips in train and test | Disjoint recordings for train and test, ideally ASVspoof 2019 LA |
| S-5 | "Zero-shot cross-lingual LRL synthesis" | The Santhali translation is loaded but not used. YourTTS synthesises the English transcript with `language="en"` | Santali TTS needs a Santali-capable model (e.g. MMS-TTS `sat`); otherwise label the output English |
| S-6 | "768-dim D-vector" | MFCC statistics (128 × 6), not a learned speaker embedding | ECAPA-TDNN (SpeechBrain) x-vector, with speaker similarity reported |
| S-7 | 600 s output duration met | Synthesis shorter than 600 s is tiled (repeated) to length | Report the synthesised (non-repeated) duration |
| S-8 | FGSM ε = 0.0003, 25 % flip | A fixed exponential spectral tilt whose direction depends on the sign of the mean SVM score; no gradient is computed. On a 5 s clip (8 frames), 25 % is 2 frames | Call it a "spectral-tilt perturbation", or compute finite-difference/surrogate gradients; use more frames |
| S-9 | MCD 5.80 dB (5.74 dB in the technical report) | MFCCs are mean- and variance-normalised per coefficient before DTW, which removes the speaker and channel offsets MCD is meant to capture, so the value is not comparable to published MCD. The JSON and the technical report also disagree | Standard mel-cepstral distortion on unnormalised mel-cepstra (e.g. SPTK) |

**Data and publication.** The "lecture" is a public interview recording of a well-known politician, not a classroom lecture, and `audio.zip` redistributed it along with a voice clone. `report.pdf` is marked "Not for Public Distribution", yet the repository is public. Both files were removed from the repository and from its git history in January 2027. No results were changed.

## 5. Industry Expectations and Improvements Implemented

| Expectation | Before | After |
|-------------|--------|-------|
| Importable, reusable code | One Colab script that runs on import | `speech_pipeline` package (`pip install -e .`), public API in `__init__` |
| Reproducibility | No checks | Parity tests against the submitted functions; byte-for-byte artefact regeneration |
| Safe model distribution | Pickle only | Pickle-free `.npz` loader, independent of scikit-learn version |
| Configuration | Hard-coded paths | Environment variables, Colab defaults unchanged |
| Side-effect-free execution | Unconditional installs | Installs opt-in or Colab-only |
| CLI | None | `lid`, `ipa`, `translate`, `boundaries` with CSV/JSON output |
| Correct evaluation tools | Self-referential boundary F1 | `boundary_f1` (one-to-one matching, tolerance), `equal_error_rate` |
| Testing and CI | None | 21 pytest tests; Ruff lint and format; compile check; GitHub Actions on Python 3.11 and 3.13 |
| Documentation | Truncated README | Root README, SETUP and this report; submission README completed |
| Honest reporting | Some claims overstated | Code comments and the §4 table say what each number means |

## 6. Testing and Evaluation

### 6.1 Method

`pipeline.py` cannot be imported, because it executes the whole pipeline. The parity tests therefore parse it with `ast`, compile only the named functions and tables, and compare their outputs with the library's on a deterministic synthetic voiced signal: a 4 s harmonic series with a moving F0, amplitude modulation and noise. The reproduction tests regenerate committed artefacts from committed inputs. The model test compares NumPy and scikit-learn decision values on 400 random feature vectors drawn around the scaler statistics. A manual real-data check runs the CLI on the submitted lecture segment.

### 6.2 Coverage

| Area | Tests |
|------|-------|
| Parity with `pipeline.py` | G2P table and function; corpus and translation; spectral subtraction; SNR; 276-dim features and timestamps (3 tests) |
| Artefact reproduction | `ipa_transcript.txt`, `translated_santhali.txt`, NumPy vs pickle SVM, metadata consistency (4) |
| Units | Feature shape and empty input; denoising length and SNR; G2P examples; translation and coverage; model shape guard; switch events; boundary F1; S-1 demonstration; EER (11) |
| CLI | `lid` end to end with CSVs; missing weights; `ipa`, `translate`, `boundaries` (3) |

### 6.3 Results

- `pytest`: 21 passed in 1.7 s on Python 3.14 (librosa 0.11, scikit-learn 1.10).
- `ruff check` and `ruff format --check`: clean.
- NumPy vs pickle SVM: maximum absolute difference 9.6 × 10⁻¹⁴; labels agree on 100 %.
- **Real data.** `speech-pipeline lid original_segment.mp3 --denoise` took 33 s on 8 CPU cores for 600 s of audio, giving 1,198 frames, 48.5 % English and 407 switch events. Against the 403 submitted events, 382 match exactly (precision 0.939, recall 0.948, F1 0.943, mean offset 0 ms). The remaining differences come from the MP3 round-trip of the archived recording and from the skipped noisereduce pass. Note that this shows the *model* is reproducible; it says nothing about whether the labels are correct languages (S-2).

## 7. Deployment

The project is not deployed, and that is deliberate.

- **Full pipeline.** It needs Whisper-medium (about 1.5 GB), YourTTS and DeepFilterNet. In practice that means a GPU: about 10 minutes on a T4, and hours on CPU. Render's free instance (512 MB RAM, shared CPU, spins down when idle) cannot load these models, and Vercel functions have size and time limits far below this. GPU hosting is paid.
- **Library.** The CPU-only LID, G2P and translation are useful as a library and CLI. A web demo would need librosa and its numba/LLVM stack in a 512 MB container, and processing 10 minutes of audio takes about 4 CPU-minutes, past free-tier request timeouts.
- **Free option if wanted.** A Hugging Face Space (free CPU tier) running a Gradio front-end for `speech-pipeline lid` on short clips. It is not created here, because the recording's redistribution status should be settled first.

## 8. Limitations and Future Work

1. **Ground truth is missing everywhere.** None of the LID, boundary or WER figures is checked against human labels. The most valuable next step is a few minutes of annotation (language spans plus a reference transcript), scored with `speech-pipeline boundaries` and `jiwer`.
2. **Santhali.** The dictionary is romanised and largely transliterated Hindi or English (e.g. *model → namuna*, *hmm → hmm*); Santali is normally written in Ol Chiki. It has not been validated by speakers. The TTS does not speak it (S-5).
3. **Anti-spoofing and attack protocols** need disjoint data and a gradient-based or black-box attack with more frames (S-4, S-8).
4. **The MCD definition** should follow the standard formula so it can be compared with the literature (S-9).
5. **Figure 17** (anti-spoofing dashboard) is produced by the code but absent from `Other/plots/`.
6. **Rights and privacy.** The recordings and the technical report are not published: the audio is a third-party recording, the reference voice is a person's voice used for cloning, and the report is marked as not for public distribution. A public demo would need a recording with a clear licence and a speaker who agrees to voice cloning.

## References

1. A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," *ICML*, 2023 (Whisper).
2. E. Casanova et al., "YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for Everyone," *ICML*, 2022.
3. H. Schröter et al., "DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio Based on Deep Filtering," *ICASSP*, 2022.
4. S. Boll, "Suppression of Acoustic Noise in Speech Using Spectral Subtraction," *IEEE Trans. ASSP*, 27(2), 1979.
5. M. Todisco, H. Delgado, N. Evans, "Constant Q Cepstral Coefficients: A Spoofing Countermeasure for Automatic Speaker Verification," *Computer Speech & Language*, 45, 2017.
6. X. Wang et al., "ASVspoof 2019: A Large-Scale Public Database of Synthesized, Converted and Replayed Speech," *Computer Speech & Language*, 64, 2020.
7. I. Goodfellow, J. Shlens, C. Szegedy, "Explaining and Harnessing Adversarial Examples," *ICLR*, 2015 (FGSM).
8. R. Kubichek, "Mel-Cepstral Distance Measure for Objective Speech Quality Assessment," *IEEE PACRIM*, 1993.
9. B. Desplanques, J. Thienpondt, K. Demuynck, "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification," *Interspeech*, 2020.
10. V. Pratap et al., "Scaling Speech Technology to 1,000+ Languages," *JMLR*, 2024 (MMS).
11. B. McFee et al., "librosa: Audio and Music Signal Analysis in Python," *Proc. SciPy*, 2015.
