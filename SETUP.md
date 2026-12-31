# Setup and running

There are two ways to run this project:

1. **Library and CLI** (`speech_pipeline`). Runs on any CPU, takes minutes to install, and covers LID, G2P, translation and the evaluation metrics.
2. **Full pipeline** (`B23CM1063_SPEECH_ASSIGNMENT_2/pipeline.py`). Reproduces every stage, including Whisper and voice cloning. A CUDA GPU is recommended (it was developed on a Colab T4).

## Prerequisites

| | Library and CLI | Full pipeline |
|---|---|---|
| Python | 3.10 – 3.14 (tested with 3.11, 3.13 and 3.14) | 3.10 – 3.11 (Colab default); Coqui TTS and DeepFilterNet lag behind new Python releases |
| System | none (`soundfile` ships libsndfile, which reads WAV, FLAC and MP3) | `espeak-ng`, `ffmpeg` |
| Hardware | any CPU; about 35 s for 10 min of audio on 8 cores | CUDA GPU with 8 GB or more (Whisper-medium plus YourTTS); CPU works but takes hours |
| Disk | about 300 MB | about 6 GB of models (Whisper-medium 1.5 GB, YourTTS, DeepFilterNet) |

## 1. Library and CLI

```bash
git clone https://github.com/kathanCodes/SPEECH_UNDERSTANDING_ASSIGNMENT_2.git
cd SPEECH_UNDERSTANDING_ASSIGNMENT_2
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Commands

```bash
# Frame-level Hindi/English ID with the submitted SVM weights (models/lid_weights.npz)
speech-pipeline lid path/to/audio.wav \
    --denoise \                       # spectral subtraction first (as in the pipeline)
    --max-seconds 600 \               # optional
    --csv frames.csv \                # start_s,label,decision_score per 1 s frame (0.5 s hop)
    --events switches.csv             # time_s,from_lang,to_lang

# Hinglish to IPA (rule-based table)
speech-pipeline ipa "yeh model bahut achha perform karta hai"

# English to Santhali technical terms (bundled 226-entry corpus, or --corpus my.json)
speech-pipeline translate "speech recognition with hidden markov model" --show-oov

# Score predicted switch times against a reference annotation (CSV with a time_s column)
speech-pipeline boundaries reference.csv switches.csv --tolerance 0.2
```

`python -m speech_pipeline …` works too. To try the CLI on the submitted audio:

```bash
mkdir -p data && unzip -o B23CM1063_SPEECH_ASSIGNMENT_2/audio.zip -d data
speech-pipeline lid data/audio/original_segment.mp3 --denoise --events data/switches.csv
```

### Using it from Python

```python
import librosa
from speech_pipeline import LIDModel, extract_frame_features, spectral_subtraction, switch_events

model = LIDModel.from_npz("B23CM1063_SPEECH_ASSIGNMENT_2/models/lid_weights.npz")
y, sr = librosa.load("lecture.wav", sr=16_000)
feats, times = extract_frame_features(spectral_subtraction(y, sr), sr, 16_000, 8_000)
events = switch_events(model.predict(feats), times)
```

### Tests and lint

```bash
pytest                     # 21 tests
ruff check . && ruff format --check .
```

## 2. Full pipeline

### On Google Colab (as submitted)

1. Upload `pipeline.py` and the two WAV inputs: the lecture, with a file name containing `original` or `lecture`, and the reference voice, with a name containing `student`, `ref`, `voice` or `speaker`. Put them in `/content`. `audio.zip` has the inputs used; `original_segment.mp3` must be converted to WAV first (`ffmpeg -i original_segment.mp3 -ar 16000 original_segment.wav`).
2. Select a GPU runtime. Then either paste the cells in order, or run `!python pipeline.py`. On Colab the script installs its own dependencies.
3. Outputs go to `/content/working/output/` (`plots/`, `audio/`, `models/`, CSV/JSON/TXT), and are also zipped to `/content/working/speech_assignment_submission_final.zip`.

### Locally (Linux)

```bash
sudo apt-get install -y espeak-ng libespeak-ng-dev ffmpeg
python3.11 -m venv .venv-full && source .venv-full/bin/activate
pip install -r B23CM1063_SPEECH_ASSIGNMENT_2/requirements.txt
pip install torch==2.4.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel

mkdir -p data && unzip -o B23CM1063_SPEECH_ASSIGNMENT_2/audio.zip -d data
ffmpeg -i data/audio/original_segment.mp3 -ar 16000 data/audio/original_segment.wav
rm data/audio/output_LRL_cloned.wav data/audio/adversarial_5s_segment.wav   # outputs, not inputs

SPEECH_DATA_DIR=./data SPEECH_OUTPUT_DIR=./output python B23CM1063_SPEECH_ASSIGNMENT_2/pipeline.py
```

### Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `SPEECH_DATA_DIR` | `/content` | Folder searched recursively for input `.wav` files |
| `SPEECH_OUTPUT_DIR` | `/content/working/output` | Where plots, audio, models and metrics are written |
| `SPEECH_ARCHIVE_PATH` | `/content/speech_assignment_submission_final` on Colab, else `<output>_submission` | Archive path for cell 12 (`.zip` is appended) |
| `SPEECH_INSTALL_DEPS` | unset | Set to `1` to let the script pip/apt-install its dependencies outside Colab |

A rerun will not reproduce the submitted numbers bit-for-bit. Whisper decoding on a different GPU, DeepFilterNet availability, and library versions all change intermediate signals. The trained LID weights in `models/` are the submitted ones.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `error: LID weights not found` | Run from a clone of this repository, or pass `--weights path/to/lid_weights.npz` |
| `UserWarning: Trying to estimate tuning from empty frequency set` | Comes from near-silent frames in `chroma_stft`. Harmless; the CLI suppresses it |
| `InconsistentVersionWarning` when unpickling `lid_weights.pkl` | The model was pickled with scikit-learn 1.6.1. Use `LIDModel.from_npz` (no pickle, no version lock), or install `scikit-learn==1.6.1` |
| `FileNotFoundError: No WAV files in …` | Set `SPEECH_DATA_DIR`; inputs must be `.wav` |
| `phonemizer` / espeak errors | Install `espeak-ng`. The pipeline then falls back to the rule-based G2P |
| CUDA out of memory | The pipeline unloads Whisper before TTS. Use a 16 GB GPU, or set `MODEL_SIZE = "small"` in cell 6 (results will differ) |
