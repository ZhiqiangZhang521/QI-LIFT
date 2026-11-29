# Feature-extraction guide

This release contains the depression-task EEG and speech extractors. It does not contain the EEG–EOG emotion pipeline or QI-LIFT model implementation.

## 1. Resting EEG

Source: [`extract_matlab_restingstate_channel_features.m`](../signal_processing/extract_matlab_restingstate_channel_features.m).

### Inputs

- A metadata CSV containing `subject_id` and `diagnosis`. Keep participant identifiers as strings; `HC` and `MDD` are the intended diagnosis labels.
- Resting EEG `.mat` recordings, with one numeric two-dimensional signal matrix per file. The loader chooses the largest numeric matrix, infers orientation, retains up to 128 electrodes, and checks an optional `samplingRate` field.
- A channel-coordinate file. The supplied `AdultAverageNet128_v1.sfp` defines E1–E128; the script reads it without requiring EEGLAB.
- A writable output directory.

Check the matrix selected by the loader when a `.mat` file has multiple numeric matrices. Signal amplitudes must be in **microvolts**, consistent with the rejection threshold. The default sampling rate is 250 Hz; the script does not resample recordings whose rate differs.

### Default processing settings

| Step | Setting in the supplied script |
| --- | --- |
| Bad-channel detection | Robust Z scores of channel SD and peak-to-peak amplitude; cutoff 3.5, with flat channels also marked |
| Bad-channel replacement | Weighted interpolation from up to six nearest good electrodes |
| Signal centering | Subtract each channel's temporal mean |
| Notch | 50 Hz, Q = 35, forward–backward filtering |
| Passband | Fourth-order high-pass at 1 Hz followed by fourth-order low-pass at 45 Hz, both forward–backward |
| Reference | Common average |
| Segmentation | Nonoverlapping 4 s windows |
| Window rejection | Nonfinite samples or any channel exceeding 250 µV peak-to-peak |
| Spatial neighborhood | Four nearest scalp neighbors |
| Subject aggregation | Mean over retained windows, omitting missing values |

The script defines **18 features per electrode**, or **2,304 candidates** for 128 electrodes:

| Partition | Per-electrode descriptors |
| --- | --- |
| Temporal (8) | SD, RMS, peak-to-peak amplitude, line length, Hjorth activity, mobility, complexity, sample entropy |
| Frequency (7) | Relative theta, alpha and beta power; log theta/beta, alpha/beta, theta/alpha and (theta+alpha)/beta ratios |
| Spatial (3) | Weighted local correlation, local alpha coherence and local beta coherence |

Frequency powers use Welch spectra with a periodic Hann window, up to 512 samples and 50% overlap; relative power uses 1–45 Hz as the denominator. Bands are theta 4–8 Hz, alpha 8–13 Hz and beta 13–30 Hz, with inclusive endpoints as implemented. Coherence uses up to 256 samples and 50% overlap.

Sample entropy uses order 2 and tolerance 0.2 × SD. For runtime, the original script subsamples each window to approximately 48 points before calculating sample entropy. This approximation is retained and is not equivalent to sample entropy computed at every original time point.

### Outputs

The main outputs are:

- `matched38_electrode_features_window_wide.csv`: one row per retained window.
- `matched38_electrode_features_subject_wide.csv`: unstandardized participant features.
- `matched38_electrode_feature_dictionary.csv`: feature names, families and definitions.
- `matched38_electrode_neighbors.csv`: the spatial neighbor graph.
- `matched38_electrode_preprocessing_report.csv`: retained windows and bad-channel counts.

The `matched38_` names are retained from the source; the script processes the participants listed in the metadata rather than enforcing a cohort of exactly 38.

It also writes intermediate `.mat` files and a standardized feature table. Use **unstandardized** participant features for classification, fitting all population-dependent transformations within training folds.

### Synthetic run

From the repository root in MATLAB:

```matlab
run('examples/demo_eeg.m')
```

The example generates a 128-channel, 250 Hz signal and synthetic metadata under `outputs/demo_eeg/`. It configures a temporary copy of the supplied extractor and checks that its participant feature table contains all 2,304 descriptors.

Required MATLAB toolboxes: Signal Processing Toolbox and Statistics and Machine Learning Toolbox. No participant data are used by the example.

## 2. Speech

Sources: [`audio_preprocessing.py`](../signal_processing/audio_preprocessing.py), [`audio_features.py`](../signal_processing/audio_features.py) and [`audio_pipeline.py`](../signal_processing/audio_pipeline.py).

### Inputs and execution

```bash
python -m pip install -r requirements.txt
python extract_audio.py --input path/to/audio --config configs/audio.example.json --output outputs/audio
```

The input may be one audio file or a directory searched recursively for WAV, FLAC, MP3 and M4A files. Decoder support for compressed formats depends on the local audio backend.

The source infers participant identifiers from a leading numeric token in the parent directory, or otherwise from the filename. For example:

```text
audio/
  10001/
    clip_01.wav
    clip_02.wav
  10002/
    clip_01.wav
```

Check these inferred identifiers before using participant averages.

### Processing and MFCC definitions

The source loads mono audio at the configured sample rate, peak-normalizes it, and applies VAD. Only voiced samples enter the acoustic feature calculations. The retained samples are concatenated in their original order; MFCC extraction therefore uses this voiced waveform rather than the full original timeline.

MFCC settings in the source are:

```python
mfcc = librosa.feature.mfcc(
    y=y_voiced, sr=sr, n_mfcc=13, n_fft=1024, hop_length=256
)
```

Other parameters use the installed librosa defaults. Each coefficient is summarized by its mean and population SD (`numpy.std`, `ddof=0`), producing 26 MFCC features. Recordings from the same participant are averaged with equal weight.

The full supplied routine additionally computes pause and voicing statistics, pitch, intensity, jitter, shimmer, harmonic-to-noise ratio, and spectral descriptors. The release's column schema enumerates the 67 output descriptors declared by that routine. The paper's speech partition uses the 26 MFCC candidates.

The short-voiced-signal branch returns missing acoustic descriptors if fewer than 1,024 voiced samples remain. Parselmouth failures yield missing voice-quality values. Inspect missingness before any later fold-specific imputation.

### Configuration and VAD

`configs/audio.example.json` is an explicitly labeled **example**. The supplied source directory did not contain the original `AudioConfig` module, so this release provides the required configuration fields without claiming that the example values recover the historical audio settings.

The CLI requires WebRTC VAD by default. `webrtcvad-wheels` supplies the `webrtcvad` module. The source also contains a frame-energy fallback; selecting it requires `--allow-energy-vad` when WebRTC is unavailable, and the chosen backend is recorded. These backends are not interchangeable.

Noise reduction is disabled in the release CLI. The original optional-denoising function remains available in the source.

### Outputs

- `audio_recording_features.csv`: recording-level acoustic descriptors.
- `audio_subject_features.csv`: participant means across recordings.
- `audio_subject_mfcc_features.csv`: participant IDs and the 26 MFCC columns.
- `extraction_settings.json`: configuration, VAD backend and record counts.

The CLI never fits a population scaler. The original `audio_pipeline.py` also contains descriptive standardization utilities; do not use their cohort-wide output as cross-subject classifier input.

### Synthetic run and tests

```bash
python examples/demo_audio.py
python -m unittest discover -s tests -v
```

The example generates an artificial voiced waveform and exports features under `outputs/demo_audio/`. It does not approximate an actual participant recording or validate the paper's classification performance.

## 3. Current release boundary

The core signal-processing files above are preserved from the provided source directory. This release adds the missing audio schema and configuration, a command-line wrapper, documentation and synthetic validation.

Model training, kernel fusion, evaluation and attribution code will be published upon paper acceptance. No raw recordings or private metadata are redistributed.
