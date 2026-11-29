<p align="center">
  <img src="docs/assets/qi-lift-banner.png" alt="QI-LIFT — Quantum-Inspired Local and Interleaved Fusion with Tensor Networks" width="100%">
</p>

<h1 align="center">QI-LIFT</h1>

<p align="center">
  <b>Quantum-Inspired Local and Interleaved Fusion with Tensor Networks<br>
  for Cross-Subject Depression and Emotion Recognition</b>
</p>

<p align="center">
  <a href="#release-status"><img alt="Release: Feature extraction" src="https://img.shields.io/badge/Release-Feature%20extraction-C0D7E9?style=flat-square&labelColor=334155"></a>
  <a href="docs/FEATURE_EXTRACTION.md"><img alt="Signals: EEG and Speech" src="https://img.shields.io/badge/Signals-EEG%20%2B%20Speech-D5EED0?style=flat-square&labelColor=334155"></a>
  <a href="#release-status"><img alt="Full code: Upon acceptance" src="https://img.shields.io/badge/Full%20code-Upon%20acceptance-E5D6E9?style=flat-square&labelColor=334155"></a>
</p>

<p align="center">
  <b>当前公开 EEG 与语音特征提取代码，完整代码将在论文录用后全部公开。</b><br>
  <b>EEG and speech feature-extraction code is available now.<br>
  The complete implementation will be released upon acceptance of the paper.</b>
</p>

---

## Overview

QI-LIFT combines partition-wise feature comparisons with interleaved joint encoding for cross-subject depression and emotion recognition. Tensor-chain topology organizes feature interactions, and input-dependent rotations encode the measurements within each sample.

This initial release provides the depression-task signal preprocessing and feature-extraction components. It makes the EEG descriptors and speech MFCC computations inspectable while the complete model release is being prepared.

## Release status

| Component | Availability |
| --- | --- |
| Resting EEG preprocessing | Available — MATLAB |
| EEG temporal, frequency and spatial features | Available — MATLAB |
| Speech preprocessing and acoustic features, including MFCC | Available — Python |
| Extraction instructions and synthetic examples | Available |
| QI-LIFT model, training, evaluation and interpretation code | Upon paper acceptance |

The current release covers feature extraction. Reproducing the reported classification results requires the complete implementation to be released after acceptance.

## Quick start

### Resting EEG

Open [`extract_matlab_restingstate_channel_features.m`](signal_processing/extract_matlab_restingstate_channel_features.m) in MATLAB. Set the four input/output paths near the beginning:

```matlab
matched_path = 'path/to/participants.csv';
eeg_dir = 'path/to/resting_eeg';
chanloc_path = 'path/to/QI-LIFT/signal_processing/AdultAverageNet128_v1.sfp';
out_root = 'path/to/outputs/eeg';
```

Run the script to export window-level and participant-level EEG feature tables, a feature dictionary, the local-neighbor graph, and preprocessing reports.

For a synthetic example that requires no participant data:

```matlab
run('examples/demo_eeg.m')
```

MATLAB requires Signal Processing Toolbox and Statistics and Machine Learning Toolbox. EEGLAB is optional; the script includes a channel-location reader.

### Speech

Use Python 3.10 or newer:

```bash
python -m pip install -r requirements.txt
python extract_audio.py --input path/to/audio --config configs/audio.example.json --output outputs/audio
```

`requirements-tested.txt` records the exact package versions used for the release's Python 3.12 synthetic checks.

The command exports recording-level acoustic features, participant-level features, and a separate 26-column MFCC table: the mean and standard deviation of each of 13 MFCC coefficients. Recordings belonging to the same participant are averaged.

The JSON file supplies **example runtime settings** because the original audio configuration was not included with the supplied extraction files. Set these explicitly for your data and check them against the final experimental configuration before comparing results.

The supplied waveform processing and feature routines are preserved. The release adds their missing audio column definitions, explicit configuration, a command-line wrapper, and synthetic checks. See [feature-extraction details](docs/FEATURE_EXTRACTION.md) for inputs, parameters, output columns and implementation notes.

## Reproducibility notes

- Raw participant recordings, identifying metadata, trained models and classification outputs are not included.
- Obtain MODMA through the dataset's official distribution and follow its access conditions.
- Use the unstandardized feature tables for subsequent classification. Fit feature selection, imputation and standardization on training subjects within each validation fold.
- The MATLAB script also exports a cohort-standardized table for descriptive inspection. That table is not an input for cross-subject evaluation.
- Signal-processing settings and approximations are documented in [the extraction guide](docs/FEATURE_EXTRACTION.md).

## Project files

```text
QI-LIFT/
├── signal_processing/
│   ├── extract_matlab_restingstate_channel_features.m
│   ├── AdultAverageNet128_v1.sfp
│   ├── audio_preprocessing.py
│   ├── audio_features.py
│   ├── audio_pipeline.py
│   └── audio_schema.py
├── configs/
├── examples/
├── tests/
├── extract_audio.py
└── docs/
```

## License

The source code and written documentation in this repository are provided under the [MIT License](LICENSE). Dataset files and illustration assets are not covered by that license. The supplied illustrations are used for this project page; no additional reuse rights are granted here.

---

<details>
<summary>🐟 彩蛋：这里也藏着一条大肥鱼</summary>

<p align="center">
  <img src="docs/assets/big-fish.png" alt="大肥鱼插画" width="360">
</p>

模型负责融合特征，大肥鱼负责融合好心情。

</details>
