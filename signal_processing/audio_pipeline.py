"""Audio sub-agent pipeline implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

from configs.pipeline_config import AudioConfig
from .audio_features import extract_audio_features
from .audio_preprocessing import (
    infer_subject_id,
    load_audio_mono,
    normalize_amplitude,
    optional_denoise,
    run_vad,
)
from .audio_schema import AUDIO_FEATURE_NAMES


def extract_single_audio_file_features(
    file_path: Path,
    config: AudioConfig,
    enable_denoise: bool = False,
) -> Dict[str, float]:
    """Extract one recording-level audio feature vector."""
    y, sr = load_audio_mono(file_path, target_sr=config.target_sr)
    y = normalize_amplitude(y)
    y = optional_denoise(y, sr=sr, enable=enable_denoise)

    vad_info = run_vad(
        y=y,
        sr=sr,
        frame_ms=config.vad_frame_ms,
        aggressiveness=config.vad_aggressiveness,
    )

    feat = extract_audio_features(
        y=y,
        sr=sr,
        voiced_mask=vad_info["voiced_mask"],
        silence_segments=vad_info["silence_segments"],
        voiced_segments=vad_info["voiced_segments"],
        min_pause_seconds=config.min_pause_seconds,
        low_energy_percentile=config.low_energy_percentile,
    )

    feat["subject_id"] = infer_subject_id(file_path)
    feat["clip_id"] = file_path.stem
    feat["source_file"] = str(file_path)
    return feat


def _safe_extract_single_audio_file_features(
    file_path: Path,
    config: AudioConfig,
    enable_denoise: bool = False,
) -> Dict[str, object]:
    """Extract one audio file and capture unreadable-file failures."""
    try:
        return {
            "record": extract_single_audio_file_features(
                file_path,
                config,
                enable_denoise=enable_denoise,
            ),
            "error": None,
        }
    except Exception as exc:
        return {
            "record": None,
            "error": {
                "source_file": str(file_path),
                "subject_id": infer_subject_id(file_path),
                "clip_id": file_path.stem,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            },
        }


def aggregate_clip_to_subject(clip_features: pd.DataFrame) -> pd.DataFrame:
    """Aggregate recording-level features to one subject-level audio vector."""
    if clip_features.empty:
        return pd.DataFrame(columns=["subject_id"] + AUDIO_FEATURE_NAMES)

    grouped = (
        clip_features.groupby("subject_id", as_index=False)[AUDIO_FEATURE_NAMES]
        .mean(numeric_only=True)
        .reset_index(drop=True)
    )
    return grouped


def standardize_subject_features(subject_features: pd.DataFrame) -> pd.DataFrame:
    """Apply z-score normalization across subjects."""
    if subject_features.empty:
        return subject_features.copy()

    scaler = StandardScaler()
    scaled = scaler.fit_transform(subject_features[AUDIO_FEATURE_NAMES])

    out = subject_features.copy()
    out[AUDIO_FEATURE_NAMES] = scaled
    return out


def extract_audio_directory(
    audio_dir: Path,
    config: AudioConfig,
    enable_denoise: bool = False,
    file_patterns: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """End-to-end extraction for all audio files in a directory."""
    if file_patterns is None:
        file_patterns = ["*.wav", "*.mp3", "*.flac", "*.m4a"]

    files: List[Path] = []
    for pattern in file_patterns:
        files.extend(sorted(audio_dir.rglob(pattern)))

    if config.n_jobs == 1:
        results = [
            _safe_extract_single_audio_file_features(
                file_path,
                config,
                enable_denoise=enable_denoise,
            )
            for file_path in files
        ]
    else:
        results = Parallel(n_jobs=config.n_jobs)(
            delayed(_safe_extract_single_audio_file_features)(
                file_path,
                config,
                enable_denoise=enable_denoise,
            )
            for file_path in files
        )

    records = [result["record"] for result in results if result["record"] is not None]
    errors = [result["error"] for result in results if result["error"] is not None]

    clip_columns = ["subject_id", "clip_id", "source_file"] + AUDIO_FEATURE_NAMES
    clip_df = pd.DataFrame.from_records(records, columns=clip_columns) if records else pd.DataFrame(columns=clip_columns)
    failed_df = pd.DataFrame.from_records(
        errors,
        columns=["subject_id", "clip_id", "source_file", "error_type", "error_message"],
    ) if errors else pd.DataFrame(
        columns=["subject_id", "clip_id", "source_file", "error_type", "error_message"]
    )

    subject_df = aggregate_clip_to_subject(clip_df)
    subject_scaled_df = standardize_subject_features(subject_df)

    return {
        "clip_features": clip_df,
        "subject_features": subject_df,
        "subject_features_standardized": subject_scaled_df,
        "failed_files": failed_df,
    }

