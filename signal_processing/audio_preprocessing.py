"""Audio preprocessing and VAD utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np


def infer_subject_id(file_path: Path) -> str:
    """Infer subject id from filename by keeping the leading numeric token."""
    # Prefer directory name (dataset layout: Audio/<subject_id>/<clip>.wav).
    parent_name = file_path.parent.name
    parent_match = re.match(r"(\d{4,})", parent_name)
    if parent_match:
        return parent_match.group(1)

    stem = file_path.stem
    stem_match = re.match(r"(\d{4,})", stem)
    return stem_match.group(1) if stem_match else stem.replace(" ", "_")


def load_audio_mono(file_path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
    """Read audio, convert to mono and resample to target_sr."""
    y, sr = librosa.load(path=str(file_path), sr=target_sr, mono=True)
    return y.astype(np.float64), target_sr


def normalize_amplitude(y: np.ndarray) -> np.ndarray:
    """Peak normalization to [-1, 1]."""
    peak = np.max(np.abs(y)) + 1e-12
    return y / peak


def optional_denoise(y: np.ndarray, sr: int, enable: bool = False) -> np.ndarray:
    """Optional lightweight noise reduction."""
    if not enable:
        return y
    try:
        import noisereduce as nr

        return nr.reduce_noise(y=y, sr=sr, stationary=True)
    except Exception:
        return y


def _frames_to_sample_mask(
    frame_flags: List[bool],
    frame_len: int,
    signal_len: int,
) -> np.ndarray:
    mask = np.zeros(signal_len, dtype=bool)
    start = 0
    for flag in frame_flags:
        end = min(start + frame_len, signal_len)
        if flag:
            mask[start:end] = True
        start += frame_len
        if start >= signal_len:
            break
    return mask


def _boolean_mask_to_segments(mask: np.ndarray, sr: int, is_voiced: bool) -> List[Tuple[int, int, float]]:
    segments: List[Tuple[int, int, float]] = []
    in_seg = False
    seg_start = 0

    for i, flag in enumerate(mask):
        if flag == is_voiced and not in_seg:
            in_seg = True
            seg_start = i
        elif flag != is_voiced and in_seg:
            in_seg = False
            duration = (i - seg_start) / sr
            segments.append((seg_start, i, duration))

    if in_seg:
        duration = (len(mask) - seg_start) / sr
        segments.append((seg_start, len(mask), duration))

    return segments


def run_vad(
    y: np.ndarray,
    sr: int,
    frame_ms: int,
    aggressiveness: int,
) -> Dict[str, object]:
    """Run WebRTC VAD and keep full-timeline voiced/silence segmentation."""
    try:
        import webrtcvad
    except ImportError:
        webrtcvad = None

    frame_len = int(sr * frame_ms / 1000)
    if frame_len <= 0:
        raise ValueError("frame_len must be positive")

    if webrtcvad is not None:
        vad = webrtcvad.Vad(aggressiveness)
        y16 = np.clip(y, -1.0, 1.0)
        y16 = (y16 * 32767.0).astype(np.int16)

        flags: List[bool] = []
        for start in range(0, len(y16), frame_len):
            frame = y16[start : start + frame_len]
            if len(frame) < frame_len:
                frame = np.pad(frame, (0, frame_len - len(frame)), mode="constant")
            flags.append(vad.is_speech(frame.tobytes(), sr))
        signal_len = len(y16)
    else:
        # Fallback VAD based on frame energy when webrtcvad is unavailable.
        flags = []
        eps = 1e-12
        frame_rms: List[float] = []
        for start in range(0, len(y), frame_len):
            frame = y[start : start + frame_len]
            if len(frame) == 0:
                continue
            frame_rms.append(float(np.sqrt(np.mean(frame * frame)) + eps))
        if not frame_rms:
            frame_rms = [0.0]
        thr = float(np.percentile(frame_rms, 35))
        for value in frame_rms:
            flags.append(value > thr)
        signal_len = len(y)

    voiced_mask = _frames_to_sample_mask(flags, frame_len, signal_len)
    silence_mask = ~voiced_mask

    voiced_segments = _boolean_mask_to_segments(voiced_mask, sr, is_voiced=True)
    silence_segments = _boolean_mask_to_segments(silence_mask, sr, is_voiced=True)

    return {
        "voiced_mask": voiced_mask,
        "silence_mask": silence_mask,
        "voiced_segments": voiced_segments,
        "silence_segments": silence_segments,
    }

