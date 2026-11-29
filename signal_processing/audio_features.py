"""Audio feature extraction (rhythm + voiced-segment acoustics)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import librosa
import numpy as np

from .audio_schema import AUDIO_FEATURE_NAMES


def _safe_stats(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "range": float("nan"),
            "iqr": float("nan"),
        }
    q75, q25 = np.percentile(x, [75, 25])
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "median": float(np.median(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "range": float(np.max(x) - np.min(x)),
        "iqr": float(q75 - q25),
    }


def _segments_duration_stats(segments: List[Tuple[int, int, float]]) -> Dict[str, float]:
    if not segments:
        return {"count": 0.0, "mean": 0.0, "std": 0.0, "max": 0.0, "total": 0.0}

    durations = np.array([d for _, _, d in segments], dtype=np.float64)
    return {
        "count": float(len(durations)),
        "mean": float(np.mean(durations)),
        "std": float(np.std(durations)),
        "max": float(np.max(durations)),
        "total": float(np.sum(durations)),
    }


def _voice_quality_with_parselmouth(y_voiced: np.ndarray, sr: int) -> Dict[str, float]:
    try:
        import parselmouth
        from parselmouth.praat import call

        snd = parselmouth.Sound(y_voiced, sampling_frequency=sr)
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)

        jitter_local = float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        shimmer_local = float(
            call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        )

        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr_values = harmonicity.values.flatten()
        hnr_values = hnr_values[np.isfinite(hnr_values)]

        return {
            "audio_jitter_local": jitter_local,
            "audio_shimmer_local": shimmer_local,
            "audio_hnr_mean": float(np.mean(hnr_values)) if hnr_values.size else float("nan"),
            "audio_hnr_std": float(np.std(hnr_values)) if hnr_values.size else float("nan"),
        }
    except Exception:
        return {
            "audio_jitter_local": float("nan"),
            "audio_shimmer_local": float("nan"),
            "audio_hnr_mean": float("nan"),
            "audio_hnr_std": float("nan"),
        }


def _spectral_flux(y: np.ndarray, n_fft: int = 1024, hop_length: int = 256) -> np.ndarray:
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    if stft.shape[1] < 2:
        return np.array([], dtype=np.float64)
    diff = np.diff(stft, axis=1)
    return np.sqrt(np.sum(diff * diff, axis=0))


def extract_audio_features(
    y: np.ndarray,
    sr: int,
    voiced_mask: np.ndarray,
    silence_segments: List[Tuple[int, int, float]],
    voiced_segments: List[Tuple[int, int, float]],
    min_pause_seconds: float,
    low_energy_percentile: float,
) -> Dict[str, float]:
    """Extract subject-level audio features from one recording using dual-path logic."""
    total_duration = len(y) / sr

    pause_segments = [seg for seg in silence_segments if seg[2] >= min_pause_seconds]
    pause_stats = _segments_duration_stats(pause_segments)
    voiced_stats = _segments_duration_stats(voiced_segments)

    voiced_duration = voiced_stats["total"]
    silence_duration = max(total_duration - voiced_duration, 0.0)

    out: Dict[str, float] = {
        "audio_total_duration": float(total_duration),
        "audio_voiced_duration": float(voiced_duration),
        "audio_silence_duration": float(silence_duration),
        "audio_pause_ratio": float(silence_duration / (total_duration + 1e-12)),
        "audio_voiced_ratio": float(voiced_duration / (total_duration + 1e-12)),
        "audio_pause_count_per_min": float(pause_stats["count"] / (total_duration / 60.0 + 1e-12)),
        "audio_mean_pause_duration": float(pause_stats["mean"]),
        "audio_std_pause_duration": float(pause_stats["std"]),
        "audio_max_pause_duration": float(pause_stats["max"]),
        "audio_voiced_segment_count_per_min": float(
            voiced_stats["count"] / (total_duration / 60.0 + 1e-12)
        ),
        "audio_mean_voiced_segment_duration": float(voiced_stats["mean"]),
    }

    frame_rms_full = librosa.feature.rms(y=y, frame_length=1024, hop_length=256).flatten()
    if frame_rms_full.size:
        thr = np.percentile(frame_rms_full, low_energy_percentile)
        out["audio_low_energy_ratio"] = float(np.mean(frame_rms_full <= thr))
    else:
        out["audio_low_energy_ratio"] = float("nan")

    y_voiced = y[voiced_mask]
    if y_voiced.size < 1024:
        for name in AUDIO_FEATURE_NAMES:
            out.setdefault(name, float("nan"))
        return out

    f0, _, voiced_prob = librosa.pyin(
        y_voiced,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=1024,
        hop_length=256,
    )
    f0_valid = f0[np.isfinite(f0)]
    f0_stats = _safe_stats(f0_valid)

    if f0_valid.size >= 2:
        slope_abs_mean = float(np.mean(np.abs(np.diff(f0_valid))))
    else:
        slope_abs_mean = float("nan")

    out.update(
        {
            "audio_f0_mean": f0_stats["mean"],
            "audio_f0_std": f0_stats["std"],
            "audio_f0_median": f0_stats["median"],
            "audio_f0_min": f0_stats["min"],
            "audio_f0_max": f0_stats["max"],
            "audio_f0_range": f0_stats["range"],
            "audio_f0_iqr": f0_stats["iqr"],
            "audio_f0_slope_abs_mean": slope_abs_mean,
            "audio_voicing_probability_mean": float(np.nanmean(voiced_prob))
            if voiced_prob is not None
            else float("nan"),
        }
    )

    out.update(_voice_quality_with_parselmouth(y_voiced, sr))

    rms_voiced = librosa.feature.rms(y=y_voiced, frame_length=1024, hop_length=256).flatten()
    out["audio_rms_voiced_mean"] = float(np.mean(rms_voiced)) if rms_voiced.size else float("nan")
    out["audio_rms_voiced_std"] = float(np.std(rms_voiced)) if rms_voiced.size else float("nan")
    out["audio_rms_voiced_range"] = (
        float(np.max(rms_voiced) - np.min(rms_voiced)) if rms_voiced.size else float("nan")
    )
    intensity = 20.0 * np.log10(rms_voiced + 1e-12)
    out["audio_intensity_std"] = float(np.std(intensity)) if intensity.size else float("nan")

    mfcc = librosa.feature.mfcc(y=y_voiced, sr=sr, n_mfcc=13, n_fft=1024, hop_length=256)
    for i in range(13):
        out[f"audio_mfcc{i + 1}_mean"] = float(np.mean(mfcc[i]))
        out[f"audio_mfcc{i + 1}_std"] = float(np.std(mfcc[i]))

    centroid = librosa.feature.spectral_centroid(y=y_voiced, sr=sr, n_fft=1024, hop_length=256).flatten()
    bandwidth = librosa.feature.spectral_bandwidth(y=y_voiced, sr=sr, n_fft=1024, hop_length=256).flatten()
    rolloff = librosa.feature.spectral_rolloff(y=y_voiced, sr=sr, n_fft=1024, hop_length=256).flatten()
    zcr = librosa.feature.zero_crossing_rate(y_voiced, frame_length=1024, hop_length=256).flatten()
    flatness = librosa.feature.spectral_flatness(y=y_voiced, n_fft=1024, hop_length=256).flatten()
    flux = _spectral_flux(y_voiced, n_fft=1024, hop_length=256)

    out.update(
        {
            "audio_spectral_centroid_mean": float(np.mean(centroid)),
            "audio_spectral_centroid_std": float(np.std(centroid)),
            "audio_spectral_bandwidth_mean": float(np.mean(bandwidth)),
            "audio_spectral_bandwidth_std": float(np.std(bandwidth)),
            "audio_spectral_rolloff_mean": float(np.mean(rolloff)),
            "audio_spectral_rolloff_std": float(np.std(rolloff)),
            "audio_spectral_flux_mean": float(np.mean(flux)) if flux.size else float("nan"),
            "audio_spectral_flux_std": float(np.std(flux)) if flux.size else float("nan"),
            "audio_zcr_mean": float(np.mean(zcr)),
            "audio_zcr_std": float(np.std(zcr)),
            "audio_spectral_flatness_mean": float(np.mean(flatness)),
            "audio_spectral_flatness_std": float(np.std(flatness)),
        }
    )

    for name in AUDIO_FEATURE_NAMES:
        out.setdefault(name, float("nan"))
    return out

