"""Explicit audio settings; no cohort labels or fitted statistics."""
from dataclasses import dataclass, fields
import json
from pathlib import Path


@dataclass(frozen=True)
class AudioConfig:
    target_sr: int
    vad_frame_ms: int
    vad_aggressiveness: int
    min_pause_seconds: float
    low_energy_percentile: float
    n_jobs: int = 1

    def __post_init__(self):
        if self.target_sr not in (8000, 16000, 32000, 48000):
            raise ValueError("WebRTC VAD requires 8000, 16000, 32000 or 48000 Hz.")
        if self.vad_frame_ms not in (10, 20, 30):
            raise ValueError("VAD frame length must be 10, 20 or 30 ms.")
        if self.vad_aggressiveness not in (0, 1, 2, 3):
            raise ValueError("VAD aggressiveness must be 0, 1, 2 or 3.")
        if self.min_pause_seconds < 0 or not 0 <= self.low_energy_percentile <= 100:
            raise ValueError("Invalid pause duration or low-energy percentile.")
        if self.n_jobs != 1:
            raise ValueError("The release CLI currently processes recordings sequentially.")

    @classmethod
    def from_json(cls, path):
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown audio settings: {sorted(unknown)}")
        return cls(**values)
