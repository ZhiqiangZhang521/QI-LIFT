"""Export recording/subject features without population standardization."""
from dataclasses import asdict
from pathlib import Path
import argparse
import importlib.util
import json

import pandas as pd

from configs.pipeline_config import AudioConfig
from signal_processing.audio_pipeline import (
    extract_single_audio_file_features,
    aggregate_clip_to_subject,
)
from signal_processing.audio_schema import AUDIO_FEATURE_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Audio file or directory.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-energy-vad", action="store_true",
                        help="Explicitly allow the source's energy fallback instead of WebRTC VAD.")
    args = parser.parse_args()
    config = AudioConfig.from_json(args.config)
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    has_webrtc = importlib.util.find_spec("webrtcvad") is not None
    if not has_webrtc and not args.allow_energy_vad:
        parser.error("Install webrtcvad-wheels, or explicitly pass --allow-energy-vad.")
    if args.input.is_file():
        files = [args.input]
    else:
        files = sorted(p for p in args.input.rglob("*")
                       if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".mp3", ".m4a"})
    if not files:
        parser.error("No supported audio files found.")
    records = [extract_single_audio_file_features(path, config, enable_denoise=False)
               for path in files]
    clips = pd.DataFrame.from_records(records)
    subjects = aggregate_clip_to_subject(clips)
    mfcc = [name for name in AUDIO_FEATURE_NAMES if name.startswith("audio_mfcc")]
    assert len(mfcc) == 26
    args.output.mkdir(parents=True, exist_ok=True)
    clips.to_csv(args.output/"audio_recording_features.csv", index=False)
    subjects.to_csv(args.output/"audio_subject_features.csv", index=False)
    subjects[["subject_id", *mfcc]].to_csv(args.output/"audio_subject_mfcc_features.csv", index=False)
    settings = {"settings": asdict(config), "denoise": False,
                "vad_backend": "webrtcvad" if has_webrtc else "energy_fallback",
                "recordings": len(clips), "subjects": len(subjects),
                "population_standardization": False}
    (args.output/"extraction_settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    print(f"Exported {len(clips)} recordings and {len(subjects)} subjects to {args.output}")


if __name__ == "__main__":
    main()
