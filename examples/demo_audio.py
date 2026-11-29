"""Run feature extraction on a synthetic waveform without participant data."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/demo_audio"
    input_dir = output / "input/10001"
    input_dir.mkdir(parents=True, exist_ok=True)
    sr = 16000
    t = np.arange(3*sr)/sr
    rng = np.random.default_rng(42)
    voiced = sum(np.sin(2*np.pi*150*k*t)/k for k in range(1, 8))
    amplitude = .25*(1+.25*np.sin(2*np.pi*3*t))
    waveform = np.clip(amplitude*voiced + .001*rng.standard_normal(len(t)), -.95, .95)
    waveform[:sr//3] = 0
    waveform[-sr//3:] = 0
    sf.write(input_dir/"synthetic.wav", waveform, sr, subtype="PCM_16")
    subprocess.run([
        sys.executable, str(root/"extract_audio.py"),
        "--input", str(output/"input"),
        "--config", str(root/"configs/audio.example.json"),
        "--output", str(output/"features"),
    ], check=True)
    print("Synthetic demo complete. No participant data were used.")


if __name__ == "__main__":
    main()
