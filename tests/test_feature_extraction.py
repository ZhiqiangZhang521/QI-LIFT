"""Signal checks for the feature-only public release."""
import unittest

import librosa
import numpy as np
import pandas as pd

from configs.pipeline_config import AudioConfig
from signal_processing.audio_features import extract_audio_features
from signal_processing.audio_pipeline import aggregate_clip_to_subject
from signal_processing.audio_preprocessing import run_vad
from signal_processing.audio_schema import AUDIO_FEATURE_NAMES


class FeatureExtractionTests(unittest.TestCase):
    def test_mfcc_matches_direct_librosa_computation(self):
        sr = 16000
        t = np.arange(sr*2)/sr
        y = .4*np.sin(2*np.pi*180*t) + .1*np.sin(2*np.pi*360*t)
        values = extract_audio_features(
            y, sr, np.ones(len(y), dtype=bool), [], [(0,len(y),2.)], .2, 10.)
        mfcc = librosa.feature.mfcc(y=y,sr=sr,n_mfcc=13,n_fft=1024,hop_length=256)
        self.assertEqual(set(values), set(AUDIO_FEATURE_NAMES))
        self.assertEqual(len(values), 67)
        for i in range(13):
            self.assertAlmostEqual(values[f"audio_mfcc{i+1}_mean"],float(mfcc[i].mean()),places=10)
            self.assertAlmostEqual(values[f"audio_mfcc{i+1}_std"],float(mfcc[i].std()),places=10)

    def test_insufficient_voiced_audio_yields_missing_mfcc(self):
        y = np.zeros(16000)
        values = extract_audio_features(y,16000,np.zeros(len(y),dtype=bool),[(0,len(y),1.)],[],.2,10.)
        self.assertEqual(set(values),set(AUDIO_FEATURE_NAMES))
        self.assertTrue(all(np.isnan(values[f"audio_mfcc{i}_mean"]) for i in range(1,14)))

    def test_recordings_are_averaged_within_participant(self):
        records=[]
        for subject,value in [("10001",1.),("10001",3.),("10002",8.)]:
            records.append({"subject_id":subject,**{name:value for name in AUDIO_FEATURE_NAMES}})
        values=aggregate_clip_to_subject(pd.DataFrame(records)).set_index("subject_id")
        self.assertEqual(values.loc["10001","audio_mfcc1_mean"],2.)
        self.assertEqual(values.loc["10002","audio_mfcc1_mean"],8.)

    def test_vad_preserves_timeline_length(self):
        y=np.zeros(16001)
        output=run_vad(y,16000,30,2)
        self.assertEqual(output["voiced_mask"].shape,y.shape)
        np.testing.assert_array_equal(output["silence_mask"],~output["voiced_mask"])

    def test_invalid_vad_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            AudioConfig(22050,30,2,.2,10.)


if __name__ == "__main__":
    unittest.main()
