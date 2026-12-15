import unittest

import numpy as np

from yt2karaoke.song import TimedWord
from yt2karaoke.transcribe import clean_timestamps, find_uncovered_vocal_spans


class TranscribePostProcessTest(unittest.TestCase):
    def test_clean_timestamps_repairs_cross_pause_drift(self) -> None:
        words = (
            TimedWord("だ", 20.33, 20.77),
            TimedWord("一", 20.77, 21.51),
            TimedWord("人", 26.31, 26.55),
        )
        cleaned = clean_timestamps(words, "ja")
        self.assertGreater(cleaned[1].start, 25.0)
        self.assertLessEqual(cleaned[1].end, cleaned[2].start)
        self.assertGreater(cleaned[1].end - cleaned[1].start, 0.1)

    def test_clean_timestamps_repairs_zero_duration_pileup(self) -> None:
        words = (
            TimedWord("戻", 190.21, 191.61),
            TimedWord("れない", 191.61, 193.01),
            TimedWord("こと", 193.01, 193.01),
            TimedWord("なん", 193.01, 193.01),
            TimedWord("て", 193.01, 193.01),
            TimedWord("さ", 193.01, 193.01),
            TimedWord("仕", 193.01, 194.15),
        )
        cleaned = clean_timestamps(words, "ja")
        for w in cleaned:
            self.assertGreater(w.end - w.start, 0.02)
        for a, b in zip(cleaned, cleaned[1:]):
            self.assertLessEqual(a.end, b.start + 1e-6)

    def test_find_uncovered_vocal_spans_detects_missing_bridge(self) -> None:
        sr = 16000
        audio = np.zeros(12 * sr, dtype=np.float32)
        audio[4 * sr : 9 * sr] = 0.2
        words = (
            TimedWord("a", 0.5, 1.5),
            TimedWord("b", 10.0, 11.0),
        )
        spans = find_uncovered_vocal_spans(audio, words, sr=sr, min_gap=3.0, rms_threshold=0.03)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 3.0, places=1)
        self.assertAlmostEqual(spans[0][1], 10.0, places=1)
