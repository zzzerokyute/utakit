import unittest
from dataclasses import dataclass

import torch

from yt2karaoke.align import _prepare_line_words, align_emissions, align_lines_fallback
from yt2karaoke.lyrics import LyricDraft
from yt2karaoke.song import TimedWord


@dataclass
class _Span:
    start: int
    end: int


class AlignTest(unittest.TestCase):
    def test_align_emissions_windowed_and_full_track(self) -> None:
        drafts = (
            LyricDraft(text="一人で", section="Verse 1", start=1.0, end=2.0),
            LyricDraft(text="朝に", section="Verse 1", start=2.0, end=3.0),
        )
        prepared = _prepare_line_words(drafts, "ja")
        emission = torch.zeros((1, 100, 10))
        tokenizer = lambda words: [[1] * len(w) for w in words]

        def fake_aligner(em_slice, tokens):
            # Return sequential frame spans inside the slice
            out = []
            cur = 2
            for tok in tokens:
                out.append([_Span(cur, cur + len(tok))])
                cur += len(tok) + 1
            return out

        lines = align_emissions(
            drafts, prepared, emission, tokenizer, fake_aligner, audio_duration=4.0, use_windows=True
        )
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0].romanized, "Hitori de")
        self.assertEqual(lines[0].section, "Verse 1")
        self.assertGreaterEqual(lines[0].start, 0.5)
        self.assertLessEqual(lines[0].end, lines[1].start + 1e-6)

    def test_align_emissions_full_track_without_draft_timestamps(self) -> None:
        drafts = (
            LyricDraft(text="一人で", section="Verse 1"),
            LyricDraft(text="朝に", section="Verse 1"),
        )
        prepared = _prepare_line_words(drafts, "ja")
        emission = torch.zeros((1, 200, 10))
        tokenizer = lambda words: [[1] * len(w) for w in words]

        def fake_aligner(em_slice, tokens):
            out = []
            cur = 10
            for tok in tokens:
                out.append([_Span(cur, cur + 5)])
                cur += 10
            return out

        lines = align_emissions(drafts, prepared, emission, tokenizer, fake_aligner, audio_duration=10.0)
        self.assertEqual(len(lines), 2)
        self.assertAlmostEqual(lines[0].words[0].start, 0.5, places=2)
        self.assertLess(lines[0].end, lines[1].start)

    def test_align_lines_fallback_interpolates_missing_bridge(self) -> None:
        drafts = (
            LyricDraft(text="さよならだ", section="Intro"),
            LyricDraft(text="戻れないから", section="Bridge"),
            LyricDraft(text="少し冷えた朝だ", section="Outro"),
        )
        asr = (
            TimedWord("さよならだ", 5.0, 7.0),
            TimedWord("少し冷えた朝だ", 20.0, 23.0),
        )
        lines = align_lines_fallback(drafts, asr, "ja", duration=25.0)
        self.assertEqual(len(lines), 3)
        self.assertGreaterEqual(lines[1].start, 7.0)
        self.assertLessEqual(lines[1].end, 20.0)
        self.assertEqual(lines[1].section, "Bridge")
