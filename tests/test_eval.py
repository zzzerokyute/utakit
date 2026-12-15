import array
import tempfile
import unittest
import wave
from pathlib import Path

from yt2karaoke.eval import (
    count_timestamp_anomalies,
    evaluate_song,
    find_uncovered_vocal_gaps,
    max_repeated_ngram,
)
from yt2karaoke.song import (
    INSTRUMENTAL_NAME,
    PLAYBACK_NAME,
    TRANSCRIPTION_NAME,
    VOCALS_NAME,
    LyricLine,
    TimedWord,
    save_song,
    song_from_info,
)


def _write_wav(path: Path, seconds: float, active_ranges: list[tuple[float, float]]) -> None:
    sr = 16000
    n = int(seconds * sr)
    samples = array.array("h", [0] * n)
    for start, end in active_ranges:
        i0 = max(0, int(start * sr))
        i1 = min(n, int(end * sr))
        for i in range(i0, i1):
            samples[i] = 8000 if i % 2 == 0 else -8000
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(samples.tobytes())


class EvalTest(unittest.TestCase):
    def test_timestamp_anomalies_and_ngram_repeat(self) -> None:
        words = [
            ("a", 0.0, 0.5),
            ("b", 0.5, 0.5),  # zero dur
            ("一", 0.52, 0.7),  # cross-pause anomaly (gap_before < 0.1, gap_after >= 1.5)
            ("人", 3.0, 3.5),
            ("x", 3.4, 3.6),  # non-monotonic
        ]
        zero_dur, non_mono, cross_pause = count_timestamp_anomalies(words)
        self.assertEqual(zero_dur, 1)
        self.assertEqual(non_mono, 1)
        self.assertEqual(cross_pause, 1)
        self.assertEqual(max_repeated_ngram("many years ago many years ago many years ago", n=3), 3)

    def test_find_uncovered_vocal_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            wav_path = Path(raw) / "audio.16k.wav"
            _write_wav(wav_path, 10.0, [(4.0, 8.0)])
            sec, gaps = find_uncovered_vocal_gaps(wav_path, [(0.5, 1.5), (8.5, 9.5)])
            self.assertGreaterEqual(sec, 3.0)
            self.assertEqual(len(gaps), 1)
            self.assertAlmostEqual(gaps[0].start, 1.5, places=1)
            self.assertAlmostEqual(gaps[0].end, 8.5, places=1)

    def test_evaluate_song_against_reference(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            song_dir = root / "song"
            ref_dir = root / "ref"
            song_dir.mkdir()
            ref_dir.mkdir()
            (ref_dir / "lyrics.txt").write_text("[Verse 1]\nHello world\n", encoding="utf-8")
            (ref_dir / "romanized.txt").write_text("[Verse 1]\nHello world\n", encoding="utf-8")
            (ref_dir / "en.txt").write_text("[Verse 1]\nHello world\n", encoding="utf-8")

            _write_wav(song_dir / TRANSCRIPTION_NAME, 3.0, [(0.0, 2.0)])
            (song_dir / PLAYBACK_NAME).write_bytes(b"p")
            (song_dir / VOCALS_NAME).write_bytes(b"v")
            (song_dir / INSTRUMENTAL_NAME).write_bytes(b"i")

            song = song_from_info(
                {"id": "abc", "title": "Test"},
                source_url="https://example.test",
                thumbnail=None,
                lines=(
                    LyricLine(
                        text="Hello world",
                        start=0.0,
                        end=1.8,
                        words=(
                            TimedWord("Hello", 0.0, 0.8, ipa="həloʊ"),
                            TimedWord("world", 0.9, 1.8, ipa="wɜrld"),
                        ),
                        translation=(("en", "Hello world"),),
                    ),
                ),
                language="en",
                language_probability=0.99,
                vocals=VOCALS_NAME,
                instrumental=INSTRUMENTAL_NAME,
            )
            save_song(song, song_dir)
            report = evaluate_song(song_dir, ref_dir)
            self.assertEqual(report.lyric_similarity, 1.0)
            self.assertEqual(report.uncovered_vocal_seconds, 0.0)
            self.assertEqual(report.zero_duration_count, 0)
            self.assertEqual(report.translation_similarity, 1.0)
            self.assertEqual(report.max_ngram_repeat, 0)
