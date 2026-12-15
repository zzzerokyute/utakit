import json
import unittest
from unittest.mock import patch

from yt2karaoke.lyrics import (
    detect_language_from_text,
    fetch_lrclib_lyrics,
    parse_lyrics_text,
    segment_asr_words,
)
from yt2karaoke.song import TimedWord


class LyricsTest(unittest.TestCase):
    def test_parse_plain_lyrics_with_sections_and_banner(self) -> None:
        raw = """[YOASOBI「たぶん」歌詞]

[Intro]
涙流すことすら無いまま
さよならだ

[Verse 1]
一人で迎えた朝に
"""
        drafts = parse_lyrics_text(raw)
        self.assertEqual(len(drafts), 3)
        self.assertEqual(drafts[0].section, "Intro")
        self.assertEqual(drafts[0].text, "涙流すことすら無いまま")
        self.assertEqual(drafts[2].section, "Verse 1")
        self.assertIsNone(drafts[0].start)

    def test_parse_synced_lrc_lyrics(self) -> None:
        raw = """[ti:Probably]
[00:05.50] 涙流すことすら無いまま
[00:18.70] さよならだ
"""
        drafts = parse_lyrics_text(raw)
        self.assertEqual(len(drafts), 2)
        self.assertEqual(drafts[0].start, 5.5)
        self.assertEqual(drafts[0].end, 18.7)
        self.assertEqual(drafts[1].start, 18.7)
        self.assertIsNone(drafts[1].end)

    def test_detect_language_from_text(self) -> None:
        self.assertEqual(detect_language_from_text("一人で迎えた朝に"), "ja")
        self.assertEqual(detect_language_from_text("사랑해요"), "ko")
        self.assertEqual(detect_language_from_text("你好世界"), "zh")
        self.assertIsNone(detect_language_from_text("Never gonna give you up"))

    def test_segment_asr_words_splits_on_pause(self) -> None:
        words = (
            TimedWord("一", 26.3, 26.5),
            TimedWord("人", 26.5, 26.7),
            TimedWord("で", 26.7, 26.9),
            TimedWord("鳴", 28.1, 28.4),
            TimedWord("る", 28.4, 28.6),
        )
        drafts = segment_asr_words(words, "ja", pause_threshold=0.65)
        self.assertEqual(len(drafts), 2)
        self.assertEqual(drafts[0].text, "一人で")
        self.assertEqual(drafts[0].start, 26.3)
        self.assertEqual(drafts[0].end, 26.9)
        self.assertEqual(drafts[1].text, "鳴る")

    def test_fetch_lrclib_prefers_synced_lyrics(self) -> None:
        payload = {
            "duration": 258,
            "plainLyrics": "plain line",
            "syncedLyrics": "[00:05.50] 涙流すことすら無いまま\n[00:18.70] さよならだ",
        }
        with patch("yt2karaoke.lyrics._lrclib_get_json", return_value=payload):
            drafts = fetch_lrclib_lyrics("Probably", "YOASOBI", 258.0)
        self.assertIsNotNone(drafts)
        assert drafts is not None
        self.assertEqual(len(drafts), 2)
        self.assertEqual(drafts[0].start, 5.5)

    def test_fetch_lrclib_handles_network_error(self) -> None:
        with patch("yt2karaoke.lyrics._lrclib_get_json", side_effect=TimeoutError("timed out")):
            self.assertIsNone(fetch_lrclib_lyrics("Probably", "YOASOBI"))
