import json
import unittest
from unittest.mock import patch

from utakit.lyrics import (
    detect_language_from_text,
    fetch_lrclib_lyrics,
    fetch_syncedlyrics,
    parse_lyrics_text,
    segment_asr_words,
)
from utakit.song import TimedWord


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

    def test_fetch_lrclib_prefers_native_script_and_skips_romaji_when_ja(self) -> None:
        romaji_entry = {
            "duration": 257,
            "syncedLyrics": "[00:02.17] Namida nagasu koto sura nai mama\n[00:07.20] Sugoshita hibi",
        }
        ja_entry = {
            "duration": 259,
            "syncedLyrics": "[00:02.40] 涙流すことすら無いまま\n[00:07.60] 過ごした⽇々の痕⼀つも残さずに",
        }
        with patch("utakit.lyrics._lrclib_get_json", side_effect=[romaji_entry, [romaji_entry, ja_entry]]):
            drafts = fetch_lrclib_lyrics("Probably", "YOASOBI", 258.0, expected_language="ja")
        self.assertIsNotNone(drafts)
        assert drafts is not None
        self.assertEqual(drafts[0].text, "涙流すことすら無いまま")
        # NFKC normalized Kangxi radicals (⽇ -> 日, ⼀ -> 一)
        self.assertEqual(drafts[1].text, "過ごした日々の痕一つも残さずに")

        with patch("utakit.lyrics._lrclib_get_json", side_effect=[romaji_entry, [romaji_entry]]):
            self.assertIsNone(fetch_lrclib_lyrics("Probably", "YOASOBI", 258.0, expected_language="ja"))

    def test_fetch_lrclib_handles_network_error(self) -> None:
        with patch("utakit.lyrics._lrclib_get_json", side_effect=TimeoutError("timed out")):
            self.assertIsNone(fetch_lrclib_lyrics("Probably", "YOASOBI"))

    def test_segment_asr_words_caps_cjk_length_and_splits_punctuation(self) -> None:
        chars = "白いドレス着て透ける肌を浸すべきなんだの。"
        words = tuple(TimedWord(ch, i * 0.2, (i + 1) * 0.2) for i, ch in enumerate(chars))
        drafts = segment_asr_words(words, "ja")
        self.assertGreaterEqual(len(drafts), 2)
        for d in drafts:
            self.assertLessEqual(len(d.text), 19)

    def test_fetch_syncedlyrics_strips_credits_and_verifies_script(self) -> None:
        lrc = "[00:01.00] 作詞：Sucrette\n[00:10.00] 白いドレス着て\n[00:14.00] 透ける肌\n"
        with patch("syncedlyrics.search", return_value=lrc):
            drafts = fetch_syncedlyrics("Momo", "Sucrette", expected_language="ja")
        self.assertIsNotNone(drafts)
        assert drafts is not None
        self.assertEqual([d.text for d in drafts], ["白いドレス着て", "透ける肌"])

        with patch("syncedlyrics.search", return_value="[00:10.00] Shiroi doresu"):
            self.assertIsNone(fetch_syncedlyrics("Momo", "Sucrette", expected_language="ja"))
