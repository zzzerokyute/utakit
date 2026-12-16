import unittest

from utakit.romanize import (
    align_text_for_ctc,
    format_line_romanized,
    hangul_to_romaji,
    kata_to_ipa,
    kata_to_romaji,
    tokenize_and_romanize_line,
)
from utakit.song import TimedWord


class RomanizeTest(unittest.TestCase):
    def test_japanese_tabun_contextual_readings(self) -> None:
        line1 = "一人で迎えた朝に日々を過ごした言葉は違うな"
        tokens = tokenize_and_romanize_line(line1, "ja")
        roms = [rom for _, rom, _ in tokens if rom]
        self.assertEqual(
            roms,
            ["hitori", "de", "mukaeta", "asa", "ni", "hibi", "o", "sugoshita", "kotoba", "wa", "chigau", "na"],
        )

        line2 = "戻れないことなんてさ仕方がないよきっと"
        tokens2 = tokenize_and_romanize_line(line2, "ja")
        roms2 = [rom for _, rom, _ in tokens2 if rom]
        self.assertIn("modorenai", roms2)
        self.assertIn("shikata", roms2)
        self.assertIn("kitto", roms2)

    def test_katakana_to_romaji_and_ipa(self) -> None:
        self.assertEqual(kata_to_romaji("ヒトリ"), "hitori")
        self.assertEqual(kata_to_romaji("ストーリー"), "sutoorii")
        self.assertEqual(kata_to_romaji("キット"), "kitto")
        self.assertEqual(kata_to_ipa("ヒトリ"), "çitoɾi")

    def test_korean_hangul_romaji(self) -> None:
        self.assertEqual(hangul_to_romaji("사랑해"), "saranghae")
        tokens = tokenize_and_romanize_line("안녕 세상", "ko")
        self.assertEqual([t[1] for t in tokens], ["annyeong", "sesang"])

    def test_chinese_pinyin(self) -> None:
        tokens = tokenize_and_romanize_line("你好", "zh")
        self.assertEqual([t[1] for t in tokens], ["ni", "hao"])

    def test_english_and_ctc_text(self) -> None:
        tokens = tokenize_and_romanize_line("Never gonna give", "en")
        self.assertEqual([t[0] for t in tokens], ["Never", "gonna", "give"])
        self.assertIsNone(tokens[0][1])
        self.assertEqual(align_text_for_ctc(TimedWord("一人", 0.0, 0.5, romanized="hitori"), "ja"), "hitori")
        self.assertEqual(align_text_for_ctc(TimedWord("Don't!", 0.0, 0.5), "en"), "don't")

    def test_format_line_romanized_capitalizes_and_suppresses_duplicates(self) -> None:
        words = (
            TimedWord("一人", 0.0, 0.3, romanized="hitori"),
            TimedWord("で", 0.3, 0.5, romanized="de"),
        )
        self.assertEqual(format_line_romanized(words, original_text="一人で"), "Hitori de")
        self.assertIsNone(format_line_romanized(words, original_text="Hitori de"))

    def test_mixed_japanese_french_and_per_line_script_detection(self) -> None:
        mixed = tokenize_and_romanize_line("Bonjour café 恋をしよう", "ja")
        roms = [rom for _, rom, _ in mixed if rom]
        self.assertIn("bonjour", roms)
        self.assertIn("café", roms)
        self.assertIn("koi", roms)

        # Japanese line inside an English/French song still gets Hepburn romaji + IPA
        ja_in_en = tokenize_and_romanize_line("君に会いたい", "en")
        self.assertTrue(any(rom == "kimi" for _, rom, _ in ja_in_en))
        self.assertTrue(any(ipa is not None for _, _, ipa in ja_in_en))
