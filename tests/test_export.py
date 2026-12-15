import tempfile
import unittest
from pathlib import Path

from yt2karaoke.export import export_ass, export_lrc, export_vtt, write_exports
from yt2karaoke.song import LyricLine, TimedWord, song_from_info


def _sample_song():
    return song_from_info(
        {"id": "WHdGjadvqlM", "title": "Probably", "artist": "YOASOBI"},
        source_url="https://example.test/song",
        thumbnail=None,
        language="ja",
        lines=(
            LyricLine(
                section="Verse 1",
                text="一人で迎えた朝に",
                romanized="Hitori de mukaeta asa ni",
                start=26.31,
                end=28.05,
                translation=(("en", "In the morning I welcomed alone"),),
                words=(
                    TimedWord("一人", 26.31, 26.70, romanized="hitori"),
                    TimedWord("で", 26.70, 26.90, romanized="de"),
                    TimedWord("迎えた", 26.90, 27.45, romanized="mukaeta"),
                    TimedWord("朝", 27.45, 27.80, romanized="asa"),
                    TimedWord("に", 27.80, 28.05, romanized="ni"),
                ),
            ),
        ),
    )


class ExportTest(unittest.TestCase):
    def test_export_lrc_includes_word_timestamps_and_tracks(self) -> None:
        lrc = export_lrc(_sample_song(), translation_lang="en")
        self.assertIn("[ti:Probably]", lrc)
        self.assertIn("[ar:YOASOBI]", lrc)
        self.assertIn("[00:26.31]<00:26.31>一人<00:26.70>で", lrc)
        self.assertIn("[00:26.31]Hitori de mukaeta asa ni", lrc)
        self.assertIn("[00:26.31]In the morning I welcomed alone", lrc)

    def test_export_ass_has_karaoke_k_tags_and_styles(self) -> None:
        ass = export_ass(_sample_song(), translation_lang="en")
        self.assertIn("Style: Original,", ass)
        self.assertIn("Style: Romanized,", ass)
        self.assertIn("Style: Translation,", ass)
        self.assertIn("{\\k39}一人{\\k20}で{\\k55}迎えた{\\k35}朝{\\k25}に", ass)

    def test_export_vtt_and_write_exports(self) -> None:
        song = _sample_song()
        vtt = export_vtt(song, translation_lang="en")
        self.assertTrue(vtt.startswith("WEBVTT\n"))
        self.assertIn("00:00:26.310 --> 00:00:28.050", vtt)
        with tempfile.TemporaryDirectory() as raw:
            paths = write_exports(song, Path(raw), ("lrc", "ass", "vtt"), translation_lang="en")
            self.assertEqual([p.name for p in paths], ["lyrics.lrc", "lyrics.ass", "lyrics.vtt"])
            self.assertTrue(all(p.is_file() for p in paths))

    def test_exports_suppress_duplicate_romanized_and_translation(self) -> None:
        dup_song = song_from_info(
            {"id": "abc", "title": "Test", "artist": "Artist"},
            source_url="https://example.test",
            thumbnail=None,
            language="en",
            lines=(
                LyricLine(
                    text="Hello world",
                    romanized="Hello world",
                    start=0.0,
                    end=1.0,
                    translation=(("en", "Hello world"),),
                    words=(TimedWord("Hello", 0.0, 0.5), TimedWord("world", 0.5, 1.0)),
                ),
            ),
        )
        self.assertEqual(export_lrc(dup_song, translation_lang="en").count("Hello world"), 0)  # word-tagged only
        self.assertEqual(export_ass(dup_song, translation_lang="en").count("Dialogue:"), 1)
        self.assertEqual(export_vtt(dup_song, translation_lang="en").count("Hello world"), 1)
