import json
import tempfile
import unittest
from pathlib import Path

from yt2karaoke.song import (
    INSTRUMENTAL_NAME,
    PLAYBACK_NAME,
    RECORD_NAME,
    SCHEMA_VERSION,
    TRANSCRIPTION_NAME,
    VOCALS_NAME,
    LyricLine,
    TimedWord,
    is_complete,
    load_song,
    save_song,
    should_skip,
    song_from_info,
)


def _info() -> dict:
    return {
        "id": "dQw4w9WgXcQ",
        "title": "Never Gonna Give You Up",
        "uploader": "Rick Astley",
        "channel": "Rick Astley",
        "album": None,
        "release_year": None,
        "upload_date": "20091025",
        "categories": ["Music"],
        "duration": 213,
        "thumbnail": "https://i.ytimg.com/vi/dQw4w9WgXcQ/maxresdefault.webp",
    }


class SongFromInfoTest(unittest.TestCase):
    def test_falls_back_when_youtube_omits_music_fields(self) -> None:
        song = song_from_info(
            _info(),
            source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            thumbnail="cover.webp",
        )
        self.assertEqual(song.schema_version, SCHEMA_VERSION)
        self.assertEqual(song.id, "dQw4w9WgXcQ")
        self.assertEqual(song.title, "Never Gonna Give You Up")
        self.assertEqual(song.artist, "Rick Astley")
        self.assertIsNone(song.album)
        self.assertEqual(song.year, 2009)
        self.assertEqual(song.genre, "Music")
        self.assertEqual(song.duration, 213.0)
        self.assertEqual(song.files.playback, PLAYBACK_NAME)
        self.assertEqual(song.files.transcription, TRANSCRIPTION_NAME)
        self.assertEqual(song.files.thumbnail, "cover.webp")

    def test_cleans_lyric_video_title_and_extracts_artist(self) -> None:
        info = {
            "id": "WHdGjadvqlM",
            "title": "Probably - YOASOBI (Lirik Lagu Terjemahan) ~ Bokura wa nankai datte kitto, sou nannen datte kitto",
            "uploader": "DeLirik",
            "channel": "DeLirik",
            "duration": 258,
        }
        song = song_from_info(info, source_url="https://example.test/song", thumbnail=None)
        self.assertEqual(song.title, "Probably")
        self.assertEqual(song.artist, "YOASOBI")

    def test_prefers_explicit_music_fields(self) -> None:
        info = _info()
        info["track"] = "Never Gonna Give You Up"
        info["artist"] = "Astley"
        info["album"] = "Whenever You Need Somebody"
        info["release_year"] = 1987
        info["genre"] = "Pop"
        song = song_from_info(info, source_url="https://example.test/song", thumbnail=None)
        self.assertEqual(song.title, "Never Gonna Give You Up")
        self.assertEqual(song.artist, "Astley")
        self.assertEqual(song.album, "Whenever You Need Somebody")
        self.assertEqual(song.year, 1987)
        self.assertEqual(song.genre, "Pop")
        self.assertIsNone(song.files.thumbnail)

    def test_rejects_an_id_that_escapes_the_data_dir(self) -> None:
        info = _info()
        info["id"] = "../outside"
        with self.assertRaises(ValueError):
            song_from_info(info, source_url="https://example.test/song", thumbnail=None)


def _finished_song():
    return song_from_info(
        _info(),
        source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        thumbnail="cover.webp",
        lines=(
            LyricLine(
                text="Never",
                start=0.0,
                end=0.4,
                words=(TimedWord("Never", 0.0, 0.4, ipa="ˈnɛvɚ"),),
                translation=(("en", "Never"),),
                section="Verse 1",
            ),
        ),
        language="en",
        language_probability=0.99,
        vocals=VOCALS_NAME,
        instrumental=INSTRUMENTAL_NAME,
        lyrics_source="lrclib",
        alignment_source="ctc",
    )


class SkipTest(unittest.TestCase):
    def test_files_without_a_record_are_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            (directory / PLAYBACK_NAME).write_bytes(b"wav")
            (directory / TRANSCRIPTION_NAME).write_bytes(b"wav")
            (directory / "cover.webp").write_bytes(b"img")
            self.assertFalse(is_complete(directory))
            self.assertFalse(should_skip(directory, force=False))

    def _write_media(self, directory: Path) -> None:
        (directory / PLAYBACK_NAME).write_bytes(b"wav")
        (directory / TRANSCRIPTION_NAME).write_bytes(b"wav")
        (directory / VOCALS_NAME).write_bytes(b"vox")
        (directory / INSTRUMENTAL_NAME).write_bytes(b"inst")
        (directory / "cover.webp").write_bytes(b"img")

    def test_complete_song_skips_unless_forced(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            song = _finished_song()
            save_song(song, directory)
            self._write_media(directory)
            self.assertTrue(should_skip(directory, force=False, translate_to="en"))
            self.assertFalse(should_skip(directory, force=True, translate_to="en"))
            loaded = load_song(directory / RECORD_NAME)
            self.assertEqual(loaded, song)
            self.assertEqual(loaded.language, "en")
            self.assertEqual(loaded.lyrics_source, "lrclib")
            self.assertEqual(loaded.alignment_source, "ctc")
            self.assertEqual(dict(loaded.lines[0].translation), {"en": "Never"})
            record = json.loads((directory / RECORD_NAME).read_text(encoding="utf-8"))
            self.assertEqual(record["schema_version"], SCHEMA_VERSION)
            self.assertEqual(record["files"]["vocals"], VOCALS_NAME)
            self.assertFalse((directory / f".{RECORD_NAME}.tmp").exists())

    def test_missing_stems_or_translation_are_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            song = _finished_song()
            save_song(song, directory)
            self._write_media(directory)
            (directory / VOCALS_NAME).unlink()
            self.assertFalse(is_complete(directory, translate_to="en"))
            (directory / VOCALS_NAME).write_bytes(b"vox")
            self.assertFalse(should_skip(directory, force=False, translate_to="fr"))

    def test_missing_audio_is_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            song = song_from_info(
                _info(),
                source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                thumbnail="cover.webp",
            )
            save_song(song, directory)
            (directory / TRANSCRIPTION_NAME).write_bytes(b"wav")
            (directory / "cover.webp").write_bytes(b"img")
            self.assertFalse(is_complete(directory))
