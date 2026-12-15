import json
import tempfile
import unittest
from pathlib import Path

from yt2karaoke.song import (
    PLAYBACK_NAME,
    RECORD_NAME,
    TRANSCRIPTION_NAME,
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
            transcript=(),
        )
        self.assertEqual(song.id, "dQw4w9WgXcQ")
        self.assertEqual(song.artist, "Rick Astley")
        self.assertIsNone(song.album)
        self.assertEqual(song.year, 2009)
        self.assertEqual(song.genre, "Music")
        self.assertEqual(song.duration, 213.0)
        self.assertEqual(song.files.playback, PLAYBACK_NAME)
        self.assertEqual(song.files.transcription, TRANSCRIPTION_NAME)
        self.assertEqual(song.files.thumbnail, "cover.webp")

    def test_prefers_explicit_music_fields(self) -> None:
        info = _info()
        info["artist"] = "Astley"
        info["album"] = "Whenever You Need Somebody"
        info["release_year"] = 1987
        info["genre"] = "Pop"
        song = song_from_info(info, source_url="https://example.test/song", thumbnail=None, transcript=())
        self.assertEqual(song.artist, "Astley")
        self.assertEqual(song.album, "Whenever You Need Somebody")
        self.assertEqual(song.year, 1987)
        self.assertEqual(song.genre, "Pop")
        self.assertIsNone(song.files.thumbnail)

    def test_rejects_an_id_that_escapes_the_data_dir(self) -> None:
        info = _info()
        info["id"] = "../outside"
        with self.assertRaises(ValueError):
            song_from_info(info, source_url="https://example.test/song", thumbnail=None, transcript=())


class SkipTest(unittest.TestCase):
    def test_files_without_a_record_are_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            (directory / PLAYBACK_NAME).write_bytes(b"wav")
            (directory / TRANSCRIPTION_NAME).write_bytes(b"wav")
            (directory / "cover.webp").write_bytes(b"img")
            self.assertFalse(is_complete(directory))
            self.assertFalse(should_skip(directory, force=False))

    def test_complete_song_skips_unless_forced(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            song = song_from_info(
                _info(),
                source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                thumbnail="cover.webp",
                transcript=(),
            )
            save_song(song, directory)
            (directory / PLAYBACK_NAME).write_bytes(b"wav")
            (directory / TRANSCRIPTION_NAME).write_bytes(b"wav")
            (directory / "cover.webp").write_bytes(b"img")
            self.assertTrue(should_skip(directory, force=False))
            self.assertFalse(should_skip(directory, force=True))
            loaded = load_song(directory / RECORD_NAME)
            self.assertEqual(loaded, song)
            record = json.loads((directory / RECORD_NAME).read_text(encoding="utf-8"))
            self.assertEqual(record["files"]["playback"], PLAYBACK_NAME)
            self.assertFalse((directory / f".{RECORD_NAME}.tmp").exists())

    def test_missing_audio_is_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            song = song_from_info(
                _info(),
                source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                thumbnail="cover.webp",
                transcript=(),
            )
            save_song(song, directory)
            (directory / TRANSCRIPTION_NAME).write_bytes(b"wav")
            (directory / "cover.webp").write_bytes(b"img")
            self.assertFalse(is_complete(directory))
