"""Song record and the `.data/<id>/` layout."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PLAYBACK_NAME = "audio.wav"
TRANSCRIPTION_NAME = "audio.16k.wav"
VOCALS_NAME = "vocals.wav"
INSTRUMENTAL_NAME = "instrumental.wav"
RECORD_NAME = "song.json"

_COVER_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


@dataclass(frozen=True)
class TimedWord:
    word: str
    start: float
    end: float
    pronunciation: str | None = None

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "start": self.start,
            "end": self.end,
            "pronunciation": self.pronunciation,
        }


@dataclass(frozen=True)
class SongFiles:
    playback: str
    transcription: str
    thumbnail: str | None
    vocals: str | None = None
    instrumental: str | None = None

    def to_dict(self) -> dict:
        return {
            "playback": self.playback,
            "transcription": self.transcription,
            "instrumental": self.instrumental,
            "thumbnail": self.thumbnail,
            "vocals": self.vocals,
        }


@dataclass(frozen=True)
class Song:
    id: str
    source_url: str
    title: str
    artist: str | None
    album: str | None
    year: int | None
    genre: str | None
    duration: float | None
    files: SongFiles
    transcript: tuple[TimedWord, ...]
    language: str | None = None
    language_probability: float | None = None
    translation: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source_url": self.source_url,
            "title": self.title,
            "artist": self.artist,
            "album": self.album,
            "year": self.year,
            "genre": self.genre,
            "duration": self.duration,
            "language": self.language,
            "language_probability": self.language_probability,
            "files": self.files.to_dict(),
            "transcript": [word.to_dict() for word in self.transcript],
            "translation": dict(self.translation),
        }


def require_id(source_id: str) -> str:
    if source_id in ("", ".", "..") or "/" in source_id or "\\" in source_id:
        raise ValueError(f"unsafe source id: {source_id!r}")
    return source_id


def song_directory(data_dir: Path, source_id: str) -> Path:
    return data_dir / require_id(source_id)


def song_from_info(
    info: dict,
    *,
    source_url: str,
    thumbnail: str | None,
    transcript: tuple[TimedWord, ...],
    language: str | None = None,
    language_probability: float | None = None,
    vocals: str | None = None,
    instrumental: str | None = None,
    translation: tuple[tuple[str, str], ...] = (),
) -> Song:
    source_id = require_id(_required_text(info.get("id"), "id"))
    title = _text(info.get("title")) or source_id
    return Song(
        id=source_id,
        source_url=source_url,
        title=title,
        artist=_first_present(info, ("artist", "uploader", "channel")),
        album=_text(info.get("album")),
        year=_year(info),
        genre=_genre(info),
        duration=_duration(info),
        files=SongFiles(
            playback=PLAYBACK_NAME,
            transcription=TRANSCRIPTION_NAME,
            thumbnail=_file_name(thumbnail) if thumbnail else None,
            vocals=_file_name(vocals) if vocals else None,
            instrumental=_file_name(instrumental) if instrumental else None,
        ),
        transcript=transcript,
        language=_language_tag(language) if language else None,
        language_probability=language_probability,
        translation=_translation(translation),
    )


def save_song(song: Song, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / RECORD_NAME
    temporary = directory / f".{RECORD_NAME}.tmp"
    temporary.write_text(json.dumps(song.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


def load_song(path: Path) -> Song:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("song record must be an object")
    files = data.get("files")
    if not isinstance(files, dict):
        raise ValueError("song files must be an object")
    raw_transcript = data.get("transcript")
    if not isinstance(raw_transcript, list):
        raise ValueError("transcript must be a list")
    thumbnail = files.get("thumbnail")
    return Song(
        id=require_id(_required_text(data.get("id"), "id")),
        source_url=_required_text(data.get("source_url"), "source_url"),
        title=_required_text(data.get("title"), "title"),
        artist=_optional_text(data.get("artist")),
        album=_optional_text(data.get("album")),
        year=_optional_int(data.get("year")),
        genre=_optional_text(data.get("genre")),
        duration=_optional_float(data.get("duration")),
        files=SongFiles(
            playback=_file_name(_required_text(files.get("playback"), "playback")),
            transcription=_file_name(_required_text(files.get("transcription"), "transcription")),
            thumbnail=_file_name(thumbnail) if thumbnail else None,
            vocals=_optional_file_name(files.get("vocals")),
            instrumental=_optional_file_name(files.get("instrumental")),
        ),
        transcript=tuple(_word(item) for item in raw_transcript),
        language=_optional_language(data.get("language")),
        language_probability=_optional_float(data.get("language_probability")),
        translation=_translation_map(data.get("translation", {})),
    )


def is_complete(
    directory: Path,
    *,
    translate_to: str | None = None,
    require_pronunciation: bool = False,
) -> bool:
    record = directory / RECORD_NAME
    if not record.is_file():
        return False
    try:
        song = load_song(record)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
        return False
    if not (directory / song.files.playback).is_file():
        return False
    if not (directory / song.files.transcription).is_file():
        return False
    if song.files.thumbnail and not (directory / song.files.thumbnail).is_file():
        return False
    if not song.language:
        return False
    if not song.files.vocals or not (directory / song.files.vocals).is_file():
        return False
    if not song.files.instrumental or not (directory / song.files.instrumental).is_file():
        return False
    if require_pronunciation and any(word.pronunciation is None for word in song.transcript):
        return False
    if translate_to and dict(song.translation).get(translate_to) is None:
        return False
    return True


def should_skip(
    directory: Path,
    *,
    force: bool,
    translate_to: str | None = None,
    require_pronunciation: bool = False,
) -> bool:
    return not force and is_complete(
        directory,
        translate_to=translate_to,
        require_pronunciation=require_pronunciation,
    )


def cover_suffix(url: str) -> str:
    suffix = Path(url.split("?", 1)[0]).suffix.lower()
    if suffix in _COVER_SUFFIXES:
        return suffix
    return ".jpg"


def _word(item: object) -> TimedWord:
    if not isinstance(item, dict):
        raise ValueError("transcript entry must be an object")
    return TimedWord(
        word=_required_text(item.get("word"), "word"),
        start=_required_float(item.get("start"), "start"),
        end=_required_float(item.get("end"), "end"),
        pronunciation=_optional_text(item["pronunciation"]) if "pronunciation" in item and item["pronunciation"] is not None else None,
    )


def _optional_file_name(value: object) -> str | None:
    if value is None:
        return None
    return _file_name(_required_text(value, "file name"))


def _language_tag(value: str) -> str:
    tag = value.strip().lower()
    if not tag or any(character not in "abcdefghijklmnopqrstuvwxyz-" for character in tag):
        raise ValueError(f"unsafe language: {value!r}")
    return tag


def _optional_language(value: object) -> str | None:
    if value is None:
        return None
    return _language_tag(_required_text(value, "language"))


def _translation(pairs: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    cleaned = tuple((_language_tag(language), text) for language, text in pairs)
    if len({language for language, _text in cleaned}) != len(cleaned):
        raise ValueError("duplicate translation language")
    return tuple(sorted(cleaned))


def _translation_map(value: object) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise ValueError("translation must be an object")
    pairs = tuple((str(language), _required_text(text, "translation")) for language, text in value.items())
    return _translation(pairs)


def _file_name(name: str) -> str:
    path = Path(name)
    if path.is_absolute() or len(path.parts) != 1 or path.parts[0] in ("", ".", ".."):
        raise ValueError(f"unsafe file name: {name!r}")
    return path.name


def _first_present(info: dict, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        text = _text(info.get(key))
        if text:
            return text
    return None


def _genre(info: dict) -> str | None:
    genre = _text(info.get("genre"))
    if genre:
        return genre
    categories = info.get("categories")
    if isinstance(categories, list):
        for category in categories:
            text = _text(category)
            if text:
                return text
    return None


def _year(info: dict) -> int | None:
    release_year = info.get("release_year")
    parsed = _optional_int(release_year)
    if parsed is not None:
        return parsed
    upload_date = info.get("upload_date")
    if isinstance(upload_date, str) and len(upload_date) >= 4 and upload_date[:4].isdigit():
        return int(upload_date[:4])
    return None


def _duration(info: dict) -> float | None:
    return _optional_float(info.get("duration"))


def _text(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return stripped
    return None


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = _text(value)
    if text is None:
        raise ValueError(f"expected text, got {value!r}")
    return text


def _required_text(value: object, field: str) -> str:
    text = _text(value)
    if text is None:
        raise ValueError(f"missing {field}")
    return text


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"expected int, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    raise ValueError(f"expected int, got {value!r}")


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected number, got {value!r}")
    return float(value)


def _required_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"missing {field}")
    return float(value)
