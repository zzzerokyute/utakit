"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from yt2karaoke.download import ensure_audio, ensure_mono, ensure_thumbnail, fetch_info
from yt2karaoke.pronounce import pronunciation_required, pronounce
from yt2karaoke.separate import ensure_stems
from yt2karaoke.song import (
    INSTRUMENTAL_NAME,
    RECORD_NAME,
    TRANSCRIPTION_NAME,
    VOCALS_NAME,
    load_song,
    require_id,
    save_song,
    should_skip,
    song_directory,
    song_from_info,
)
from yt2karaoke.transcribe import transcribe
from yt2karaoke.translate import require_target, translate_lyrics


def run(url: str, data_dir: Path, *, force: bool, translate_to: str | None = None) -> Path:
    info = fetch_info(url)
    raw_id = info.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError("missing id")
    source_id = require_id(raw_id.strip())
    directory = song_directory(data_dir, source_id)
    if force and directory.exists():
        shutil.rmtree(directory)
    existing = _load_existing(directory)
    target = require_target(translate_to) if translate_to else None
    required = pronunciation_required(existing.language, existing.transcript) if existing else False
    if should_skip(directory, force=force, translate_to=target, require_pronunciation=required):
        return directory / RECORD_NAME
    directory.mkdir(parents=True, exist_ok=True)
    ensure_audio(url, directory)
    ensure_stems(directory)
    ensure_mono(directory)
    thumbnail = ensure_thumbnail(info.get("thumbnail"), directory)
    if existing and existing.language:
        words = existing.transcript
        language = existing.language
        language_probability = existing.language_probability
        translation = dict(existing.translation)
    else:
        transcript = transcribe(directory / TRANSCRIPTION_NAME)
        words = transcript.words
        language = transcript.language
        language_probability = transcript.language_probability
        translation = {}
    if pronunciation_required(language, words) and any(word.pronunciation is None for word in words):
        words = pronounce(words, language)
    if target and target not in translation:
        translation[target] = translate_lyrics(words, target)
    song = song_from_info(
        info,
        source_url=url,
        thumbnail=thumbnail,
        transcript=words,
        language=language,
        language_probability=language_probability,
        vocals=VOCALS_NAME,
        instrumental=INSTRUMENTAL_NAME,
        translation=tuple(translation.items()),
    )
    return save_song(song, directory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yt2karaoke",
        description="Download a song, save its info, and transcribe it.",
    )
    parser.add_argument("url", help="yt-dlp source URL")
    parser.add_argument("--data-dir", default=Path(".data"), type=Path, help="root for song folders (default: .data)")
    parser.add_argument("--force", action="store_true", help="rebuild this song even if it is already complete")
    parser.add_argument("--translate-to", default=None, help="language code to translate the lyrics into")
    args = parser.parse_args(argv)
    try:
        path = run(args.url, args.data_dir, force=args.force, translate_to=args.translate_to)
    except Exception as exc:
        print(f"yt2karaoke: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


def _load_existing(directory: Path):
    record = directory / RECORD_NAME
    if not record.is_file():
        return None
    try:
        return load_song(record)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
