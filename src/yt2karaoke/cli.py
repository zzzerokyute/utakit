"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from yt2karaoke.align import align_lines_ctc
from yt2karaoke.download import ensure_audio, ensure_mono, ensure_thumbnail, fetch_info
from yt2karaoke.export import write_exports
from yt2karaoke.lyrics import acquire_lyrics
from yt2karaoke.separate import ensure_stems
from yt2karaoke.song import (
    INSTRUMENTAL_NAME,
    RECORD_NAME,
    TRANSCRIPTION_NAME,
    VOCALS_NAME,
    extract_title_and_artist,
    load_song,
    require_id,
    save_song,
    should_skip,
    song_directory,
    song_from_info,
)
from yt2karaoke.translate import require_target, translate_lines


def _parse_export_formats(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(part.strip().lower() for part in raw.split(",") if part.strip())


def run(
    url: str,
    data_dir: Path,
    *,
    force: bool = False,
    translate_to: str | None = None,
    lyrics_file: Path | None = None,
    fetch_lyrics: bool = True,
    export_formats: tuple[str, ...] = (),
) -> Path:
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

    if lyrics_file is None and should_skip(directory, force=force, translate_to=target):
        if export_formats and existing is not None:
            write_exports(existing, directory, export_formats, translation_lang=target)
        return directory / RECORD_NAME

    directory.mkdir(parents=True, exist_ok=True)
    ensure_audio(url, directory)
    ensure_stems(directory)
    ensure_mono(directory)
    thumbnail = ensure_thumbnail(info.get("thumbnail"), directory)

    if existing and existing.lines and existing.language and lyrics_file is None:
        lines = existing.lines
        language = existing.language
        language_probability = existing.language_probability
        lyrics_source = existing.lyrics_source
        alignment_source = existing.alignment_source
    else:
        title, artist = extract_title_and_artist(info, source_id)
        duration = info.get("duration") if isinstance(info.get("duration"), (int, float)) else None
        acquired = acquire_lyrics(
            directory / TRANSCRIPTION_NAME,
            title=title,
            artist=artist,
            duration=float(duration) if duration is not None else None,
            lyrics_file=lyrics_file,
            fetch_lyrics=fetch_lyrics,
        )
        language = acquired.language
        language_probability = acquired.language_probability
        lyrics_source = acquired.source
        lines = align_lines_ctc(acquired.lines, directory / TRANSCRIPTION_NAME, language)
        alignment_source = "ctc"

    if target:
        lines = translate_lines(lines, target)

    song = song_from_info(
        info,
        source_url=url,
        thumbnail=thumbnail,
        lines=lines,
        language=language,
        language_probability=language_probability,
        vocals=VOCALS_NAME,
        instrumental=INSTRUMENTAL_NAME,
        lyrics_source=lyrics_source,
        alignment_source=alignment_source,
    )
    record_path = save_song(song, directory)
    if export_formats:
        write_exports(song, directory, export_formats, translation_lang=target)
    return record_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yt2karaoke",
        description="Download a song, acquire & align lyrics, romanize, translate, and export karaoke.",
    )
    parser.add_argument("url", help="yt-dlp source URL")
    parser.add_argument("--data-dir", default=Path(".data"), type=Path, help="root for song folders (default: .data)")
    parser.add_argument("--force", action="store_true", help="rebuild this song even if it is already complete")
    parser.add_argument("--translate-to", default=None, help="language code to translate the lyrics into")
    parser.add_argument("--lyrics", default=None, type=Path, help="path to reference lyrics (.txt or .lrc)")
    parser.add_argument("--no-fetch-lyrics", action="store_true", help="skip LRCLIB lookup and use Whisper ASR")
    parser.add_argument("--export", default=None, help="comma-separated export formats: lrc,ass,vtt")
    args = parser.parse_args(argv)
    try:
        path = run(
            args.url,
            args.data_dir,
            force=args.force,
            translate_to=args.translate_to,
            lyrics_file=args.lyrics,
            fetch_lyrics=not args.no_fetch_lyrics,
            export_formats=_parse_export_formats(args.export),
        )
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
