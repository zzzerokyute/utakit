"""Command line entry point."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from yt2karaoke.download import ensure_audio, ensure_mono, ensure_thumbnail, fetch_info
from yt2karaoke.song import RECORD_NAME, require_id, save_song, should_skip, song_directory, song_from_info
from yt2karaoke.transcribe import transcribe


def run(url: str, data_dir: Path, *, force: bool) -> Path:
    info = fetch_info(url)
    raw_id = info.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError("missing id")
    source_id = require_id(raw_id.strip())
    directory = song_directory(data_dir, source_id)
    if force and directory.exists():
        shutil.rmtree(directory)
    if should_skip(directory, force=force):
        return directory / RECORD_NAME
    directory.mkdir(parents=True, exist_ok=True)
    ensure_audio(url, directory)
    ensure_mono(directory)
    thumbnail = ensure_thumbnail(info.get("thumbnail"), directory)
    transcript = transcribe(directory / "audio.16k.wav")
    song = song_from_info(info, source_url=url, thumbnail=thumbnail, transcript=transcript)
    return save_song(song, directory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yt2karaoke",
        description="Download a song, save its info, and transcribe it.",
    )
    parser.add_argument("url", help="yt-dlp source URL")
    parser.add_argument("--data-dir", default=Path(".data"), type=Path, help="root for song folders (default: .data)")
    parser.add_argument("--force", action="store_true", help="rebuild this song even if it is already complete")
    args = parser.parse_args(argv)
    try:
        path = run(args.url, args.data_dir, force=args.force)
    except Exception as exc:
        print(f"yt2karaoke: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
