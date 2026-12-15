"""Download the mix, build a 16 kHz mono vocal for transcription, and save a cover."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from yt2karaoke.song import PLAYBACK_NAME, TRANSCRIPTION_NAME, VOCALS_NAME, cover_suffix


def fetch_info(url: str) -> dict:
    from yt_dlp import YoutubeDL

    options = {"quiet": True, "no_warnings": True, "noplaylist": True}
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)
        sanitized = ydl.sanitize_info(info)
    if not isinstance(sanitized, dict):
        raise ValueError("yt-dlp returned no info")
    return sanitized


def ensure_audio(url: str, directory: Path) -> Path:
    target = directory / PLAYBACK_NAME
    if target.is_file():
        return target
    for partial in directory.glob("audio.*"):
        partial.unlink()
    from yt_dlp import YoutubeDL

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(directory / "audio.%(ext)s"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with YoutubeDL(options) as ydl:
        ydl.download([url])
    if not target.is_file():
        raise FileNotFoundError(f"download finished without {target}")
    return target


def mono_is_current(source: Path, target: Path) -> bool:
    return target.is_file() and target.stat().st_mtime_ns > source.stat().st_mtime_ns


def ensure_mono(directory: Path) -> Path:
    target = directory / TRANSCRIPTION_NAME
    source = directory / VOCALS_NAME
    if not source.is_file():
        raise FileNotFoundError(f"missing {source}")
    if mono_is_current(source, target):
        return target
    temporary = directory / ".audio.16k.wav.tmp"
    try:
        import ffmpeg

        (
            ffmpeg.input(str(source))
            .output(str(temporary), ac=1, ar=16000, format="wav")
            .overwrite_output()
            .run(quiet=True)
        )
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def ensure_thumbnail(url: object, directory: Path) -> str | None:
    existing = _existing_cover(directory)
    if existing is not None:
        return existing.name
    if not isinstance(url, str) or not url.strip():
        return None
    name = f"cover{cover_suffix(url.strip())}"
    temporary = directory / f".{name}.part"
    request = urllib.request.Request(url.strip(), headers={"User-Agent": "yt2karaoke"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temporary.replace(directory / name)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return name


def _existing_cover(directory: Path) -> Path | None:
    covers = sorted(path for path in directory.glob("cover.*") if path.is_file())
    if not covers:
        return None
    return covers[0]
