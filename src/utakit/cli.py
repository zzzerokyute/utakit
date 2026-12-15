"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from utakit.pipeline import PipelineEvent, PipelineOptions, process_song
from utakit.runtime import check_environment


def _default_data_dir() -> Path:
    return Path(os.environ.get("UTAKIT_DATA_DIR", ".data"))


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
    """Process a song URL and return the path to ``song.json``."""
    result = process_song(
        url,
        PipelineOptions(
            data_dir=data_dir,
            force=force,
            translate_to=translate_to,
            lyrics_file=lyrics_file,
            fetch_lyrics=fetch_lyrics,
            export_formats=export_formats,
        ),
    )
    return result.record_path


def _run_doctor() -> int:
    report = check_environment()
    print(json.dumps(report, indent=2))
    ok = bool(report.get("ffmpeg_available")) and bool(report.get("crispasr_available"))
    return 0 if ok else 1


def _run_serve(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="utakit serve",
        description="Start the utakit HTTP/SSE API server.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="bind host (default: 0.0.0.0)")
    parser.add_argument("--port", default=8000, type=int, help="bind port (default: 8000)")
    parser.add_argument(
        "--data-dir",
        default=_default_data_dir(),
        type=Path,
        help="root for song folders (default: $UTAKIT_DATA_DIR or .data)",
    )
    parser.add_argument(
        "--cors-origins",
        default=None,
        help="comma-separated CORS origins (default: *)",
    )
    args = parser.parse_args(argv)

    try:
        import uvicorn
        from utakit.server import create_app
    except ImportError:
        print(
            "utakit: server dependencies missing. Install server extras with: uv sync --extra server",
            file=sys.stderr,
        )
        return 1

    origins = (
        tuple(part.strip() for part in args.cors_origins.split(",") if part.strip())
        if args.cors_origins
        else None
    )
    app = create_app(data_dir=args.data_dir, cors_origins=origins)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "serve":
        return _run_serve(args_list[1:])
    if args_list and args_list[0] == "doctor":
        return _run_doctor()

    parser = argparse.ArgumentParser(
        prog="utakit",
        description="Download a song, acquire & align lyrics, romanize, translate, and export karaoke.",
    )
    parser.add_argument("url", help="yt-dlp source URL")
    parser.add_argument(
        "--data-dir",
        default=_default_data_dir(),
        type=Path,
        help="root for song folders (default: $UTAKIT_DATA_DIR or .data)",
    )
    parser.add_argument("--force", action="store_true", help="rebuild this song even if it is already complete")
    parser.add_argument("--translate-to", default=None, help="language code to translate the lyrics into")
    parser.add_argument("--lyrics", default=None, type=Path, help="path to reference lyrics (.txt or .lrc)")
    parser.add_argument("--no-fetch-lyrics", action="store_true", help="skip LRCLIB lookup and use Whisper ASR")
    parser.add_argument("--export", default=None, help="comma-separated export formats: lrc,ass,vtt")
    parser.add_argument("--json-events", action="store_true", help="emit NDJSON pipeline events to stdout")
    args = parser.parse_args(args_list)

    def _emit_json(event: PipelineEvent) -> None:
        print(json.dumps(event.to_dict(), ensure_ascii=False), flush=True)

    try:
        result = process_song(
            args.url,
            PipelineOptions(
                data_dir=args.data_dir,
                force=args.force,
                translate_to=args.translate_to,
                lyrics_file=args.lyrics,
                fetch_lyrics=not args.no_fetch_lyrics,
                export_formats=_parse_export_formats(args.export),
            ),
            on_event=_emit_json if args.json_events else None,
        )
    except Exception as exc:
        if not args.json_events:
            print(f"utakit: {exc}", file=sys.stderr)
        return 1

    if not args.json_events:
        print(result.record_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
