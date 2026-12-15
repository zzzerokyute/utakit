"""Reusable song-processing pipeline with structured progress events."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from utakit.align import align_lines_ctc
from utakit.download import ensure_audio, ensure_mono, ensure_thumbnail, fetch_info
from utakit.export import write_exports
from utakit.lyrics import acquire_lyrics
from utakit.separate import ensure_stems
from utakit.song import (
    INSTRUMENTAL_NAME,
    RECORD_NAME,
    TRANSCRIPTION_NAME,
    VOCALS_NAME,
    Song,
    extract_title_and_artist,
    load_song,
    require_id,
    save_song,
    should_skip,
    song_directory,
    song_from_info,
)
from utakit.translate import require_target, translate_lines


@dataclass(frozen=True)
class PipelineEvent:
    """Structured event emitted as each pipeline stage starts, finishes, or fails."""

    stage: str
    status: str
    message: str | None = None
    song_id: str | None = None
    data: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "stage": self.stage,
            "status": self.status,
        }
        if self.message is not None:
            payload["message"] = self.message
        if self.song_id is not None:
            payload["song_id"] = self.song_id
        if self.data is not None:
            payload["data"] = self.data
        return payload


@dataclass(frozen=True)
class PipelineOptions:
    """Configuration options for :func:`process_song`."""

    data_dir: Path = Path(".data")
    force: bool = False
    translate_to: str | None = None
    lyrics_file: Path | None = None
    lyrics_text: str | None = None
    fetch_lyrics: bool = True
    export_formats: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineResult:
    """Result returned by :func:`process_song`."""

    song: Song
    directory: Path
    record_path: Path
    exports: tuple[Path, ...] = ()
    cached: bool = False


EventCallback = Callable[[PipelineEvent], None]


def _emit(
    on_event: EventCallback | None,
    stage: str,
    status: str,
    *,
    message: str | None = None,
    song_id: str | None = None,
    data: dict[str, object] | None = None,
) -> None:
    if on_event is not None:
        on_event(
            PipelineEvent(
                stage=stage,
                status=status,
                message=message,
                song_id=song_id,
                data=data,
            )
        )


def _load_existing(directory: Path) -> Song | None:
    record = directory / RECORD_NAME
    if not record.is_file():
        return None
    try:
        return load_song(record)
    except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
        return None


def process_song(
    url: str,
    options: PipelineOptions | None = None,
    *,
    on_event: EventCallback | None = None,
) -> PipelineResult:
    """Run the full utakit pipeline for ``url`` and return a :class:`PipelineResult`."""
    opts = options or PipelineOptions()
    current_stage = "fetch_info"
    source_id: str | None = None
    temp_lyrics_path: Path | None = None

    try:
        _emit(on_event, "fetch_info", "started", message="Fetching media metadata")
        info = fetch_info(url)
        raw_id = info.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("missing id")
        source_id = require_id(raw_id.strip())
        _emit(on_event, "fetch_info", "completed", song_id=source_id)

        directory = song_directory(opts.data_dir, source_id)
        if opts.force and directory.exists():
            shutil.rmtree(directory)
        existing = _load_existing(directory)
        target = require_target(opts.translate_to) if opts.translate_to else None

        effective_lyrics_file = opts.lyrics_file
        if effective_lyrics_file is None and opts.lyrics_text is not None:
            handle = tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".txt",
                encoding="utf-8",
                delete=False,
            )
            try:
                handle.write(opts.lyrics_text)
            finally:
                handle.close()
            temp_lyrics_path = Path(handle.name)
            effective_lyrics_file = temp_lyrics_path

        if effective_lyrics_file is None and should_skip(directory, force=opts.force, translate_to=target):
            exports: tuple[Path, ...] = ()
            if opts.export_formats and existing is not None:
                current_stage = "export"
                _emit(on_event, "export", "started", song_id=source_id)
                exports = write_exports(
                    existing,
                    directory,
                    opts.export_formats,
                    translation_lang=target,
                )
                _emit(
                    on_event,
                    "export",
                    "completed",
                    song_id=source_id,
                    data={"files": [p.name for p in exports]},
                )
            if existing is None:
                raise RuntimeError("cached song record could not be loaded")
            _emit(
                on_event,
                "complete",
                "skipped",
                song_id=source_id,
                message="Song already processed; using cached result",
            )
            return PipelineResult(
                song=existing,
                directory=directory,
                record_path=directory / RECORD_NAME,
                exports=exports,
                cached=True,
            )

        directory.mkdir(parents=True, exist_ok=True)

        current_stage = "download"
        _emit(on_event, "download", "started", song_id=source_id)
        ensure_audio(url, directory)
        _emit(on_event, "download", "completed", song_id=source_id)

        current_stage = "separate"
        _emit(on_event, "separate", "started", song_id=source_id)
        ensure_stems(directory)
        _emit(on_event, "separate", "completed", song_id=source_id)

        current_stage = "resample"
        _emit(on_event, "resample", "started", song_id=source_id)
        ensure_mono(directory)
        _emit(on_event, "resample", "completed", song_id=source_id)

        current_stage = "thumbnail"
        _emit(on_event, "thumbnail", "started", song_id=source_id)
        thumbnail = ensure_thumbnail(info.get("thumbnail"), directory)
        _emit(on_event, "thumbnail", "completed", song_id=source_id)

        if existing and existing.lines and existing.language and effective_lyrics_file is None:
            lines = existing.lines
            language = existing.language
            language_probability = existing.language_probability
            lyrics_source = existing.lyrics_source
            alignment_source = existing.alignment_source
            _emit(on_event, "lyrics", "skipped", song_id=source_id)
            _emit(on_event, "align", "skipped", song_id=source_id)
        else:
            current_stage = "lyrics"
            _emit(on_event, "lyrics", "started", song_id=source_id)
            title, artist = extract_title_and_artist(info, source_id)
            duration = info.get("duration") if isinstance(info.get("duration"), (int, float)) else None
            acquired = acquire_lyrics(
                directory / TRANSCRIPTION_NAME,
                title=title,
                artist=artist,
                duration=float(duration) if duration is not None else None,
                lyrics_file=effective_lyrics_file,
                fetch_lyrics=opts.fetch_lyrics,
            )
            language = acquired.language
            language_probability = acquired.language_probability
            lyrics_source = acquired.source
            _emit(
                on_event,
                "lyrics",
                "completed",
                song_id=source_id,
                data={"language": language, "source": lyrics_source},
            )

            current_stage = "align"
            _emit(on_event, "align", "started", song_id=source_id)
            lines = align_lines_ctc(acquired.lines, directory / TRANSCRIPTION_NAME, language)
            alignment_source = "ctc"
            _emit(on_event, "align", "completed", song_id=source_id)

        if target:
            current_stage = "translate"
            _emit(on_event, "translate", "started", song_id=source_id, data={"target": target})
            lines = translate_lines(lines, target)
            _emit(on_event, "translate", "completed", song_id=source_id, data={"target": target})

        current_stage = "save"
        _emit(on_event, "save", "started", song_id=source_id)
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
        _emit(on_event, "save", "completed", song_id=source_id)

        exports = ()
        if opts.export_formats:
            current_stage = "export"
            _emit(on_event, "export", "started", song_id=source_id)
            exports = write_exports(song, directory, opts.export_formats, translation_lang=target)
            _emit(
                on_event,
                "export",
                "completed",
                song_id=source_id,
                data={"files": [p.name for p in exports]},
            )

        _emit(on_event, "complete", "completed", song_id=source_id)
        return PipelineResult(
            song=song,
            directory=directory,
            record_path=record_path,
            exports=exports,
            cached=False,
        )
    except Exception as exc:
        _emit(on_event, current_stage, "failed", message=str(exc), song_id=source_id)
        raise
    finally:
        if temp_lyrics_path is not None:
            temp_lyrics_path.unlink(missing_ok=True)
