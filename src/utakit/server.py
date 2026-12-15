"""FastAPI HTTP and Server-Sent Events service for utakit."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from utakit.export import SUPPORTED_FORMATS, write_exports
from utakit.pipeline import PipelineEvent, PipelineOptions, PipelineResult, process_song
from utakit.runtime import check_environment
from utakit.song import RECORD_NAME, load_song, require_id, song_directory
from utakit.translate import require_target

ProcessorFn = Callable[[str, PipelineOptions], PipelineResult]


class JobCreateRequest(BaseModel):
    """Request body for ``POST /jobs``."""

    url: str = Field(..., min_length=1)
    translate_to: str | None = None
    lyrics_text: str | None = None
    fetch_lyrics: bool = True
    export_formats: list[str] = Field(default_factory=list)
    force: bool = False


class ExportRequest(BaseModel):
    """Request body for ``POST /songs/{song_id}/export``."""

    formats: list[str] = Field(..., min_length=1)
    translation_lang: str | None = None


@dataclass
class JobRecord:
    """In-memory state for a background song-processing job."""

    id: str
    url: str
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    stage: str | None = None
    song_id: str | None = None
    cached: bool = False
    exports: list[str] = field(default_factory=list)
    error: str | None = None
    events: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "url": self.url,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stage": self.stage,
            "song_id": self.song_id,
            "cached": self.cached,
            "exports": list(self.exports),
            "error": self.error,
        }


class JobStore:
    """Thread-safe job queue backed by a bounded thread pool."""

    def __init__(self, *, max_workers: int = 1, processor: Callable[..., PipelineResult] | None = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="utakit-worker")
        self._processor = processor or process_song

    def submit(self, url: str, options: PipelineOptions) -> JobRecord:
        job = JobRecord(id=uuid.uuid4().hex, url=url)
        with self._lock:
            self._jobs[job.id] = job
        self._executor.submit(self._run_job, job.id, options)
        return job

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, object]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [job.to_dict() for job in ordered]

    def snapshot_events(self, job_id: str, start: int) -> tuple[list[dict[str, object]], str, str | None, str | None] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return list(job.events[start:]), job.status, job.song_id, job.error

    def _run_job(self, job_id: str, options: PipelineOptions) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.started_at = time.time()

        def _on_event(event: PipelineEvent) -> None:
            with self._lock:
                current = self._jobs[job_id]
                current.stage = event.stage
                if event.song_id is not None:
                    current.song_id = event.song_id
                current.events.append(event.to_dict())

        try:
            result = self._processor(job.url, options, on_event=_on_event)
        except Exception as exc:
            with self._lock:
                current = self._jobs[job_id]
                current.status = "failed"
                current.error = str(exc)
                current.finished_at = time.time()
            return

        with self._lock:
            current = self._jobs[job_id]
            current.status = "completed"
            current.song_id = result.song.id
            current.cached = result.cached
            current.exports = [path.name for path in result.exports]
            current.finished_at = time.time()


def _resolve_cors_origins(cors_origins: tuple[str, ...] | None) -> list[str]:
    if cors_origins is not None:
        return list(cors_origins)
    raw = os.environ.get("UTAKIT_CORS_ORIGINS", "*").strip()
    if not raw:
        return ["*"]
    return [part.strip() for part in raw.split(",") if part.strip()]


def _validate_safe_filename(filename: str) -> str:
    path = Path(filename)
    if path.is_absolute() or len(path.parts) != 1 or path.parts[0] in ("", ".", ".."):
        raise HTTPException(status_code=400, detail=f"unsafe filename: {filename!r}")
    return path.name


def _validate_formats(formats: list[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for raw_fmt in formats:
        fmt = raw_fmt.strip().lower()
        if fmt not in SUPPORTED_FORMATS:
            raise HTTPException(
                status_code=422,
                detail=f"unsupported export format: {raw_fmt!r} (supported: {', '.join(SUPPORTED_FORMATS)})",
            )
        if fmt not in cleaned:
            cleaned.append(fmt)
    return tuple(cleaned)


def create_app(
    data_dir: Path | None = None,
    *,
    cors_origins: tuple[str, ...] | None = None,
    processor: Callable[..., PipelineResult] | None = None,
) -> FastAPI:
    """Create and configure the utakit FastAPI application."""
    resolved_data_dir = data_dir or Path(os.environ.get("UTAKIT_DATA_DIR", ".data"))
    resolved_data_dir.mkdir(parents=True, exist_ok=True)
    max_workers = int(os.environ.get("UTAKIT_MAX_WORKERS", "1"))
    store = JobStore(max_workers=max_workers, processor=processor)

    app = FastAPI(title="utakit", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.data_dir = resolved_data_dir
    app.state.job_store = store

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "data_dir": str(resolved_data_dir),
            "environment": check_environment(),
        }

    @app.post("/jobs", status_code=202)
    def create_job(payload: JobCreateRequest) -> dict[str, object]:
        url = payload.url.strip()
        if not url:
            raise HTTPException(status_code=422, detail="url must not be empty")
        target: str | None = None
        if payload.translate_to:
            try:
                target = require_target(payload.translate_to)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        export_formats = _validate_formats(payload.export_formats)
        options = PipelineOptions(
            data_dir=resolved_data_dir,
            force=payload.force,
            translate_to=target,
            lyrics_text=payload.lyrics_text,
            fetch_lyrics=payload.fetch_lyrics,
            export_formats=export_formats,
        )
        job = store.submit(url, options)
        return job.to_dict()

    @app.get("/jobs")
    def list_jobs() -> list[dict[str, object]]:
        return store.list_jobs()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, object]:
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job.to_dict()

    @app.get("/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        if store.get(job_id) is None:
            raise HTTPException(status_code=404, detail="job not found")

        async def _event_stream():
            cursor = 0
            while True:
                snapshot = store.snapshot_events(job_id, cursor)
                if snapshot is None:
                    break
                events, status, song_id, error = snapshot
                for event in events:
                    cursor += 1
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if status in ("completed", "failed"):
                    terminal = {
                        "event": "terminal",
                        "status": status,
                        "song_id": song_id,
                        "error": error,
                    }
                    yield f"data: {json.dumps(terminal, ensure_ascii=False)}\n\n"
                    break
                await asyncio.sleep(0.05)

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    @app.get("/songs")
    def list_songs() -> list[dict[str, object]]:
        summaries: list[dict[str, object]] = []
        if not resolved_data_dir.is_dir():
            return summaries
        for entry in sorted(resolved_data_dir.iterdir()):
            if not entry.is_dir():
                continue
            record = entry / RECORD_NAME
            if not record.is_file():
                continue
            try:
                song = load_song(record)
            except Exception:
                continue
            summaries.append(
                {
                    "id": song.id,
                    "title": song.title,
                    "artist": song.artist,
                    "album": song.album,
                    "duration": song.duration,
                    "language": song.language,
                    "files": song.files.to_dict(),
                }
            )
        return summaries

    @app.get("/songs/{song_id}")
    def get_song(song_id: str) -> dict[str, object]:
        try:
            safe_id = require_id(song_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        record = song_directory(resolved_data_dir, safe_id) / RECORD_NAME
        if not record.is_file():
            raise HTTPException(status_code=404, detail="song not found")
        try:
            song = load_song(record)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"invalid song record: {exc}") from exc
        return song.to_dict()

    @app.get("/songs/{song_id}/files/{filename}")
    def get_song_file(song_id: str, filename: str) -> FileResponse:
        try:
            safe_id = require_id(song_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        safe_name = _validate_safe_filename(filename)
        directory = song_directory(resolved_data_dir, safe_id)
        target = directory / safe_name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(target, filename=safe_name)

    @app.post("/songs/{song_id}/export")
    def export_song(song_id: str, payload: ExportRequest) -> dict[str, object]:
        try:
            safe_id = require_id(song_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        directory = song_directory(resolved_data_dir, safe_id)
        record = directory / RECORD_NAME
        if not record.is_file():
            raise HTTPException(status_code=404, detail="song not found")
        formats = _validate_formats(payload.formats)
        target_lang: str | None = None
        if payload.translation_lang:
            try:
                target_lang = require_target(payload.translation_lang)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        song = load_song(record)
        written = write_exports(song, directory, formats, translation_lang=target_lang)
        return {
            "song_id": safe_id,
            "exports": [path.name for path in written],
        }

    return app


def app_from_env() -> FastAPI:
    """Factory entry point for ``uvicorn utakit.server:app_from_env --factory``."""
    return create_app()
