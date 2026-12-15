import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from utakit.pipeline import PipelineEvent, PipelineOptions, PipelineResult
from utakit.server import create_app
from utakit.song import LyricLine, Song, SongFiles, TimedWord, save_song


def _sample_song(song_id: str = "demo1") -> Song:
    return Song(
        id=song_id,
        source_url=f"https://example.com/{song_id}",
        title="Demo Song",
        artist="Demo Artist",
        album=None,
        year=2026,
        genre=None,
        duration=10.0,
        files=SongFiles(
            playback="audio.wav",
            transcription="audio.16k.wav",
            thumbnail=None,
            vocals="vocals.wav",
            instrumental="instrumental.wav",
        ),
        lines=(
            LyricLine(
                text="hello world",
                start=0.5,
                end=2.0,
                words=(TimedWord("hello", 0.5, 1.0), TimedWord("world", 1.0, 2.0)),
            ),
        ),
        language="en",
        language_probability=0.99,
        lyrics_source="lrclib",
        alignment_source="ctc",
    )


class ServerTest(unittest.TestCase):
    def test_health_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            app = create_app(data_dir=Path(raw))
            client = TestClient(app)

            with patch("utakit.server.check_environment", return_value={"ffmpeg_available": True}):
                resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "ok")

            bad_fmt = client.post("/jobs", json={"url": "https://example.com/a", "export_formats": ["mp3"]})
            self.assertEqual(bad_fmt.status_code, 422)

            bad_lang = client.post("/jobs", json={"url": "https://example.com/a", "translate_to": "123!"})
            self.assertEqual(bad_lang.status_code, 422)

    def test_job_lifecycle_sse_and_song_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            data_dir = Path(raw)

            def fake_processor(url: str, options: PipelineOptions, *, on_event=None) -> PipelineResult:
                song = _sample_song("song1")
                song_dir = options.data_dir / song.id
                song_dir.mkdir(parents=True, exist_ok=True)
                (song_dir / "audio.wav").write_bytes(b"RIFF")
                (song_dir / "audio.16k.wav").write_bytes(b"RIFF")
                (song_dir / "vocals.wav").write_bytes(b"RIFF")
                (song_dir / "instrumental.wav").write_bytes(b"RIFF")
                record_path = save_song(song, song_dir)
                if on_event is not None:
                    on_event(PipelineEvent(stage="fetch_info", status="started"))
                    on_event(PipelineEvent(stage="complete", status="completed", song_id=song.id))
                return PipelineResult(song=song, directory=song_dir, record_path=record_path)

            app = create_app(data_dir=data_dir, processor=fake_processor)
            client = TestClient(app)

            created = client.post("/jobs", json={"url": "https://example.com/song1"})
            self.assertEqual(created.status_code, 202)
            job_id = created.json()["id"]

            # Wait briefly for background thread to finish
            for _ in range(50):
                job = client.get(f"/jobs/{job_id}").json()
                if job["status"] == "completed":
                    break
                time.sleep(0.02)
            self.assertEqual(job["status"], "completed")
            self.assertEqual(job["song_id"], "song1")

            # SSE stream should emit events and terminal frame
            with client.stream("GET", f"/jobs/{job_id}/events") as sse:
                self.assertEqual(sse.status_code, 200)
                frames = [
                    json.loads(line[6:])
                    for line in sse.iter_lines()
                    if line.startswith("data: ")
                ]
            self.assertGreaterEqual(len(frames), 2)
            self.assertEqual(frames[-1]["event"], "terminal")
            self.assertEqual(frames[-1]["status"], "completed")

            # List & fetch song
            songs = client.get("/songs").json()
            self.assertEqual(len(songs), 1)
            self.assertEqual(songs[0]["id"], "song1")

            song_detail = client.get("/songs/song1")
            self.assertEqual(song_detail.status_code, 200)
            self.assertEqual(song_detail.json()["title"], "Demo Song")

            # Download file & reject path traversal
            wav = client.get("/songs/song1/files/vocals.wav")
            self.assertEqual(wav.status_code, 200)
            self.assertEqual(wav.content, b"RIFF")

            traversal = client.get("/songs/song1/files/..%2Fsecret.txt")
            self.assertIn(traversal.status_code, (400, 404))

            # Export on demand
            exported = client.post("/songs/song1/export", json={"formats": ["lrc", "vtt"]})
            self.assertEqual(exported.status_code, 200)
            self.assertEqual(exported.json()["exports"], ["lyrics.lrc", "lyrics.vtt"])
            self.assertTrue((data_dir / "song1" / "lyrics.lrc").is_file())

    def test_failed_job_reports_error(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            def failing_processor(_url: str, _options: PipelineOptions, *, on_event=None):
                if on_event is not None:
                    on_event(PipelineEvent(stage="download", status="failed", message="boom"))
                raise RuntimeError("boom")

            app = create_app(data_dir=Path(raw), processor=failing_processor)
            client = TestClient(app)
            job_id = client.post("/jobs", json={"url": "https://example.com/fail"}).json()["id"]

            for _ in range(50):
                job = client.get(f"/jobs/{job_id}").json()
                if job["status"] == "failed":
                    break
                time.sleep(0.02)
            self.assertEqual(job["status"], "failed")
            self.assertEqual(job["error"], "boom")
            self.assertEqual(client.get("/jobs/missing").status_code, 404)
            self.assertEqual(client.get("/songs/missing").status_code, 404)
