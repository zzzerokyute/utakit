import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from utakit.cli import main
from utakit.lyrics import AcquiredLyrics, LyricDraft
from utakit.pipeline import PipelineEvent, PipelineOptions, process_song
from utakit.runtime import detect_ct2_device, detect_torch_device
from utakit.separate import resolve_crispasr
from utakit.song import LyricLine, TimedWord


class RuntimeDeviceTest(unittest.TestCase):
    def test_detect_torch_device_honors_override_and_env(self) -> None:
        self.assertEqual(detect_torch_device("cpu"), "cpu")
        with patch.dict(os.environ, {"UTAKIT_DEVICE": "cuda"}):
            self.assertEqual(detect_torch_device(), "cuda")

    def test_detect_ct2_device_honors_env_and_maps_mps_to_cpu(self) -> None:
        with patch.dict(os.environ, {"UTAKIT_DEVICE": "mps"}, clear=False):
            device, compute_type = detect_ct2_device()
            self.assertEqual(device, "cpu")
            self.assertEqual(compute_type, "int8")
        with patch.dict(os.environ, {"UTAKIT_DEVICE": "cuda", "UTAKIT_COMPUTE_TYPE": "float16"}):
            device, compute_type = detect_ct2_device()
            self.assertEqual(device, "cuda")
            self.assertEqual(compute_type, "float16")

    def test_resolve_crispasr_honors_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            binary = Path(raw) / "crispasr"
            binary.write_bytes(b"bin")
            with patch.dict(os.environ, {"UTAKIT_CRISPASR": str(binary)}):
                self.assertEqual(resolve_crispasr(), binary)


class PipelineAndCliTest(unittest.TestCase):
    def test_process_song_emits_events_and_handles_lyrics_text(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            data_dir = Path(raw)
            events: list[PipelineEvent] = []
            seen_lyrics_contents: list[str] = []

            def fake_ensure_audio(_url: str, directory: Path) -> Path:
                p = directory / "audio.wav"
                p.write_bytes(b"wav")
                return p

            def fake_ensure_stems(directory: Path) -> None:
                (directory / "vocals.wav").write_bytes(b"v")
                (directory / "instrumental.wav").write_bytes(b"i")

            def fake_ensure_mono(directory: Path) -> Path:
                p = directory / "audio.16k.wav"
                p.write_bytes(b"16k")
                return p

            def fake_acquire_lyrics(_wav: Path, **kwargs) -> AcquiredLyrics:
                lyrics_file = kwargs.get("lyrics_file")
                self.assertIsNotNone(lyrics_file)
                seen_lyrics_contents.append(Path(lyrics_file).read_text(encoding="utf-8"))
                return AcquiredLyrics(
                    lines=(LyricDraft(text="hello world"),),
                    language="en",
                    language_probability=0.99,
                    source="file",
                )

            aligned_line = LyricLine(
                text="hello world",
                start=0.0,
                end=1.0,
                words=(TimedWord("hello", 0.0, 0.5), TimedWord("world", 0.5, 1.0)),
            )

            with patch("utakit.pipeline.fetch_info", return_value={"id": "abc123", "title": "Track"}), patch(
                "utakit.pipeline.ensure_audio", side_effect=fake_ensure_audio
            ), patch("utakit.pipeline.ensure_stems", side_effect=fake_ensure_stems), patch(
                "utakit.pipeline.ensure_mono", side_effect=fake_ensure_mono
            ), patch("utakit.pipeline.ensure_thumbnail", return_value=None), patch(
                "utakit.pipeline.acquire_lyrics", side_effect=fake_acquire_lyrics
            ), patch("utakit.pipeline.align_lines_ctc", return_value=(aligned_line,)):
                result = process_song(
                    "https://example.com/watch?v=abc123",
                    PipelineOptions(
                        data_dir=data_dir,
                        lyrics_text="hello world",
                        export_formats=("lrc",),
                    ),
                    on_event=events.append,
                )

            self.assertEqual(seen_lyrics_contents, ["hello world"])
            self.assertEqual(result.song.id, "abc123")
            self.assertEqual(len(result.exports), 1)
            self.assertTrue((data_dir / "abc123" / "lyrics.lrc").is_file())
            stages = [(e.stage, e.status) for e in events]
            self.assertIn(("fetch_info", "started"), stages)
            self.assertIn(("export", "completed"), stages)
            self.assertEqual(stages[-1], ("complete", "completed"))

    def test_cli_doctor_and_json_events(self) -> None:
        buf = io.StringIO()
        fake_env = {"ffmpeg_available": True, "crispasr_available": True}
        with patch("utakit.cli.check_environment", return_value=fake_env), redirect_stdout(buf):
            code = main(["doctor"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue()), fake_env)

        buf2 = io.StringIO()

        def fake_process_song(_url: str, options: PipelineOptions, *, on_event=None):
            if on_event is not None:
                on_event(PipelineEvent(stage="fetch_info", status="started"))
                on_event(PipelineEvent(stage="complete", status="completed", song_id="xyz"))
            return unittest.mock.Mock(record_path=options.data_dir / "xyz" / "song.json")

        with patch("utakit.cli.process_song", side_effect=fake_process_song), redirect_stdout(buf2):
            code2 = main(["https://example.com/xyz", "--json-events"])
        self.assertEqual(code2, 0)
        lines = [json.loads(line) for line in buf2.getvalue().strip().splitlines()]
        self.assertEqual(lines[0]["stage"], "fetch_info")
        self.assertEqual(lines[-1]["song_id"], "xyz")
