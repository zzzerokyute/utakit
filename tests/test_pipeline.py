import os
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from yt2karaoke.download import mono_is_current
from yt2karaoke.pronounce import charsiu_prefix, g2p_prompts, g2p_surface, pronunciation_required
from yt2karaoke.separate import _run_crispasr, ensure_stems, resolve_crispasr, stem_output_names
from yt2karaoke.song import PLAYBACK_NAME, TimedWord
from yt2karaoke.transcribe import load_transcription_audio
from yt2karaoke.translate import lyric_chunks, madlad_prompt, require_target


class PromptTest(unittest.TestCase):
    def test_english_words_become_charsiu_prompts(self) -> None:
        word = TimedWord("Never,", 0.0, 0.2)
        self.assertEqual(charsiu_prefix("EN"), "eng-us")
        self.assertIsNone(charsiu_prefix("he"))
        self.assertEqual(g2p_surface(word.word), "Never")
        self.assertEqual(g2p_prompts((word,), "eng-us"), ("<eng-us>: Never",))
        self.assertTrue(pronunciation_required("en", (word,)))
        self.assertFalse(pronunciation_required("en", ()))
        self.assertFalse(pronunciation_required("he", (word,)))

    def test_lyrics_are_chunked_for_one_target_language(self) -> None:
        words = tuple(TimedWord(str(index), 0.0, 0.1) for index in range(3))
        self.assertEqual(lyric_chunks(words, size=2), ("0 1", "2"))
        self.assertEqual(madlad_prompt("EN", "0 1"), "<2en> 0 1")
        with self.assertRaises(ValueError):
            require_target("../en")


class TranscriptionAudioTest(unittest.TestCase):
    def test_loads_16k_mono_wav_without_pyav(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "audio.16k.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(b"\x00\x40" * 16000)
            audio = load_transcription_audio(path)
        self.assertEqual(audio.shape, (16000,))
        self.assertAlmostEqual(float(audio[0]), 0.5, places=4)


class MonoTest(unittest.TestCase):
    def test_mono_rebuilds_when_the_vocal_is_newer(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            vocal = directory / "vocals.wav"
            mono = directory / "audio.16k.wav"
            vocal.write_bytes(b"v")
            mono.write_bytes(b"m")
            os.utime(vocal, (1_000, 1_000))
            os.utime(mono, (2_000, 2_000))
            self.assertTrue(mono_is_current(vocal, mono))
            os.utime(vocal, (3_000, 3_000))
            self.assertFalse(mono_is_current(vocal, mono))


class CrispasrTest(unittest.TestCase):
    def test_mise_which_is_used_when_the_binary_is_not_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            binary = Path(raw) / "crispasr"
            binary.write_bytes(b"")

            def which(name: str) -> str | None:
                if name == "mise":
                    return "/usr/bin/mise"
                return None

            completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=f"{binary}\n", stderr="")
            with patch("yt2karaoke.separate.shutil.which", side_effect=which), patch(
                "yt2karaoke.separate.subprocess.run",
                return_value=completed,
            ) as run:
                self.assertEqual(resolve_crispasr(), binary)
            self.assertEqual(run.call_args.args[0][1:], ["which", "crispasr"])

    def test_missing_mise_tool_explains_the_install(self) -> None:
        def which(name: str) -> str | None:
            if name == "mise":
                return "/usr/bin/mise"
            return None

        completed = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="missing")
        with patch("yt2karaoke.separate.shutil.which", side_effect=which), patch(
            "yt2karaoke.separate.subprocess.run",
            return_value=completed,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "mise install"):
                resolve_crispasr()

    def test_separate_receives_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            playback = directory / "audio.wav"
            playback.write_bytes(b"wav")
            model = directory / "model.gguf"
            model.write_bytes(b"gguf")
            with patch("yt2karaoke.separate.resolve_crispasr", return_value=Path("/bin/crispasr")), patch(
                "yt2karaoke.separate.subprocess.run"
            ) as run:
                _run_crispasr(Path(os.path.relpath(model)), Path(os.path.relpath(playback)), directory)
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index("-f") + 1], str(playback.resolve()))
        self.assertEqual(argv[argv.index("-m") + 1], str(model.resolve()))
        self.assertEqual(argv[argv.index("--sep-output-dir") + 1], str(directory.resolve()))


class StemTest(unittest.TestCase):
    def test_separator_outputs_are_renamed_once(self) -> None:
        self.assertEqual(stem_output_names(PLAYBACK_NAME), ("audio_vocals.wav", "audio_other.wav"))
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            (directory / PLAYBACK_NAME).write_bytes(b"mix")
            calls: list[str] = []

            def runner(model: Path, playback: Path, folder: Path) -> None:
                calls.append(playback.name)
                self.assertEqual(model.name, "weights.gguf")
                (folder / "audio_vocals.wav").write_bytes(b"v")
                (folder / "audio_other.wav").write_bytes(b"i")

            ensure_stems(directory, model_path=Path("weights.gguf"), runner=runner)
            ensure_stems(directory, model_path=Path("weights.gguf"), runner=runner)
            self.assertEqual(calls, [PLAYBACK_NAME])
            self.assertEqual((directory / "vocals.wav").read_bytes(), b"v")
            self.assertEqual((directory / "instrumental.wav").read_bytes(), b"i")
