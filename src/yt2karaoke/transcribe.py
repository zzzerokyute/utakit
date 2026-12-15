"""Word timestamps and the detected language from the 16 kHz mono vocal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from yt2karaoke.song import TimedWord

MODEL_NAME = "deepdml/faster-whisper-large-v3-turbo-ct2"


@dataclass(frozen=True)
class Transcript:
    words: tuple[TimedWord, ...]
    language: str
    language_probability: float


def load_transcription_audio(wav_file: Path):
    import numpy as np
    import wave

    with wave.open(str(wav_file), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if channels != 1 or rate != 16000 or width != 2:
        raise ValueError(
            f"{wav_file.name} must be 16 kHz mono 16-bit wav, got {channels} ch, {rate} Hz, {width * 8}-bit"
        )
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def transcribe(wav_file: Path) -> Transcript:
    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL_NAME, device="mps", compute_type="int8_bfloat16")
    audio = load_transcription_audio(wav_file)
    segments, info = model.transcribe(audio, vad_filter=True, word_timestamps=True)
    words: list[TimedWord] = []
    for segment in segments:
        segment_words = getattr(segment, "words", None)
        if segment_words:
            for token in segment_words:
                text = (token.word or "").strip()
                if text:
                    words.append(TimedWord(word=text, start=float(token.start), end=float(token.end)))
            continue
        text = (segment.text or "").strip()
        if text:
            words.append(TimedWord(word=text, start=float(segment.start), end=float(segment.end)))
    language = getattr(info, "language", None)
    probability = getattr(info, "language_probability", None)
    if not isinstance(language, str) or not language.strip():
        raise ValueError("missing language")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("missing language probability")
    return Transcript(words=tuple(words), language=language.strip().lower(), language_probability=float(probability))
