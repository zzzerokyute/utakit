"""Word timestamps from the 16 kHz mono wav."""

from __future__ import annotations

from pathlib import Path

from yt2karaoke.song import TimedWord

MODEL_NAME = "deepdml/faster-whisper-large-v3-turbo-ct2"


def transcribe(wav_file: Path) -> tuple[TimedWord, ...]:
    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(str(wav_file), vad_filter=True, word_timestamps=True)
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
    return tuple(words)
