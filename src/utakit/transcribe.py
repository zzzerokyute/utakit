"""Word timestamps and the detected language from the 16 kHz mono vocal."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path

from utakit.runtime import detect_ct2_device
from utakit.song import TimedWord

MODEL_NAME = "deepdml/faster-whisper-large-v3-turbo-ct2"
_CJK_LANGUAGES = {"ja", "zh", "yue"}
_HALLUCINATION_RE = re.compile(
    r"(?:作詞|作曲|編曲|初音ミク|ご視聴ありがとう|チャンネル登録|高評価|お疲れ様でした|字幕|翻訳|thank you for watching|thanks for watching|please subscribe|amara\.org|subtitles by)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Transcript:
    words: tuple[TimedWord, ...]
    language: str
    language_probability: float
    segment_breaks: tuple[int, ...] = ()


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


def is_hallucination_text(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    return bool(_HALLUCINATION_RE.search(cleaned))


def segment_vocal_rms(audio, start: float, end: float, *, sr: int = 16000) -> float:
    import numpy as np

    i0 = max(0, int(start * sr))
    i1 = min(len(audio), int(end * sr))
    if i1 <= i0:
        return 0.0
    seg = audio[i0:i1]
    return float(np.sqrt(np.mean(seg * seg)))


def _extract_words(
    segments,
    *,
    offset: float = 0.0,
    audio=None,
    sr: int = 16000,
    min_rms: float = 0.012,
) -> tuple[list[TimedWord], list[int]]:
    words: list[TimedWord] = []
    segment_breaks: list[int] = []
    for segment in segments:
        seg_text = (getattr(segment, "text", "") or "").strip()
        if is_hallucination_text(seg_text):
            continue
        if audio is not None and segment_vocal_rms(audio, float(segment.start), float(segment.end), sr=sr) < min_rms:
            continue
        start_idx = len(words)
        segment_words = getattr(segment, "words", None)
        if segment_words:
            for token in segment_words:
                text = (token.word or "").strip()
                if text:
                    words.append(
                        TimedWord(
                            word=text,
                            start=round(float(token.start) + offset, 3),
                            end=round(float(token.end) + offset, 3),
                        )
                    )
        else:
            if seg_text:
                words.append(
                    TimedWord(
                        word=seg_text,
                        start=round(float(segment.start) + offset, 3),
                        end=round(float(segment.end) + offset, 3),
                    )
                )
        if len(words) > start_idx and start_idx > 0:
            segment_breaks.append(start_idx)
    return words, segment_breaks


def find_uncovered_vocal_spans(
    audio,
    words: list[TimedWord] | tuple[TimedWord, ...],
    *,
    sr: int = 16000,
    min_gap: float = 3.0,
    rms_threshold: float = 0.03,
) -> tuple[tuple[float, float], ...]:
    import numpy as np

    duration = len(audio) / sr if sr else 0.0
    if duration <= 0.0:
        return ()

    sorted_words = sorted(words, key=lambda w: (w.start, w.end))
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for w in sorted_words:
        if w.start - cursor >= min_gap:
            gaps.append((cursor, w.start))
        cursor = max(cursor, w.end)
    if duration - cursor >= min_gap:
        gaps.append((cursor, duration))

    spans: list[tuple[float, float]] = []
    for g_start, g_end in gaps:
        active_start: float | None = None
        active_end: float | None = None
        t = g_start
        while t + 0.5 <= g_end:
            w_end = min(t + 1.0, g_end)
            i0 = max(0, int(t * sr))
            i1 = min(len(audio), int(w_end * sr))
            seg = audio[i0:i1]
            rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
            if rms >= rms_threshold:
                if active_start is None:
                    active_start = t
                active_end = w_end
            else:
                if active_start is not None and active_end is not None and active_end - active_start >= min_gap:
                    spans.append((max(0.0, active_start - 0.5), min(duration, active_end + 0.5)))
                active_start = None
                active_end = None
            t += 1.0
        if active_start is not None and active_end is not None and active_end - active_start >= min_gap:
            spans.append((max(0.0, active_start - 0.5), min(duration, active_end + 0.5)))
    return tuple(spans)


def clean_timestamps(
    words: tuple[TimedWord, ...] | list[TimedWord],
    language: str | None = None,
) -> tuple[TimedWord, ...]:
    if not words:
        return ()
    items = list(words)
    lang = (language or "").strip().lower()

    # 1. Fix cross-pause drift: single CJK token stuck before a >=1.5s gap.
    if lang in _CJK_LANGUAGES and len(items) >= 3:
        for i in range(1, len(items) - 1):
            curr = items[i]
            prev = items[i - 1]
            nxt = items[i + 1]
            if len(curr.word) != 1:
                continue
            gap_before = curr.start - prev.end
            gap_after = nxt.start - curr.end
            if gap_before <= 0.15 and gap_after >= 1.5:
                dur = min(0.35, max(0.15, (nxt.start - prev.end) * 0.1))
                new_end = round(nxt.start, 3)
                new_start = round(max(prev.end, new_end - dur), 3)
                items[i] = TimedWord(
                    word=curr.word,
                    start=new_start,
                    end=new_end,
                    romanized=curr.romanized,
                    ipa=curr.ipa,
                )

    # 2. Repair zero-duration or near-zero-duration (<= 20ms) token pileups.
    i = 0
    while i < len(items):
        if items[i].end - items[i].start > 0.02:
            i += 1
            continue
        j = i
        while j + 1 < len(items) and items[j + 1].end - items[j + 1].start <= 0.02:
            j += 1
        count = j - i + 1
        span_start = items[i - 1].end if i > 0 else items[i].start
        span_end = items[j + 1].start if j + 1 < len(items) else max(items[j].end, span_start + 0.25 * count)
        min_needed = 0.08 * count
        if span_end - span_start < min_needed:
            need = min_needed - (span_end - span_start)
            if i > 0 and items[i - 1].end - items[i - 1].start > 0.3:
                avail = (items[i - 1].end - items[i - 1].start - 0.2) * 0.5
                take = min(need, avail)
                if take > 0:
                    prev = items[i - 1]
                    items[i - 1] = TimedWord(
                        word=prev.word,
                        start=prev.start,
                        end=round(prev.end - take, 3),
                        romanized=prev.romanized,
                        ipa=prev.ipa,
                    )
                    span_start = items[i - 1].end
                    need -= take
            if need > 0 and j + 1 < len(items) and items[j + 1].end - items[j + 1].start > 0.3:
                avail = (items[j + 1].end - items[j + 1].start - 0.2) * 0.5
                take = min(need, avail)
                if take > 0:
                    nxt = items[j + 1]
                    items[j + 1] = TimedWord(
                        word=nxt.word,
                        start=round(nxt.start + take, 3),
                        end=nxt.end,
                        romanized=nxt.romanized,
                        ipa=nxt.ipa,
                    )
                    span_end = items[j + 1].start
                    need -= take
            if span_end <= span_start:
                span_end = span_start + min_needed
        max_run_dur = 0.45 * count
        if span_end - span_start > max_run_dur:
            if j + 1 < len(items) and items[i].start > span_start + 0.5:
                span_start = max(span_start, items[i].start)
            span_end = min(span_end, span_start + max_run_dur)

        weights = [max(1, len(items[k].word)) for k in range(i, j + 1)]
        total_w = sum(weights)
        cursor = span_start
        total_dur = span_end - span_start
        for offset_idx, k in enumerate(range(i, j + 1)):
            frac = weights[offset_idx] / total_w
            w_end = span_end if k == j else round(cursor + total_dur * frac, 3)
            items[k] = TimedWord(
                word=items[k].word,
                start=round(cursor, 3),
                end=round(max(cursor + 0.03, w_end), 3),
                romanized=items[k].romanized,
                ipa=items[k].ipa,
            )
            cursor = items[k].end
        i = j + 1

    return tuple(items)


@functools.lru_cache(maxsize=1)
def _load_whisper_model():
    from faster_whisper import WhisperModel

    device, compute_type = detect_ct2_device()
    return WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)


def pick_vocal_active_slice(
    audio,
    *,
    sr: int = 16000,
    window_seconds: float = 30.0,
    rms_threshold: float = 0.02,
):
    import numpy as np

    win_len = int(window_seconds * sr)
    if len(audio) <= win_len:
        return audio

    step = sr
    start_idx = 0
    for i in range(0, len(audio) - sr, step):
        seg = audio[i : i + sr]
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
        if rms >= rms_threshold:
            start_idx = i
            break

    end_idx = min(len(audio), start_idx + win_len)
    if end_idx - start_idx < win_len:
        start_idx = max(0, len(audio) - win_len)
        end_idx = len(audio)
    return audio[start_idx:end_idx]


def detect_language(wav_file: Path) -> tuple[str, float]:
    model = _load_whisper_model()
    audio = load_transcription_audio(wav_file)
    sample = pick_vocal_active_slice(audio)
    _segments, info = model.transcribe(sample, vad_filter=False, word_timestamps=False)
    language = getattr(info, "language", None)
    probability = getattr(info, "language_probability", None)
    if not isinstance(language, str) or not language.strip():
        raise ValueError("missing language")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("missing language probability")
    return language.strip().lower(), float(probability)


def transcribe(wav_file: Path) -> Transcript:
    model = _load_whisper_model()
    audio = load_transcription_audio(wav_file)
    segments, info = model.transcribe(
        audio,
        beam_size=2,
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.75,
        compression_ratio_threshold=2.2,
        hallucination_silence_threshold=1.5,
    )
    words, segment_breaks = _extract_words(segments, audio=audio)
    language = getattr(info, "language", None)
    probability = getattr(info, "language_probability", None)
    if not isinstance(language, str) or not language.strip():
        raise ValueError("missing language")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("missing language probability")
    lang = language.strip().lower()

    uncovered = find_uncovered_vocal_spans(audio, words)
    if uncovered:
        existing_intervals = [(w.start, w.end) for w in words]
        recovered: list[TimedWord] = []
        for s0, s1 in uncovered:
            i0 = max(0, int(s0 * 16000))
            i1 = min(len(audio), int(s1 * 16000))
            if i1 <= i0:
                continue
            slice_segs, _ = model.transcribe(
                audio[i0:i1],
                language=lang,
                beam_size=2,
                vad_filter=False,
                word_timestamps=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.75,
                compression_ratio_threshold=2.2,
                hallucination_silence_threshold=1.5,
            )
            slice_words, _ = _extract_words(slice_segs, offset=s0, audio=audio[i0:i1])
            for rw in slice_words:
                if not any(es < rw.end and rw.start < ee for es, ee in existing_intervals):
                    recovered.append(rw)
        if recovered:
            words.extend(recovered)
            words.sort(key=lambda w: (w.start, w.end))
            segment_breaks = [
                idx for idx in range(1, len(words)) if words[idx].start - words[idx - 1].end >= 0.65
            ]

    cleaned = clean_timestamps(tuple(words), lang)
    return Transcript(
        words=cleaned,
        language=lang,
        language_probability=float(probability),
        segment_breaks=tuple(segment_breaks),
    )
