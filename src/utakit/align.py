"""CTC forced alignment of lyric lines and words against 16 kHz mono vocals."""

from __future__ import annotations

import functools
from difflib import SequenceMatcher
from pathlib import Path

from utakit.lyrics import LyricDraft
from utakit.romanize import align_text_for_ctc, format_line_romanized, tokenize_and_romanize_line
from utakit.runtime import detect_torch_device
from utakit.song import LyricLine, TimedWord
from utakit.transcribe import load_transcription_audio


def _prepare_line_words(
    drafts: tuple[LyricDraft, ...],
    language: str | None,
) -> list[list[tuple[str, str | None, str | None, str]]]:
    prepared: list[list[tuple[str, str | None, str | None, str]]] = []
    for draft in drafts:
        entries = tokenize_and_romanize_line(draft.text, language)
        line_items: list[tuple[str, str | None, str | None, str]] = []
        for surface, rom, ipa in entries:
            ctc_text = align_text_for_ctc(
                TimedWord(surface, 0.0, 0.0, romanized=rom, ipa=ipa),
                language,
            )
            line_items.append((surface, rom, ipa, ctc_text))
        prepared.append(line_items)
    return prepared


def _interpolate_line_words(
    items: list[tuple[str, str | None, str | None, str]],
    start: float,
    end: float,
) -> tuple[TimedWord, ...]:
    if not items:
        return ()
    span = max(0.05 * len(items), end - start)
    weights = [max(1, len(item[3] or item[0])) for item in items]
    total = sum(weights)
    cursor = start
    words: list[TimedWord] = []
    for idx, (surface, rom, ipa, _) in enumerate(items):
        w_end = start + span if idx == len(items) - 1 else cursor + span * (weights[idx] / total)
        words.append(
            TimedWord(
                word=surface,
                start=round(cursor, 3),
                end=round(max(cursor + 0.03, w_end), 3),
                romanized=rom,
                ipa=ipa,
            )
        )
        cursor = words[-1].end
    return tuple(words)


def _spans_to_words(
    items: list[tuple[str, str | None, str | None, str]],
    token_spans: list[list[tuple[int, int]]],
    frame_duration: float,
    frame_offset: int,
    fallback_start: float,
    fallback_end: float,
) -> tuple[TimedWord, ...]:
    if not items:
        return ()
    # Map each item with non-empty ctc_text to its (start, end) seconds from token_spans
    raw_times: list[tuple[float, float] | None] = []
    span_idx = 0
    for _, _, _, ctc_text in items:
        if ctc_text and span_idx < len(token_spans) and token_spans[span_idx]:
            spans = token_spans[span_idx]
            s = (frame_offset + spans[0][0]) * frame_duration
            e = (frame_offset + spans[-1][1]) * frame_duration
            raw_times.append((s, max(s + 0.03, e)))
            span_idx += 1
        else:
            if ctc_text:
                span_idx += 1
            raw_times.append(None)

    # Fill any missing (non-CTC) items by interpolating between neighbors
    words: list[TimedWord] = []
    for idx, (surface, rom, ipa, _) in enumerate(items):
        t = raw_times[idx]
        if t is None:
            prev_end = words[-1].end if words else fallback_start
            next_start = fallback_end
            for nxt_t in raw_times[idx + 1 :]:
                if nxt_t is not None:
                    next_start = nxt_t[0]
                    break
            s = prev_end
            e = max(s + 0.05, min(next_start, s + 0.3))
        else:
            s, e = t
            if words and s < words[-1].end:
                s = words[-1].end
                e = max(s + 0.03, e)
        words.append(
            TimedWord(
                word=surface,
                start=round(s, 3),
                end=round(e, 3),
                romanized=rom,
                ipa=ipa,
            )
        )
    return tuple(words)


def align_emissions(
    drafts: tuple[LyricDraft, ...],
    prepared: list[list[tuple[str, str | None, str | None, str]]],
    emission,
    tokenizer,
    aligner,
    audio_duration: float,
    *,
    use_windows: bool = False,
) -> tuple[LyricLine, ...]:
    num_frames = int(emission.shape[1])
    if num_frames <= 0 or audio_duration <= 0.0:
        return ()
    frame_duration = audio_duration / num_frames

    windowed = use_windows and bool(drafts) and all(d.start is not None for d in drafts)
    lines: list[LyricLine] = []

    if windowed:
        for i, draft in enumerate(drafts):
            items = prepared[i]
            if not items:
                continue
            w_start = max(0.0, (draft.start or 0.0) - 0.5)
            raw_end = draft.end if draft.end is not None else audio_duration
            w_end = min(audio_duration, max(w_start + 0.5, raw_end + 0.5))
            f0 = max(0, min(num_frames - 1, int(w_start / frame_duration)))
            f1 = max(f0 + 1, min(num_frames, int(w_end / frame_duration)))
            ctc_words = [it[3] for it in items if it[3]]
            if ctc_words and (f1 - f0) >= len("".join(ctc_words)):
                tokens = tokenizer(ctc_words)
                aligned = aligner(emission[0, f0:f1], tokens)
                span_pairs = [[(sp.start, sp.end) for sp in word_spans] for word_spans in aligned]
                words = _spans_to_words(
                    items, span_pairs, frame_duration, f0, draft.start or 0.0, raw_end
                )
            else:
                words = _interpolate_line_words(items, draft.start or 0.0, raw_end)
            lines.append(
                LyricLine(
                    text=draft.text,
                    start=words[0].start,
                    end=words[-1].end,
                    words=words,
                    romanized=format_line_romanized(words, original_text=draft.text),
                    section=draft.section,
                )
            )
        return tuple(lines)

    # Full-track CTC forced alignment
    all_ctc = [it[3] for line_items in prepared for it in line_items if it[3]]
    if not all_ctc:
        return align_lines_fallback(drafts, (), None, audio_duration)
    tokens = tokenizer(all_ctc)
    aligned = aligner(emission[0], tokens)
    all_spans = [[(sp.start, sp.end) for sp in word_spans] for word_spans in aligned]

    cursor = 0
    for i, draft in enumerate(drafts):
        items = prepared[i]
        if not items:
            continue
        ctc_count = sum(1 for it in items if it[3])
        line_spans = all_spans[cursor : cursor + ctc_count]
        cursor += ctc_count
        fb_start = lines[-1].end if lines else 0.0
        words = _spans_to_words(items, line_spans, frame_duration, 0, fb_start, audio_duration)
        if words:
            lines.append(
                LyricLine(
                    text=draft.text,
                    start=words[0].start,
                    end=words[-1].end,
                    words=words,
                    romanized=format_line_romanized(words, original_text=draft.text),
                    section=draft.section,
                )
            )
    return tuple(lines)


@functools.lru_cache(maxsize=1)
def _load_aligner_bundle(device_name: str):
    import torch
    from torchaudio.pipelines import MMS_FA as bundle

    device = torch.device(device_name)
    model = bundle.get_model().to(device)
    model.eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    return model, tokenizer, aligner


def align_lines_ctc(
    drafts: tuple[LyricDraft, ...],
    wav_file: Path,
    language: str | None,
) -> tuple[LyricLine, ...]:
    if not drafts:
        return ()
    import torch

    audio = load_transcription_audio(wav_file)
    audio_duration = len(audio) / 16000.0
    prepared = _prepare_line_words(drafts, language)

    device_name = detect_torch_device()
    model, tokenizer, aligner = _load_aligner_bundle(device_name)
    device = torch.device(device_name)
    waveform = torch.from_numpy(audio).unsqueeze(0).to(device)
    with torch.inference_mode():
        emission, _ = model(waveform)
    emission = emission.cpu()

    return align_emissions(drafts, prepared, emission, tokenizer, aligner, audio_duration)


def align_lines_fallback(
    drafts: tuple[LyricDraft, ...],
    asr_words: tuple[TimedWord, ...],
    language: str | None,
    duration: float,
) -> tuple[LyricLine, ...]:
    if not drafts:
        return ()
    prepared = _prepare_line_words(drafts, language)
    flat_items = [(li, wi, it) for li, items in enumerate(prepared) for wi, it in enumerate(items)]
    if not flat_items:
        return ()

    n = len(flat_items)
    times: list[tuple[float, float] | None] = [None] * n
    if asr_words:
        ref_str = "".join(it[0] for _, _, it in flat_items)
        asr_str = "".join(w.word for w in asr_words)
        # Build char-to-index maps
        ref_to_item: list[int] = []
        for idx, (_, _, it) in enumerate(flat_items):
            ref_to_item.extend([idx] * len(it[0]))
        asr_to_word: list[int] = []
        for w_idx, w in enumerate(asr_words):
            asr_to_word.extend([w_idx] * len(w.word))

        sm = SequenceMatcher(None, ref_str, asr_str, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal" and i2 > i1 and j2 > j1:
                r_items = ref_to_item[i1:i2]
                a_words = asr_to_word[j1:j2]
                first_r, last_r = r_items[0], r_items[-1]
                first_a, last_a = a_words[0], a_words[-1]
                t0 = asr_words[first_a].start
                t1 = asr_words[last_a].end
                span = max(0.05, t1 - t0)
                count = last_r - first_r + 1
                for k in range(count):
                    s = t0 + span * (k / count)
                    e = t0 + span * ((k + 1) / count)
                    times[first_r + k] = (round(s, 3), round(max(s + 0.03, e), 3))

    # Interpolate any missing anchors linearly across [0.0, duration]
    idx = 0
    while idx < n:
        if times[idx] is not None:
            idx += 1
            continue
        end_idx = idx
        while end_idx < n and times[end_idx] is None:
            end_idx += 1
        t_start = times[idx - 1][1] if idx > 0 and times[idx - 1] is not None else 0.0
        t_end = times[end_idx][0] if end_idx < n and times[end_idx] is not None else duration
        span = max(0.05 * (end_idx - idx), t_end - t_start)
        count = end_idx - idx
        for k in range(count):
            s = t_start + span * (k / count)
            e = t_start + span * ((k + 1) / count)
            times[idx + k] = (round(s, 3), round(max(s + 0.03, e), 3))
        idx = end_idx

    # Reconstruct LyricLines
    cursor = 0
    lines: list[LyricLine] = []
    for li, draft in enumerate(drafts):
        items = prepared[li]
        if not items:
            continue
        words: list[TimedWord] = []
        for surface, rom, ipa, _ in items:
            s, e = times[cursor]  # type: ignore[misc]
            cursor += 1
            words.append(TimedWord(word=surface, start=s, end=e, romanized=rom, ipa=ipa))
        w_tuple = tuple(words)
        lines.append(
            LyricLine(
                text=draft.text,
                start=w_tuple[0].start,
                end=w_tuple[-1].end,
                words=w_tuple,
                romanized=format_line_romanized(w_tuple, original_text=draft.text),
                section=draft.section,
            )
        )
    return tuple(lines)
