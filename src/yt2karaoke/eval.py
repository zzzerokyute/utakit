"""Evaluate a song directory against reference lyric/romanization/translation files."""

from __future__ import annotations

import array
import json
import math
import re
import sys
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from yt2karaoke.song import RECORD_NAME, TRANSCRIPTION_NAME, load_song

_PUNCT_RE = re.compile(r"[\s「」『』()（）\[\]【】・、。,\.\?!！？\"'“”\-~〜…]+")
_SECTION_RE = re.compile(r"^\[[^\]]+\]$")


@dataclass(frozen=True)
class VocalGap:
    start: float
    end: float
    rms: float


@dataclass(frozen=True)
class EvalReport:
    lyric_similarity: float | None
    ref_chars: int
    hyp_chars: int
    uncovered_vocal_seconds: float
    uncovered_gaps: tuple[VocalGap, ...]
    zero_duration_count: int
    non_monotonic_count: int
    cross_pause_anomaly_count: int
    romanization_similarity: float | None
    translation_similarity: float | None
    max_ngram_repeat: int


def _normalize_text(text: str) -> str:
    return _PUNCT_RE.sub("", text).lower()


def _read_reference_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or _SECTION_RE.match(stripped):
            continue
        lines.append(stripped)
    return lines


def find_uncovered_vocal_gaps(
    wav_path: Path,
    intervals: list[tuple[float, float]],
    *,
    min_gap: float = 2.0,
    rms_threshold: float = 0.03,
) -> tuple[float, tuple[VocalGap, ...]]:
    if not wav_path.is_file():
        return 0.0, ()
    with wave.open(str(wav_path), "rb") as handle:
        sr = handle.getframerate()
        n_frames = handle.getnframes()
        samples = array.array("h")
        samples.frombytes(handle.readframes(n_frames))
    duration = len(samples) / sr if sr else 0.0
    if duration <= 0.0:
        return 0.0, ()

    sorted_iv = sorted(intervals)
    candidates: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in sorted_iv:
        if start - cursor >= min_gap:
            candidates.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= min_gap:
        candidates.append((cursor, duration))

    gaps: list[VocalGap] = []
    uncovered_sec = 0.0
    for g_start, g_end in candidates:
        active_windows = 0
        rms_sum = 0.0
        t = g_start
        while t + 0.5 <= g_end:
            w_end = min(t + 1.0, g_end)
            i0 = max(0, int(t * sr))
            i1 = min(len(samples), int(w_end * sr))
            if i1 > i0:
                seg = samples[i0:i1]
                rms = math.sqrt(sum(x * x for x in seg) / len(seg)) / 32768.0
                if rms >= rms_threshold:
                    active_windows += 1
                    rms_sum += rms
            t += 1.0
        if active_windows > 0:
            uncovered_sec += float(active_windows)
            gaps.append(VocalGap(start=g_start, end=g_end, rms=rms_sum / active_windows))
    return uncovered_sec, tuple(gaps)


def max_repeated_ngram(text: str, n: int = 3) -> int:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    if len(tokens) < n:
        return 0
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return max(counts.values(), default=0)


def count_timestamp_anomalies(words: list[tuple[str, float, float]]) -> tuple[int, int, int]:
    zero_dur = 0
    non_mono = 0
    cross_pause = 0
    for i, (text, start, end) in enumerate(words):
        if end - start <= 0.02:
            zero_dur += 1
        if i > 0:
            prev_end = words[i - 1][2]
            if start < prev_end - 1e-6:
                non_mono += 1
            if i + 1 < len(words):
                next_start = words[i + 1][1]
                gap_before = start - prev_end
                gap_after = next_start - end
                if len(text) == 1 and gap_before < 0.1 and gap_after >= 1.5:
                    cross_pause += 1
    return zero_dur, non_mono, cross_pause


def _extract_fields(song_dir: Path) -> tuple[str, list[tuple[str, float, float]], str, str, str]:
    record_path = song_dir / RECORD_NAME
    raw = json.loads(record_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") == 2:
        song = load_song(record_path)
        words_meta = [(w.word, w.start, w.end) for line in song.lines for w in line.words]
        hyp_text = "".join(line.text for line in song.lines)
        hyp_rom = "".join(line.romanized or "" for line in song.lines)
        hyp_en = " ".join(dict(line.translation).get("en", "") for line in song.lines).strip()
        wav_name = song.files.transcription or TRANSCRIPTION_NAME
        return hyp_text, words_meta, hyp_rom, hyp_en, wav_name

    # Legacy v1 fallback for comparing old .data/WHdGjadvqlM/song.json
    transcript = raw.get("transcript", [])
    words_meta = [(w["word"], float(w["start"]), float(w["end"])) for w in transcript]
    hyp_text = "".join(w["word"] for w in transcript)
    hyp_rom = "".join((w.get("romanized") or w.get("pronunciation") or "") for w in transcript)
    hyp_en = (raw.get("translation") or {}).get("en", "")
    wav_name = (raw.get("files") or {}).get("transcription") or TRANSCRIPTION_NAME
    return hyp_text, words_meta, hyp_rom, hyp_en, wav_name


def evaluate_song(song_dir: Path, ref_dir: Path) -> EvalReport:
    hyp_text, words_meta, hyp_rom, hyp_en, wav_name = _extract_fields(song_dir)
    intervals = [(s, e) for _, s, e in words_meta]

    ref_lyrics = _read_reference_lines(ref_dir / "lyrics.txt")
    if ref_lyrics:
        ref_norm = _normalize_text("".join(ref_lyrics))
        hyp_norm = _normalize_text(hyp_text)
        lyric_sim = SequenceMatcher(None, ref_norm, hyp_norm).ratio()
        ref_chars = len(ref_norm)
        hyp_chars = len(hyp_norm)
    else:
        lyric_sim = None
        ref_chars = 0
        hyp_chars = len(_normalize_text(hyp_text))

    wav_path = song_dir / wav_name
    uncovered_sec, gaps = find_uncovered_vocal_gaps(wav_path, intervals)
    zero_dur, non_mono, cross_pause = count_timestamp_anomalies(words_meta)

    ref_rom = _read_reference_lines(ref_dir / "romanized.txt")
    rom_sim: float | None = None
    if ref_rom:
        hyp_rom_norm = _normalize_text(hyp_rom)
        if hyp_rom_norm:
            rom_sim = SequenceMatcher(None, _normalize_text("".join(ref_rom)), hyp_rom_norm).ratio()

    ref_en = _read_reference_lines(ref_dir / "en.txt")
    trans_sim: float | None = None
    if ref_en and hyp_en:
        trans_sim = SequenceMatcher(
            None, _normalize_text(" ".join(ref_en)), _normalize_text(hyp_en)
        ).ratio()
    ngram_repeat = max_repeated_ngram(hyp_en, n=3) if hyp_en else 0

    return EvalReport(
        lyric_similarity=lyric_sim,
        ref_chars=ref_chars,
        hyp_chars=hyp_chars,
        uncovered_vocal_seconds=uncovered_sec,
        uncovered_gaps=gaps,
        zero_duration_count=zero_dur,
        non_monotonic_count=non_mono,
        cross_pause_anomaly_count=cross_pause,
        romanization_similarity=rom_sim,
        translation_similarity=trans_sim,
        max_ngram_repeat=ngram_repeat,
    )


def format_report(report: EvalReport) -> str:
    lines = []
    if report.lyric_similarity is not None:
        lines.append(
            f"Lyric similarity : {report.lyric_similarity:.3f} (ref={report.ref_chars}, hyp={report.hyp_chars})"
        )
    lines.append(
        f"Uncovered vocals : {report.uncovered_vocal_seconds:.1f}s ({len(report.uncovered_gaps)} gaps)"
    )
    for g in report.uncovered_gaps:
        lines.append(f"  gap {g.start:6.2f}s - {g.end:6.2f}s (rms={g.rms:.4f})")
    lines.append(
        f"Timestamps       : zero_dur={report.zero_duration_count}, non_mono={report.non_monotonic_count}, cross_pause={report.cross_pause_anomaly_count}"
    )
    if report.romanization_similarity is not None:
        lines.append(f"Romanization sim : {report.romanization_similarity:.3f}")
    if report.translation_similarity is not None:
        lines.append(
            f"Translation sim  : {report.translation_similarity:.3f} (max_3gram_repeat={report.max_ngram_repeat})"
        )
    else:
        lines.append(f"Translation 3gram: max_repeat={report.max_ngram_repeat}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -m yt2karaoke.eval <song_dir> <ref_dir>", file=sys.stderr)
        return 2
    report = evaluate_song(Path(args[0]), Path(args[1]))
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
