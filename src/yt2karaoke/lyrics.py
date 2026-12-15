"""Lyrics acquisition from local files, LRCLIB, or Whisper ASR fallback."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from yt2karaoke.romanize import is_unspaced_language
from yt2karaoke.song import TimedWord
from yt2karaoke.transcribe import detect_language, transcribe

_LRC_TAG_RE = re.compile(r"^\[([a-zA-Z]+):(.*)\]$")
_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_SECTION_RE = re.compile(
    r"^\[((?:intro|verse|pre-?chorus|chorus|post-?chorus|bridge|outro|refrain|hook|interlude|solo|instrumental)(?:\s*\d*)?)\]$",
    re.IGNORECASE,
)
_BRACKET_ONLY_RE = re.compile(r"^\[[^\]]+\]$")


@dataclass(frozen=True)
class LyricDraft:
    text: str
    section: str | None = None
    start: float | None = None
    end: float | None = None


@dataclass(frozen=True)
class AcquiredLyrics:
    lines: tuple[LyricDraft, ...]
    source: str
    language: str
    language_probability: float
    asr_words: tuple[TimedWord, ...] = ()


def detect_language_from_text(text: str) -> str | None:
    if any("\u3040" <= ch <= "\u30ff" for ch in text):
        return "ja"
    if any("\uac00" <= ch <= "\ud7af" for ch in text):
        return "ko"
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    return None


def _parse_lrc_timestamp(match: re.Match[str]) -> float:
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    frac_raw = match.group(3) or "0"
    frac = int(frac_raw) / (10 ** len(frac_raw))
    return round(minutes * 60.0 + seconds + frac, 3)


def parse_lyrics_text(raw: str) -> tuple[LyricDraft, ...]:
    drafts: list[LyricDraft] = []
    current_section: str | None = None
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        sec_match = _SECTION_RE.match(line)
        if sec_match:
            current_section = sec_match.group(1).strip()
            continue
        times = list(_LRC_TIME_RE.finditer(line))
        if times:
            text = _LRC_TIME_RE.sub("", line).strip()
            if not text:
                continue
            for m in times:
                drafts.append(LyricDraft(text=text, section=current_section, start=_parse_lrc_timestamp(m)))
            continue
        if _LRC_TAG_RE.match(line) or _BRACKET_ONLY_RE.match(line):
            continue
        drafts.append(LyricDraft(text=line, section=current_section))

    # If synced LRC lines exist, sort by start and fill end timestamps from next start
    if drafts and any(d.start is not None for d in drafts):
        synced = [d for d in drafts if d.start is not None]
        synced.sort(key=lambda d: d.start or 0.0)
        filled: list[LyricDraft] = []
        for i, d in enumerate(synced):
            end = synced[i + 1].start if i + 1 < len(synced) else None
            filled.append(LyricDraft(text=d.text, section=d.section, start=d.start, end=end))
        return tuple(filled)
    return tuple(drafts)


def _lrclib_get_json(url: str, *, timeout: float) -> object:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "yt2karaoke/0.1 (https://github.com/zzzerokyute/yt2karaoke)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _pick_lrclib_record(records: list[dict], duration: float | None) -> dict | None:
    usable = [r for r in records if isinstance(r, dict) and (r.get("syncedLyrics") or r.get("plainLyrics"))]
    if not usable:
        return None
    if duration is not None:
        close = [
            r for r in usable
            if isinstance(r.get("duration"), (int, float)) and abs(float(r["duration"]) - duration) <= 15.0
        ]
        if close:
            usable = close
    # Prefer records with syncedLyrics
    synced = [r for r in usable if isinstance(r.get("syncedLyrics"), str) and r["syncedLyrics"].strip()]
    return synced[0] if synced else usable[0]


def fetch_lrclib_lyrics(
    title: str,
    artist: str | None,
    duration: float | None = None,
    *,
    timeout: float = 10.0,
) -> tuple[LyricDraft, ...] | None:
    try:
        if artist:
            params = {"track_name": title, "artist_name": artist}
            if duration is not None:
                params["duration"] = str(int(round(duration)))
            url = f"https://lrclib.net/api/get?{urllib.parse.urlencode(params)}"
            try:
                data = _lrclib_get_json(url, timeout=timeout)
                if isinstance(data, dict):
                    picked = _pick_lrclib_record([data], duration)
                    if picked:
                        raw = picked.get("syncedLyrics") or picked.get("plainLyrics") or ""
                        parsed = parse_lyrics_text(raw)
                        if parsed:
                            return parsed
            except urllib.error.HTTPError:
                pass

        query = f"{artist} {title}".strip() if artist else title
        search_url = f"https://lrclib.net/api/search?{urllib.parse.urlencode({'q': query})}"
        results = _lrclib_get_json(search_url, timeout=timeout)
        if isinstance(results, list):
            picked = _pick_lrclib_record(results, duration)
            if picked:
                raw = picked.get("syncedLyrics") or picked.get("plainLyrics") or ""
                parsed = parse_lyrics_text(raw)
                if parsed:
                    return parsed
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError):
        return None
    return None


def segment_asr_words(
    words: tuple[TimedWord, ...],
    language: str | None,
    *,
    segment_breaks: tuple[int, ...] = (),
    pause_threshold: float = 0.65,
    max_chars: int = 28,
) -> tuple[LyricDraft, ...]:
    if not words:
        return ()
    unspaced = is_unspaced_language(language)
    limit = max_chars if unspaced else 60
    break_set = set(segment_breaks)

    groups: list[list[TimedWord]] = [[words[0]]]
    for idx in range(1, len(words)):
        w = words[idx]
        prev = words[idx - 1]
        gap = w.start - prev.end
        cur_len = sum(len(x.word) for x in groups[-1]) + (0 if unspaced else len(groups[-1]))
        if gap >= pause_threshold or idx in break_set or cur_len >= limit:
            groups.append([w])
        else:
            groups[-1].append(w)

    joiner = "" if unspaced else " "
    return tuple(
        LyricDraft(
            text=joiner.join(w.word for w in g),
            start=g[0].start,
            end=g[-1].end,
        )
        for g in groups
    )


def acquire_lyrics(
    wav_file: Path,
    *,
    title: str,
    artist: str | None = None,
    duration: float | None = None,
    lyrics_file: Path | None = None,
    fetch_lyrics: bool = True,
) -> AcquiredLyrics:
    if lyrics_file is not None:
        drafts = parse_lyrics_text(lyrics_file.read_text(encoding="utf-8"))
        if not drafts:
            raise ValueError(f"no lyrics found in {lyrics_file}")
        text_lang = detect_language_from_text("\n".join(d.text for d in drafts))
        if text_lang:
            return AcquiredLyrics(lines=drafts, source="file", language=text_lang, language_probability=1.0)
        lang, prob = detect_language(wav_file)
        return AcquiredLyrics(lines=drafts, source="file", language=lang, language_probability=prob)

    if fetch_lyrics:
        lrclib_drafts = fetch_lrclib_lyrics(title, artist, duration)
        if lrclib_drafts:
            text_lang = detect_language_from_text("\n".join(d.text for d in lrclib_drafts))
            if text_lang:
                return AcquiredLyrics(
                    lines=lrclib_drafts,
                    source="lrclib",
                    language=text_lang,
                    language_probability=1.0,
                )
            lang, prob = detect_language(wav_file)
            return AcquiredLyrics(
                lines=lrclib_drafts,
                source="lrclib",
                language=lang,
                language_probability=prob,
            )

    transcript = transcribe(wav_file)
    drafts = segment_asr_words(
        transcript.words,
        transcript.language,
        segment_breaks=transcript.segment_breaks,
    )
    return AcquiredLyrics(
        lines=drafts,
        source="asr",
        language=transcript.language,
        language_probability=transcript.language_probability,
        asr_words=transcript.words,
    )
