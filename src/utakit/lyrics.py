"""Lyrics acquisition from local files, LRCLIB, or Whisper ASR fallback."""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from utakit.romanize import is_unspaced_language
from utakit.song import TimedWord
from utakit.transcribe import detect_language, transcribe

_LRC_TAG_RE = re.compile(r"^\[([a-zA-Z]+):(.*)\]$")
_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_SECTION_RE = re.compile(
    r"^\[((?:intro|verse|pre-?chorus|chorus|post-?chorus|bridge|outro|refrain|hook|interlude|solo|instrumental)(?:\s*\d*)?)\]$",
    re.IGNORECASE,
)
_BRACKET_ONLY_RE = re.compile(r"^\[[^\]]+\]$")
_CREDIT_LINE_RE = re.compile(
    r"^(?:作詞|作曲|編曲|作词|作曲|编曲|lyrics?\s*by|music\s*by|arranged\s*by|vocal|mix|mastering)\s*[:：]",
    re.IGNORECASE,
)
_CLAUSE_END_CHARS = set("。！？!?、,…")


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
    normalized = unicodedata.normalize("NFKC", text)
    kana = 0
    hangul = 0
    cjk = 0
    letters = 0
    for ch in normalized:
        if "\u3040" <= ch <= "\u30ff":
            kana += 1
            letters += 1
        elif "\uac00" <= ch <= "\ud7af":
            hangul += 1
            letters += 1
        elif "\u4e00" <= ch <= "\u9fff":
            cjk += 1
            letters += 1
        elif ch.isalpha():
            letters += 1
    if letters == 0:
        return None
    if kana / letters >= 0.15:
        return "ja"
    if hangul / letters >= 0.15:
        return "ko"
    if cjk / letters >= 0.15 and kana / letters < 0.05 and hangul / letters < 0.05:
        return "zh"
    return None


def script_matches_language(text: str, language: str) -> bool:
    lang = language.strip().lower()
    if lang in ("ja", "ko"):
        return detect_language_from_text(text) == lang
    if lang in ("zh", "yue"):
        return detect_language_from_text(text) == "zh"
    return True


def _parse_lrc_timestamp(match: re.Match[str]) -> float:
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    frac_raw = match.group(3) or "0"
    frac = int(frac_raw) / (10 ** len(frac_raw))
    return round(minutes * 60.0 + seconds + frac, 3)


def parse_lyrics_text(raw: str) -> tuple[LyricDraft, ...]:
    normalized = unicodedata.normalize("NFKC", raw)
    drafts: list[LyricDraft] = []
    current_section: str | None = None
    for raw_line in normalized.splitlines():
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
            if not text or _CREDIT_LINE_RE.match(text):
                continue
            for m in times:
                drafts.append(LyricDraft(text=text, section=current_section, start=_parse_lrc_timestamp(m)))
            continue
        if _LRC_TAG_RE.match(line) or _BRACKET_ONLY_RE.match(line) or _CREDIT_LINE_RE.match(line):
            continue
        drafts.append(LyricDraft(text=line, section=current_section))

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
        headers={"User-Agent": "utakit/0.1 (https://github.com/zzzerokyute/utakit)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _record_text(record: dict) -> str:
    return (record.get("syncedLyrics") or record.get("plainLyrics") or "").strip()


def _normalize_match_text(text: str) -> str:
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


def _name_matches(expected: str, candidate: str) -> bool:
    exp_norm = _normalize_match_text(expected)
    cand_norm = _normalize_match_text(candidate)
    if not exp_norm or not cand_norm:
        return True
    if exp_norm in cand_norm or cand_norm in exp_norm:
        return True
    exp_tokens = {tok for tok in exp_norm.split() if len(tok) > 1}
    cand_tokens = {tok for tok in cand_norm.split() if len(tok) > 1}
    if not exp_tokens or not cand_tokens:
        return exp_norm == cand_norm
    overlap = len(exp_tokens & cand_tokens)
    return overlap / len(exp_tokens) >= 0.5


def _pick_lrclib_record(
    records: list[dict],
    duration: float | None,
    expected_language: str | None = None,
    *,
    title: str | None = None,
    artist: str | None = None,
) -> dict | None:
    usable = [r for r in records if isinstance(r, dict) and _record_text(r)]
    if not usable:
        return None
    if title:
        title_matched = [
            r for r in usable
            if not isinstance(r.get("trackName"), str)
            or not r["trackName"].strip()
            or _name_matches(title, r["trackName"])
        ]
        if not title_matched:
            return None
        usable = title_matched
    if artist:
        artist_matched = [
            r for r in usable
            if not isinstance(r.get("artistName"), str)
            or not r["artistName"].strip()
            or _name_matches(artist, r["artistName"])
        ]
        if artist_matched:
            usable = artist_matched
    if expected_language:
        usable = [r for r in usable if script_matches_language(_record_text(r), expected_language)]
        if not usable:
            return None
    else:
        native = [r for r in usable if detect_language_from_text(_record_text(r)) is not None]
        if native:
            usable = native

    if duration is not None:
        close = [
            r for r in usable
            if isinstance(r.get("duration"), (int, float)) and abs(float(r["duration"]) - duration) <= 15.0
        ]
        if close:
            usable = close
    synced = [r for r in usable if isinstance(r.get("syncedLyrics"), str) and r["syncedLyrics"].strip()]
    return synced[0] if synced else usable[0]


def fetch_lrclib_lyrics(
    title: str,
    artist: str | None,
    duration: float | None = None,
    *,
    expected_language: str | None = None,
    timeout: float = 10.0,
) -> tuple[LyricDraft, ...] | None:
    candidates: list[dict] = []
    try:
        if artist:
            params = {"track_name": title, "artist_name": artist}
            if duration is not None:
                params["duration"] = str(int(round(duration)))
            url = f"https://lrclib.net/api/get?{urllib.parse.urlencode(params)}"
            try:
                data = _lrclib_get_json(url, timeout=timeout)
                if isinstance(data, dict):
                    candidates.append(data)
            except urllib.error.HTTPError:
                pass

        query = f"{artist} {title}".strip() if artist else title
        search_url = f"https://lrclib.net/api/search?{urllib.parse.urlencode({'q': query})}"
        results = _lrclib_get_json(search_url, timeout=timeout)
        if isinstance(results, list):
            candidates.extend(r for r in results if isinstance(r, dict))

        picked = _pick_lrclib_record(
            candidates,
            duration,
            expected_language=expected_language,
            title=title,
            artist=artist,
        )
        if picked:
            parsed = parse_lyrics_text(_record_text(picked))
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
    pause_threshold: float = 0.45,
    max_chars: int = 18,
) -> tuple[LyricDraft, ...]:
    if not words:
        return ()
    unspaced = is_unspaced_language(language)
    limit = max_chars if unspaced else 48
    min_punct_len = 6 if unspaced else 16
    break_set = set(segment_breaks)

    groups: list[list[TimedWord]] = [[words[0]]]
    for idx in range(1, len(words)):
        w = words[idx]
        prev = words[idx - 1]
        gap = w.start - prev.end
        cur_len = sum(len(x.word) for x in groups[-1]) + (0 if unspaced else len(groups[-1]))
        prev_ends_clause = bool(prev.word) and prev.word[-1] in _CLAUSE_END_CHARS and cur_len >= min_punct_len
        if gap >= pause_threshold or idx in break_set or cur_len >= limit or prev_ends_clause:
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
        audio_lang, audio_prob = detect_language(wav_file)
        lrclib_drafts = fetch_lrclib_lyrics(
            title,
            artist,
            duration,
            expected_language=audio_lang,
        )
        if lrclib_drafts:
            return AcquiredLyrics(
                lines=lrclib_drafts,
                source="lrclib",
                language=audio_lang,
                language_probability=audio_prob,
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
