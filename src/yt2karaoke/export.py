"""Export Song v2 records to Enhanced LRC, SubStation Alpha (ASS), and WebVTT."""

from __future__ import annotations

from pathlib import Path

from yt2karaoke.romanize import is_unspaced_language
from yt2karaoke.song import Song

SUPPORTED_FORMATS = ("lrc", "ass", "vtt")


def _fmt_lrc_time(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    minutes, rem = divmod(total_cs, 6000)
    secs, cs = divmod(rem, 100)
    return f"{minutes:02d}:{secs:02d}.{cs:02d}"


def _fmt_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _fmt_vtt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def export_lrc(song: Song, *, translation_lang: str | None = None) -> str:
    out: list[str] = [f"[ti:{song.title}]"]
    if song.artist:
        out.append(f"[ar:{song.artist}]")
    if song.language:
        out.append(f"[la:{song.language}]")
    out.append("")

    joiner = "" if is_unspaced_language(song.language) else " "
    for line in song.lines:
        stamp = f"[{_fmt_lrc_time(line.start)}]"
        if line.words:
            parts = [f"<{_fmt_lrc_time(w.start)}>{w.word}" for w in line.words]
            out.append(f"{stamp}{joiner.join(parts)}")
        else:
            out.append(f"{stamp}{line.text}")
        if line.romanized and line.romanized.strip().lower() != line.text.strip().lower():
            out.append(f"{stamp}{line.romanized}")
        if translation_lang:
            trans = dict(line.translation).get(translation_lang)
            if trans and trans.strip().lower() != line.text.strip().lower():
                out.append(f"{stamp}{trans}")
    return "\n".join(out) + "\n"


def export_ass(song: Song, *, translation_lang: str | None = None) -> str:
    header = [
        "[Script Info]",
        f"Title: {song.title}",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Original,Arial,58,&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,140,1",
        "Style: Romanized,Arial,36,&H00E0E0E0,&H0000D7FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,95,1",
        "Style: Translation,Arial,34,&H00A8E6CF,&H0000D7FF,&H00000000,&H80000000,0,-1,0,0,100,100,0,0,1,2,1,2,40,40,45,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    joiner = "" if is_unspaced_language(song.language) else " "
    events: list[str] = []
    for line in song.lines:
        s_str = _fmt_ass_time(line.start)
        e_str = _fmt_ass_time(line.end)
        if line.words:
            k_parts: list[str] = []
            for idx, w in enumerate(line.words):
                next_start = line.words[idx + 1].start if idx + 1 < len(line.words) else line.end
                dur_cs = max(1, int(round((next_start - w.start) * 100)))
                suffix = joiner if idx + 1 < len(line.words) else ""
                k_parts.append(f"{{\\k{dur_cs}}}{w.word}{suffix}")
            kara_text = "".join(k_parts)
        else:
            dur_cs = max(1, int(round((line.end - line.start) * 100)))
            kara_text = f"{{\\k{dur_cs}}}{line.text}"
        events.append(f"Dialogue: 0,{s_str},{e_str},Original,,0,0,0,,{kara_text}")
        if line.romanized and line.romanized.strip().lower() != line.text.strip().lower():
            events.append(f"Dialogue: 0,{s_str},{e_str},Romanized,,0,0,0,,{line.romanized}")
        if translation_lang:
            trans = dict(line.translation).get(translation_lang)
            if trans and trans.strip().lower() != line.text.strip().lower():
                events.append(f"Dialogue: 0,{s_str},{e_str},Translation,,0,0,0,,{trans}")
    return "\n".join(header + events) + "\n"


def export_vtt(song: Song, *, translation_lang: str | None = None) -> str:
    cues: list[str] = ["WEBVTT", ""]
    for line in song.lines:
        cues.append(f"{_fmt_vtt_time(line.start)} --> {_fmt_vtt_time(line.end)}")
        cues.append(line.text)
        if line.romanized and line.romanized.strip().lower() != line.text.strip().lower():
            cues.append(line.romanized)
        if translation_lang:
            trans = dict(line.translation).get(translation_lang)
            if trans and trans.strip().lower() != line.text.strip().lower():
                cues.append(trans)
        cues.append("")
    return "\n".join(cues)


def write_exports(
    song: Song,
    directory: Path,
    formats: tuple[str, ...],
    *,
    translation_lang: str | None = None,
) -> tuple[Path, ...]:
    written: list[Path] = []
    for raw_fmt in formats:
        fmt = raw_fmt.strip().lower()
        if fmt == "lrc":
            content = export_lrc(song, translation_lang=translation_lang)
        elif fmt == "ass":
            content = export_ass(song, translation_lang=translation_lang)
        elif fmt == "vtt":
            content = export_vtt(song, translation_lang=translation_lang)
        else:
            raise ValueError(f"unsupported export format: {raw_fmt!r}")
        target = directory / f"lyrics.{fmt}"
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return tuple(written)
