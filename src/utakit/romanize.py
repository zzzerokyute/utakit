"""Full-line contextual word tokenization, human-readable romanization, and IPA."""

from __future__ import annotations

import functools
import re
import unicodedata

from utakit.song import LyricLine, TimedWord

_UNSPACED_LANGUAGES = {"ja", "zh", "yue", "th", "lo", "km", "my"}
_PUNCT_ONLY_RE = re.compile(r"^[\s「」『』()（）\[\]【】・、。,\.\?!！？\"'“”\-~〜…]+$")
_ASCII_CLEAN_RE = re.compile(r"[^a-z']")

_KATA_DIGRAPHS = {
    "キャ": "kya", "キュ": "kyu", "キョ": "kyo",
    "シャ": "sha", "シュ": "shu", "ショ": "sho",
    "チャ": "cha", "チュ": "chu", "チョ": "cho",
    "ニャ": "nya", "ニュ": "nyu", "ニョ": "nyo",
    "ヒャ": "hya", "ヒュ": "hyu", "ヒョ": "hyo",
    "ミャ": "mya", "ミュ": "myu", "ミョ": "myo",
    "リャ": "rya", "リュ": "ryu", "リョ": "ryo",
    "ギャ": "gya", "ギュ": "gyu", "ギョ": "gyo",
    "ジャ": "ja", "ジュ": "ju", "ジョ": "jo",
    "ビャ": "bya", "ビュ": "byu", "ビョ": "byo",
    "ピャ": "pya", "ピュ": "pyu", "ピョ": "pyo",
    "ファ": "fa", "フィ": "fi", "フェ": "fe", "フォ": "fo",
    "ティ": "ti", "ディ": "di", "トゥ": "tu", "ドゥ": "du",
    "ウィ": "wi", "ウェ": "we", "ウォ": "wo",
    "ヴァ": "va", "ヴィ": "vi", "ヴ": "vu", "ヴェ": "ve", "ヴォ": "vo",
    "チェ": "che", "シェ": "she", "ジェ": "je",
}

_KATA_MONOGRAPHS = {
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヲ": "o", "ン": "n",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o",
    "ャ": "ya", "ュ": "yu", "ョ": "yo",
}

_IPA_DIGRAPHS = {
    "キャ": "kʲa", "キュ": "kʲɯ", "キョ": "kʲo",
    "シャ": "ɕa", "シュ": "ɕɯ", "ショ": "ɕo",
    "チャ": "tɕa", "チュ": "tɕɯ", "チョ": "tɕo",
    "ニャ": "ɲa", "ニュ": "ɲɯ", "ニョ": "ɲo",
    "ヒャ": "ça", "ヒュ": "çɯ", "ヒョ": "ço",
    "ミャ": "mʲa", "ミュ": "mʲɯ", "ミョ": "mʲo",
    "リャ": "ɾʲa", "リュ": "ɾʲɯ", "リョ": "ɾʲo",
    "ギャ": "ɡʲa", "ギュ": "ɡʲɯ", "ギョ": "ɡʲo",
    "ジャ": "dʑa", "ジュ": "dʑɯ", "ジョ": "dʑo",
    "ビャ": "bʲa", "ビュ": "bʲɯ", "ビョ": "bʲo",
    "ピャ": "pʲa", "ピュ": "pʲɯ", "ピョ": "pʲo",
}

_IPA_MONOGRAPHS = {
    "ア": "a", "イ": "i", "ウ": "ɯ", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "kɯ", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "ɕi", "ス": "sɯ", "セ": "se", "ソ": "so",
    "タ": "ta", "チ": "tɕi", "ツ": "tsɯ", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ɲi", "ヌ": "nɯ", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "çi", "フ": "ɸɯ", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mʲi", "ム": "mɯ", "メ": "me", "モ": "mo",
    "ヤ": "ja", "ユ": "jɯ", "ヨ": "jo",
    "ラ": "ɾa", "リ": "ɾi", "ル": "ɾɯ", "レ": "ɾe", "ロ": "ɾo",
    "ワ": "ɰa", "ヲ": "o", "ン": "ɴ",
    "ガ": "ɡa", "ギ": "ɡi", "グ": "ɡɯ", "ゲ": "ɡe", "ゴ": "ɡo",
    "ザ": "za", "ジ": "dʑi", "ズ": "dzɯ", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "dʑi", "ヅ": "dzɯ", "デ": "de", "ド": "do",
    "バ": "ba", "ビ": "bʲi", "ブ": "bɯ", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pʲi", "プ": "pɯ", "ペ": "pe", "ポ": "po",
}

_HANGUL_INITIALS = (
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h",
)
_HANGUL_MEDIALS = (
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo",
    "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
)
_HANGUL_FINALS = (
    "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "l", "l",
    "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t",
)


def is_unspaced_language(language: str | None) -> bool:
    return (language or "").strip().lower() in _UNSPACED_LANGUAGES


@functools.lru_cache(maxsize=1)
def _ja_tagger():
    import fugashi

    return fugashi.Tagger()


def _to_katakana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return "".join(out)


def kata_to_romaji(text: str) -> str:
    kata = _to_katakana(text)
    out: list[str] = []
    i = 0
    geminate = False
    while i < len(kata):
        ch = kata[i]
        if ch == "ッ":
            geminate = True
            i += 1
            continue
        if ch == "ー":
            if out and out[-1] and out[-1][-1] in "aeiou":
                out.append(out[-1][-1])
            i += 1
            continue
        pair = kata[i : i + 2]
        mora = _KATA_DIGRAPHS.get(pair)
        step = 2 if mora else 1
        if mora is None:
            mora = _KATA_MONOGRAPHS.get(ch)
        if mora is None:
            geminate = False
            if not _PUNCT_ONLY_RE.match(ch):
                out.append(ch.lower())
            i += 1
            continue
        if geminate:
            if mora.startswith("ch"):
                out.append("t")
            elif mora[0] not in "aeioun":
                out.append(mora[0])
            geminate = False
        out.append(mora)
        i += step
    return "".join(out)


def kata_to_ipa(text: str) -> str:
    kata = _to_katakana(text)
    out: list[str] = []
    i = 0
    geminate = False
    while i < len(kata):
        ch = kata[i]
        if ch == "ッ":
            geminate = True
            i += 1
            continue
        if ch == "ー":
            out.append("ː")
            i += 1
            continue
        pair = kata[i : i + 2]
        mora = _IPA_DIGRAPHS.get(pair)
        step = 2 if mora else 1
        if mora is None:
            mora = _IPA_MONOGRAPHS.get(ch)
        if mora is None:
            geminate = False
            i += 1
            continue
        if geminate:
            out.append(mora[0] + "ː" + mora[1:])
            geminate = False
        else:
            out.append(mora)
        i += step
    return "".join(out)


def hangul_to_romaji(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            offset = code - 0xAC00
            initial = offset // 588
            medial = (offset % 588) // 28
            final = offset % 28
            out.append(_HANGUL_INITIALS[initial] + _HANGUL_MEDIALS[medial] + _HANGUL_FINALS[final])
        elif not _PUNCT_ONLY_RE.match(ch):
            out.append(ch.lower())
    return "".join(out)


_MERGE_AUX_SURFACES = {"た", "だ", "ない", "なく", "なかっ", "ぬ", "ん", "ます", "まし", "てる", "てた"}


def _has_latin_or_digit(text: str) -> bool:
    for ch in text:
        if ch.isdigit():
            return True
        if ch.isalpha() and not ("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af"):
            return True
    return False


def _detect_line_script(text: str, song_language: str | None) -> str:
    lang = (song_language or "").strip().lower()
    has_kana = any("\u3040" <= ch <= "\u30ff" for ch in text)
    has_hangul = any("\uac00" <= ch <= "\ud7af" for ch in text)
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)

    if has_kana:
        return "ja"
    if has_hangul:
        return "ko"
    if has_cjk:
        return "ja" if lang == "ja" else "zh"
    return lang


def _tokenize_ja_line(text: str) -> tuple[tuple[str, str | None, str | None], ...]:
    tagger = _ja_tagger()
    raw_tokens: list[tuple[str, str, str]] = []
    for node in tagger(text):
        surface = node.surface
        if not surface or not surface.strip():
            continue
        pos1 = getattr(node.feature, "pos1", "") or ""
        reading = getattr(node.feature, "pron", None) or getattr(node.feature, "kana", None) or ""
        if reading == "*":
            reading = ""
        if not reading and all(0x3041 <= ord(c) <= 0x30FF for c in surface):
            reading = _to_katakana(surface)
        raw_tokens.append((surface, reading, pos1))

    # Merge verb/adjective inflectional auxiliaries (た, ない, て) onto preceding predicate
    merged: list[tuple[str, str, str]] = []
    for surface, reading, pos1 in raw_tokens:
        if _PUNCT_ONLY_RE.match(surface):
            if merged:
                p_surf, p_read, p_pos = merged[-1]
                merged[-1] = (p_surf + surface, p_read, p_pos)
            continue
        if merged and (
            (pos1 == "助動詞" and surface in _MERGE_AUX_SURFACES and merged[-1][2] in ("動詞", "形容詞", "助動詞"))
            or (surface in ("て", "で") and merged[-1][2] == "動詞" and merged[-1][0].endswith("っ"))
        ):
            p_surf, p_read, _ = merged[-1]
            merged[-1] = (p_surf + surface, p_read + reading, pos1)
        else:
            merged.append((surface, reading, pos1))

    result: list[tuple[str, str | None, str | None]] = []
    for surface, reading, _ in merged:
        if reading:
            rom = kata_to_romaji(reading) or None
            ipa = kata_to_ipa(reading) or None
        elif _has_latin_or_digit(surface):
            rom = surface.lower()
            ipa = None
        else:
            rom = None
            ipa = None
        result.append((surface, rom, ipa))
    return tuple(result)


def _tokenize_zh_line(text: str) -> tuple[tuple[str, str | None, str | None], ...]:
    from pypinyin import Style, pinyin

    tokens: list[tuple[str, str | None, str | None]] = []
    # Split into CJK characters and ASCII/whitespace runs
    for part in re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9']+|\S", text):
        if _PUNCT_ONLY_RE.match(part):
            if tokens:
                surf, rom, ipa = tokens[-1]
                tokens[-1] = (surf + part, rom, ipa)
            continue
        if "\u4e00" <= part <= "\u9fff":
            py = pinyin(part, style=Style.NORMAL, errors="ignore")
            rom = py[0][0].lower() if py and py[0] else None
            tokens.append((part, rom, None))
        else:
            tokens.append((part, part.lower(), None))
    return tuple(tokens)


def tokenize_and_romanize_line(
    text: str,
    language: str | None,
) -> tuple[tuple[str, str | None, str | None], ...]:
    cleaned = text.strip()
    if not cleaned:
        return ()
    lang = _detect_line_script(cleaned, language)
    if lang == "ja":
        return _tokenize_ja_line(cleaned)
    if lang in ("zh", "yue"):
        return _tokenize_zh_line(cleaned)
    if lang == "ko":
        out: list[tuple[str, str | None, str | None]] = []
        for word in cleaned.split():
            rom = hangul_to_romaji(word) or None
            out.append((word, rom, None))
        return tuple(out)
    return tuple((word, None, None) for word in cleaned.split())


def format_line_romanized(
    words: tuple[TimedWord, ...],
    *,
    original_text: str | None = None,
) -> str | None:
    parts = [w.romanized for w in words if w.romanized]
    if not parts:
        return None
    joined = " ".join(parts)
    formatted = joined[0].upper() + joined[1:]
    if original_text is not None and formatted.strip().lower() == original_text.strip().lower():
        return None
    return formatted


def romanize_lines(lines: tuple[LyricLine, ...], language: str | None) -> tuple[LyricLine, ...]:
    updated: list[LyricLine] = []
    for line in lines:
        entries = tokenize_and_romanize_line(line.text, language)
        if len(entries) == len(line.words) and line.words:
            words = tuple(
                TimedWord(
                    word=w.word,
                    start=w.start,
                    end=w.end,
                    romanized=rom,
                    ipa=ipa,
                )
                for w, (_, rom, ipa) in zip(line.words, entries, strict=True)
            )
        else:
            words = line.words
        updated.append(
            LyricLine(
                text=line.text,
                start=line.start,
                end=line.end,
                words=words,
                romanized=format_line_romanized(words, original_text=line.text),
                translation=line.translation,
                section=line.section,
            )
        )
    return tuple(updated)


def align_text_for_ctc(word: TimedWord, language: str | None) -> str:
    source = word.romanized if word.romanized else word.word
    folded = unicodedata.normalize("NFKD", source)
    ascii_only = folded.encode("ascii", "ignore").decode("ascii").lower()
    return _ASCII_CLEAN_RE.sub("", ascii_only)
