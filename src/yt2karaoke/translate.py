"""Translate a lyric into one target language.

The weights are the int8 CTranslate2 build of google/madlad400-3b-mt so a desktop CPU can run them.
"""

from __future__ import annotations

import re
from pathlib import Path

from yt2karaoke.song import TimedWord

MADLAD_MODEL = "Nextcloud-AI/madlad400-3b-mt-ct2-int8"
_CHUNK_WORDS = 40
_TARGET = re.compile(r"[a-z]{2,8}")


def require_target(language: str) -> str:
    tag = language.strip().lower()
    if not _TARGET.fullmatch(tag):
        raise ValueError(f"unsafe target language: {language!r}")
    return tag


def lyric_chunks(words: tuple[TimedWord, ...], *, size: int = _CHUNK_WORDS) -> tuple[str, ...]:
    if size < 1:
        raise ValueError("chunk size must be positive")
    chunks: list[str] = []
    buffer: list[str] = []
    for word in words:
        buffer.append(word.word)
        if len(buffer) >= size:
            chunks.append(" ".join(buffer))
            buffer = []
    if buffer:
        chunks.append(" ".join(buffer))
    return tuple(chunks)


def madlad_prompt(target: str, text: str) -> str:
    return f"<2{require_target(target)}> {text}"


def translate_lyrics(words: tuple[TimedWord, ...], target: str) -> str:
    chunks = lyric_chunks(words)
    if not chunks:
        return ""
    language = require_target(target)
    from huggingface_hub import snapshot_download

    model_dir = Path(snapshot_download(MADLAD_MODEL))
    import ctranslate2
    from tokenizers import Tokenizer

    translator = ctranslate2.Translator(str(model_dir), device="cpu", compute_type="int8")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    pieces: list[str] = []
    for chunk in chunks:
        encoded = tokenizer.encode(madlad_prompt(language, chunk))
        results = translator.translate_batch([encoded.tokens], beam_size=1)
        if not results or not results[0].hypotheses:
            raise RuntimeError("translation produced no text")
        pieces.append(_decode(tokenizer, results[0].hypotheses[0]))
    return " ".join(piece for piece in pieces if piece)


def _decode(tokenizer: object, tokens: list[str]) -> str:
    kept = [token for token in tokens if not (token.startswith("<") and token.endswith(">"))]
    ids = []
    token_to_id = tokenizer.token_to_id
    for token in kept:
        token_id = token_to_id(token)
        if token_id is not None:
            ids.append(token_id)
    text = tokenizer.decode(ids)
    if not isinstance(text, str):
        raise RuntimeError("translation decode did not return text")
    return text.strip()
