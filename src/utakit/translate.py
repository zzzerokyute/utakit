"""Translate lyric lines with deduplication, batching, and repetition safeguards."""

from __future__ import annotations

import functools
import re
from pathlib import Path

from utakit.runtime import detect_ct2_device
from utakit.song import LyricLine

MADLAD_MODEL = "Nextcloud-AI/madlad400-3b-mt-ct2-int8"
_TARGET = re.compile(r"[a-z]{2,8}")
_BATCH_SIZE = 16


def require_target(language: str) -> str:
    tag = language.strip().lower()
    if not _TARGET.fullmatch(tag):
        raise ValueError(f"unsafe target language: {language!r}")
    return tag


def madlad_prompt(target: str, text: str) -> str:
    return f"<2{require_target(target)}> {text}"


@functools.lru_cache(maxsize=1)
def _load_translator():
    from huggingface_hub import snapshot_download
    import ctranslate2
    from tokenizers import Tokenizer

    device, compute_type = detect_ct2_device()
    model_dir = Path(snapshot_download(MADLAD_MODEL))
    translator = ctranslate2.Translator(str(model_dir), device=device, compute_type=compute_type)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return translator, tokenizer


def translate_lines(
    lines: tuple[LyricLine, ...],
    target: str,
    *,
    translator_and_tokenizer: tuple[object, object] | None = None,
) -> tuple[LyricLine, ...]:
    if not lines:
        return ()
    language = require_target(target)

    # Deduplicate unique non-empty lines that do not already have `language`
    unique_texts: list[str] = []
    seen: set[str] = set()
    for line in lines:
        text = line.text.strip()
        if not text or dict(line.translation).get(language) is not None:
            continue
        if text not in seen:
            seen.add(text)
            unique_texts.append(text)

    translations: dict[str, str] = {}
    if unique_texts:
        translator, tokenizer = translator_and_tokenizer or _load_translator()
        for start in range(0, len(unique_texts), _BATCH_SIZE):
            batch_texts = unique_texts[start : start + _BATCH_SIZE]
            token_batches = [tokenizer.encode(madlad_prompt(language, t)).tokens for t in batch_texts]
            max_src_len = max((len(toks) for toks in token_batches), default=16)
            max_dec_len = max(32, min(128, max_src_len * 3))
            results = translator.translate_batch(
                token_batches,
                beam_size=2,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                max_decoding_length=max_dec_len,
            )
            if len(results) != len(batch_texts):
                raise RuntimeError("translation batch count mismatch")
            for src_text, res in zip(batch_texts, results, strict=True):
                if not res.hypotheses:
                    raise RuntimeError("translation produced no text")
                translations[src_text] = _decode(tokenizer, res.hypotheses[0])

    updated: list[LyricLine] = []
    for line in lines:
        existing = dict(line.translation)
        text = line.text.strip()
        if text in translations:
            existing[language] = translations[text]
        updated.append(
            LyricLine(
                text=line.text,
                start=line.start,
                end=line.end,
                words=line.words,
                romanized=line.romanized,
                translation=tuple(sorted(existing.items())),
                section=line.section,
            )
        )
    return tuple(updated)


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
