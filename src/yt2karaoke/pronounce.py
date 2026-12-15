"""Phonemes for lyric words. The CharsiuG2P project that publishes these weights is MIT."""

from __future__ import annotations

from yt2karaoke.song import TimedWord

G2P_MODEL = "charsiu/g2p_multilingual_byT5_tiny_16_layers_100"
G2P_TOKENIZER = "google/byt5-small"
_BATCH = 32

# Whisper ISO 639-1 codes to the Charsiu prefixes that the 16-layer model reports.
_WHISPER_TO_CHARSIU = {
    "af": "afr",
    "am": "amh",
    "ar": "ara",
    "az": "aze",
    "be": "bel",
    "bg": "bul",
    "ca": "cat",
    "cs": "cze",
    "cy": "wel-nw",
    "da": "dan",
    "de": "ger",
    "el": "gre",
    "en": "eng-us",
    "es": "spa",
    "et": "est",
    "eu": "eus",
    "fa": "fas",
    "fi": "fin",
    "fr": "fra",
    "ga": "gle",
    "gl": "glg",
    "hi": "hin",
    "hr": "hbs-latn",
    "hu": "hun",
    "hy": "arm-e",
    "id": "ind",
    "is": "ice",
    "it": "ita",
    "ja": "jpn",
    "ka": "geo",
    "kk": "kaz",
    "km": "khm",
    "ko": "kor",
    "lt": "lit",
    "mk": "mac",
    "ms": "msa",
    "my": "bur",
    "nl": "dut",
    "no": "nob",
    "pl": "pol",
    "pt": "por-bz",
    "ro": "ron",
    "ru": "rus",
    "sk": "slk",
    "sl": "slv",
    "sq": "sqi",
    "sr": "srp",
    "sv": "swe",
    "sw": "swa",
    "ta": "tam",
    "th": "tha",
    "tl": "tgl",
    "tr": "tur",
    "uk": "ukr",
    "ur": "urd",
    "uz": "uzb",
    "vi": "vie-n",
    "yue": "yue",
    "zh": "zho-s",
}


def charsiu_prefix(language: str | None) -> str | None:
    if not language:
        return None
    return _WHISPER_TO_CHARSIU.get(language.strip().lower())


def pronunciation_required(language: str | None, words: tuple[TimedWord, ...]) -> bool:
    return charsiu_prefix(language) is not None and bool(words)


def g2p_surface(word: str) -> str:
    stripped = word.strip(".,!?;:\"'“”()[]{}")
    return stripped or word


def g2p_prompts(words: tuple[TimedWord, ...], prefix: str) -> tuple[str, ...]:
    return tuple(f"<{prefix}>: {g2p_surface(word.word)}" for word in words)


def pronounce(words: tuple[TimedWord, ...], language: str) -> tuple[TimedWord, ...]:
    prefix = charsiu_prefix(language)
    if prefix is None or not words or all(word.pronunciation is not None for word in words):
        return words
    prompts = g2p_prompts(words, prefix)
    phones = _generate(prompts)
    if len(phones) != len(words):
        raise RuntimeError("pronunciation count does not match the transcript")
    return tuple(
        TimedWord(
            word=word.word,
            start=word.start,
            end=word.end,
            pronunciation=phone.strip() or None,
        )
        for word, phone in zip(words, phones, strict=True)
    )


def _generate(prompts: tuple[str, ...]) -> tuple[str, ...]:
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(G2P_TOKENIZER)
    model = T5ForConditionalGeneration.from_pretrained(G2P_MODEL)
    model.eval()
    phones: list[str] = []
    for start in range(0, len(prompts), _BATCH):
        batch = list(prompts[start : start + _BATCH])
        encoded = tokenizer(batch, padding=True, add_special_tokens=False, return_tensors="pt")
        predicted = model.generate(**encoded, num_beams=1, max_length=50)
        phones.extend(tokenizer.batch_decode(predicted.tolist(), skip_special_tokens=True))
    return tuple(phones)
