import unittest
from dataclasses import dataclass

from yt2karaoke.song import LyricLine, TimedWord
from yt2karaoke.translate import madlad_prompt, require_target, translate_lines


@dataclass
class _Encoded:
    tokens: list[str]


class _FakeTokenizer:
    def encode(self, text: str) -> _Encoded:
        return _Encoded(tokens=list(text))

    def token_to_id(self, token: str) -> int | None:
        return ord(token[0]) if token else None

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


@dataclass
class _Result:
    hypotheses: list[list[str]]


class _FakeTranslator:
    def __init__(self) -> None:
        self.calls: list[tuple[list[list[str]], dict]] = []

    def translate_batch(self, batches: list[list[str]], **kwargs) -> list[_Result]:
        self.calls.append((batches, kwargs))
        return [_Result(hypotheses=[list("translated")]) for _ in batches]


class TranslateTest(unittest.TestCase):
    def test_require_target_and_prompt(self) -> None:
        self.assertEqual(madlad_prompt("EN", "一人で"), "<2en> 一人で")
        with self.assertRaises(ValueError):
            require_target("../en")

    def test_translate_lines_deduplicates_and_sets_safeguards(self) -> None:
        lines = (
            LyricLine("僕らは何回だってきっと", 0.0, 2.0, (TimedWord("僕ら", 0.0, 0.5),)),
            LyricLine("別の歌詞", 2.0, 4.0, (TimedWord("別の歌詞", 2.0, 3.0),)),
            LyricLine("僕らは何回だってきっと", 10.0, 12.0, (TimedWord("僕ら", 10.0, 10.5),)),
        )
        translator = _FakeTranslator()
        tokenizer = _FakeTokenizer()
        out = translate_lines(lines, "en", translator_and_tokenizer=(translator, tokenizer))

        self.assertEqual(len(translator.calls), 1)
        batches, kwargs = translator.calls[0]
        # Deduplicated: only 2 unique lines translated, not 3
        self.assertEqual(len(batches), 2)
        self.assertEqual(kwargs["beam_size"], 2)
        self.assertEqual(kwargs["repetition_penalty"], 1.2)
        self.assertEqual(kwargs["no_repeat_ngram_size"], 3)
        self.assertGreaterEqual(kwargs["max_decoding_length"], 32)
        self.assertEqual(dict(out[0].translation)["en"], "translated")
        self.assertEqual(dict(out[2].translation)["en"], "translated")
