"""Russian text normalization, lemmatization, and sentence segmentation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from pymorphy3 import MorphAnalyzer
from razdel import sentenize

TOKEN_RE = re.compile(r"[а-яa-z0-9]+")
_MORPH = MorphAnalyzer()
_SPACE_RE = re.compile(r"\s+")

CONTENT_POS = {"NOUN", "VERB", "ADJF", "ADJS", "ADVB", "PRTF", "PRTS", "GRND"}
LEXICAL_STOPWORDS = {
    "быть",
    "мочь",
    "стать",
    "который",
    "этот",
    "тот",
    "свой",
    "весь",
    "такой",
    "один",
    "нет",
    "да",
    "вот",
    "ну",
    "как",
    "что",
    "чтобы",
    "когда",
    "потом",
    "уже",
    "ещё",
    "даже",
    "только",
    "себя",
    "себе",
    "его",
    "она",
    "они",
    "оно",
    "мы",
    "вы",
    "я",
    "ты",
    "при",
    "на",
    "в",
    "во",
    "с",
    "со",
    "к",
    "по",
    "за",
    "из",
    "от",
    "до",
    "для",
    "а",
    "и",
    "но",
    "или",
    "же",
    "бы",
    "не",
    "ни",
}

DISFLUENCY_PATTERNS = [
    re.compile(r"\bну\b"),
    re.compile(r"\bвот\b"),
    re.compile(r"\bкак бы\b"),
    re.compile(r"\bтипа\b"),
    re.compile(r"\bкороче\b"),
    re.compile(r"\bзначит\b"),
    re.compile(r"\bв общем\b"),
    re.compile(r"\bтак сказать\b"),
]
META_MEMORY_PATTERNS = [
    re.compile(r"\bне помню\b"),
    re.compile(r"\bне знаю\b"),
    re.compile(r"\bзабыл\w*\b"),
    re.compile(r"\bне помнит\w*\b"),
]


@dataclass(frozen=True)
class Token:
    text: str
    lemma: str
    pos: str | None
    start: int
    end: int


@dataclass(frozen=True)
class NormalizedSentence:
    text: str
    normalized: str
    tokens: tuple[Token, ...]

    @property
    def lemmas(self) -> tuple[str, ...]:
        return tuple(token.lemma for token in self.tokens)


def normalize_text(text: str) -> str:
    text = text.replace("ё", "е").replace("Ё", "Е").lower()
    return _SPACE_RE.sub(" ", text).strip()


@lru_cache(maxsize=100_000)
def _parse_word(word: str) -> tuple[str, str | None]:
    parsed = _MORPH.parse(word)[0]
    lemma = parsed.normal_form.replace("ё", "е")
    pos = parsed.tag.POS
    return lemma, pos


def tokenize(text: str) -> list[Token]:
    normalized = normalize_text(text)
    tokens: list[Token] = []
    for match in TOKEN_RE.finditer(normalized):
        word = match.group(0)
        lemma, pos = _parse_word(word)
        tokens.append(
            Token(
                text=word,
                lemma=lemma,
                pos=pos,
                start=match.start(),
                end=match.end(),
            )
        )
    return tokens


def sentence_spans(text: str) -> list[str]:
    paragraphs = [part.strip() for part in text.splitlines() if part.strip()]
    if not paragraphs:
        return []

    result: list[str] = []
    for paragraph in paragraphs:
        segments = [segment.text.strip() for segment in sentenize(paragraph)]
        result.extend(segment for segment in segments if segment)
    return result


def normalize_sentences(text: str) -> list[NormalizedSentence]:
    sentences: list[NormalizedSentence] = []
    for sentence in sentence_spans(text):
        normalized = normalize_text(sentence)
        tokens = tuple(tokenize(normalized))
        sentences.append(
            NormalizedSentence(text=sentence, normalized=normalized, tokens=tokens)
        )
    return sentences


def content_lemmas(text: str) -> list[str]:
    return [
        token.lemma
        for token in tokenize(text)
        if token.pos in CONTENT_POS and token.lemma not in LEXICAL_STOPWORDS
    ]


def count_patterns(text: str, patterns: list[re.Pattern[str]]) -> int:
    normalized = normalize_text(text)
    return sum(len(pattern.findall(normalized)) for pattern in patterns)


def auxiliary_stats(text: str) -> dict[str, int]:
    return {
        "word_count": len(tokenize(text)),
        "filler_count": count_patterns(text, DISFLUENCY_PATTERNS),
        "meta_memory_count": count_patterns(text, META_MEMORY_PATTERNS),
    }
