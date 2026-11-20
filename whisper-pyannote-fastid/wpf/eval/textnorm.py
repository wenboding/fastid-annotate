"""Text normalisation and tokenisation for the speaker-attributed scorer (docs/FORMATS.md §5).

Applied identically to the references (``wpf.eval.refs``) and to every system output (``wpf.eval.score``).

Steps of :func:`normalize` (in this order):

1. Unicode NFKC: full-width ASCII -> half-width (``ＡＢＣ１２３`` -> ``ABC123``), compatibility ideographs ->
   unified ones, ``㎡`` -> ``m2`` etc.  (NFKC is a superset of the full->half width rule of FORMATS §5.2.)
2. Traditional -> Simplified Chinese with OpenCC ``t2s`` (``opencc-python-reimplemented`` in the pinned venv;
   ``opencc.OpenCC('t2s')``).  Simplified input passes through unchanged.
3. Lowercase.
4. Remove filler / non-speech marks: the FORMATS §5.4 list :data:`FILLER_MARKS` and, more generally, any
   ``<...>`` tag without CJK characters inside (see :data:`FILLER_TAG_RE`).  The AliMeeting far-field TextGrids
   (Eval + Test, 22 815 intervals) contain **no** such marks at all (:data:`FILLER_MARKS_FOUND`); the list is
   kept because AISHELL-4 transcripts and ASR systems can emit them.
5. Drop every remaining character that is not a letter, digit or combining mark: punctuation and symbols
   (Unicode categories P*, S*), whitespace, controls.  An ASCII apostrophe *inside* a Latin word is kept
   (``don't``); ``’`` is folded to ``'`` first.
6. Re-join: CJK (and every other non-ASCII letter/digit) characters are concatenated without spaces; Latin
   tokens are separated by exactly one space; no space between a Latin token and a CJK character.

Tokens (:func:`tokenize`): one token per CJK character (in fact per non-ASCII letter/digit/mark character:
CJK, kana, Hangul, accented letters ...), one token per maximal ``[a-z0-9']+`` run.  Digits stay as written
(no numeral conversion; known limitation).  ``normalize`` is idempotent and ``tokenize(normalize(x)) ==
tokenize(x)``; ``normalize(x) == detokenize(tokenize(x))``.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable

__all__ = ["FILLER_MARKS", "FILLER_MARKS_FOUND", "FILLER_TAG_RE", "normalize", "tokenize", "detokenize",
           "is_latin_token", "t2s", "TEXTNORM_VERSION"]

TEXTNORM_VERSION = "v1"

#: Filler / non-speech marks listed in FORMATS §5.4 (AliMeeting / AISHELL-4 transcript conventions).
FILLER_MARKS: tuple[str, ...] = ("<sil>", "<$>", "<%>", "<#>", "<->", "<_>", "<noise>", "<unk>")

#: Marks actually found in the far-field TextGrids on disk (``wpf.eval.refs build`` re-counts them into
#: ``manifest.json``).  AliMeeting Eval/Test far: none.  AISHELL-4 test: TextGrids not on disk (2026-09-30).
FILLER_MARKS_FOUND: dict[str, tuple[str, ...] | None] = {
    "alimeeting_eval": (),
    "alimeeting_test": (),
    "aishell4_test": None,  # TextGrids not available locally
}

#: Any ``<tag>`` (1-32 chars, no whitespace, no CJK inside, no nested brackets) is treated as a non-speech mark.
FILLER_TAG_RE = re.compile(r"<[^<>\s㐀-鿿]{1,32}>")

_LATIN_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789")
_LATIN_TOKEN_RE = re.compile(r"^[a-z0-9']+$")


@lru_cache(maxsize=1)
def _converter():
    import opencc  # opencc-python-reimplemented: opencc.OpenCC('t2s')

    return opencc.OpenCC("t2s")


def t2s(text: str) -> str:
    """Traditional -> Simplified (OpenCC ``t2s``)."""
    return _converter().convert(text)


def _is_token_char(ch: str) -> bool:
    """Non-ASCII letter / digit / mark characters become single-character tokens (CJK rule)."""
    cat = unicodedata.category(ch)
    return cat[0] in "LNM"


def _scan(text: str) -> list[str]:
    """Tokenise already width-folded, simplified, lower-cased, tag-free text."""
    tokens: list[str] = []
    run: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch in _LATIN_CHARS:
            run.append(ch)
            continue
        if ch == "'" and run and i + 1 < n and text[i + 1] in _LATIN_CHARS:
            run.append(ch)  # apostrophe inside a Latin word
            continue
        if run:
            tokens.append("".join(run))
            run = []
        if ord(ch) < 128:
            continue  # ASCII punctuation / symbol / whitespace / control
        if _is_token_char(ch):
            tokens.append(ch)
        # else: non-ASCII punctuation, symbol, whitespace, control -> dropped
    if run:
        tokens.append("".join(run))
    return tokens


def _clean(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = t2s(t)
    t = t.lower()
    t = t.replace("’", "'")
    t = FILLER_TAG_RE.sub(" ", t)
    return t


def tokenize(text: str) -> list[str]:
    """Normalise ``text`` and split it into scorer tokens (FORMATS §4/§5)."""
    return _scan(_clean(text))


def is_latin_token(token: str) -> bool:
    return bool(_LATIN_TOKEN_RE.match(token))


def detokenize(tokens: Iterable[str]) -> str:
    """Join tokens back: no spaces around CJK characters, one space between adjacent Latin tokens."""
    out: list[str] = []
    prev_latin = False
    for tok in tokens:
        latin = is_latin_token(tok)
        if latin and prev_latin:
            out.append(" ")
        out.append(tok)
        prev_latin = latin
    return "".join(out)


def normalize(text: str) -> str:
    """FORMATS §5 normalised form of ``text`` (see the module docstring)."""
    return detokenize(tokenize(text))
