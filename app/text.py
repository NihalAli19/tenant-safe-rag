"""Plain text handling: normalising, chunking, search terms and the retry query."""

from __future__ import annotations

import re
import unicodedata

# all-minilm reads at most 256 tokens. 600 characters is about 150 tokens of prose, which
# leaves room for the title and for logs, where tokens are shorter.
MAX_CHUNK_CHARS = 600
# A leftover such as "Owner: security lead" would match on its title alone and say nothing, so it
# joins the passage before it.
MIN_LAST_CHUNK_CHARS = 120

_SENTENCE_END = re.compile(r"(?<!\d)[.!?](?=\s)")  # "1. Open" is a list marker, not an ending
_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
# Keeps codes like tf-809 whole. The bounds keep matching linear on hostile input.
_TERM = re.compile(r"[a-z]{1,10}(?:-[a-z0-9]{1,10}){0,3}-\d{1,10}|[^\W_]+")

_STOPWORDS = frozenset(
    """a about after am an and any are as at be been before but by can could did do does for from
    had has have how i if in into is it its long many may me much must my no not of on or our out
    should so than that the their them then there these they this those to up us was we were what
    when where which while who why will with would yes you your""".split()
)
_FILLER = frozenset(
    """again anyone asap getting get give got guys happen happening hello help hey hi just keep
    keeps kindly know let need now please really say saying says show showing shows someone
    something still tell thank thanks try trying urgent want""".split()
)
# Everyday wording -> the term IT records tend to use.
_SYNONYMS = {
    "locked": "lockout",
    "unlock": "lockout",
    "2fa": "mfa",
    "password": "passphrase",
    "passcode": "password",
    "passphrase": "password",
    "pc": "laptop",
    "wifi": "wireless",
    "wi-fi": "wireless",
    "log in": "sign-in",
    "login": "sign-in",
    "remote access": "vpn",
    "patch": "update",
    "upgrade": "update",
    "crash": "error",
    "broken": "error",
}


def normalise(text: str) -> str:
    """Undo cheap disguises: look-alike forms, invisible characters, odd dashes and spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return " ".join(_DASHES.sub("-", text).split())


def terms(text: str) -> frozenset[str]:
    """Search terms. "TF-809" and "TF809" give the same term, and a plural its singular."""
    found = set()
    for token in _TERM.findall(normalise(text).lower()):
        token = token.replace("-", "")
        if token in _STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        found.add(token)
    return frozenset(found)


def rewrite_query(question: str) -> str:
    """The query for the retrieval retry: fewer filler words, plus IT synonyms.

    This is code, not model output, and it only sees the question. An attachment therefore
    cannot steer the retry, and a retry can change the wording but never the scope.
    """
    text = normalise(question).lower()
    kept = [w for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", text) if w not in _STOPWORDS | _FILLER]
    added = [term for phrase, term in _SYNONYMS.items() if re.search(rf"\b{phrase}\b", text)]
    return " ".join(dict.fromkeys(kept + added)) or question


def chunk_spans(text: str) -> list[tuple[int, int]]:
    """Split into passages of whole sentences or lines, as (start, end) offsets into `text`.

    Offsets rather than copies, so that a citation can always be checked against the source.
    """
    chunks: list[tuple[int, int]] = []
    for start, end in _sentence_spans(text):
        if chunks and end - chunks[-1][0] <= MAX_CHUNK_CHARS:
            chunks[-1] = (chunks[-1][0], end)
        else:
            chunks.append((start, end))
    if len(chunks) > 1 and chunks[-1][1] - chunks[-1][0] < MIN_LAST_CHUNK_CHARS:
        (start, _), (_, end) = chunks[-2:]
        chunks[-2:] = [(start, end)]
    return chunks


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for line in re.finditer(r"[^\n]+", text):
        cuts = [line.start() + m.end() for m in _SENTENCE_END.finditer(line[0])] + [line.end()]
        start = line.start()
        for cut in cuts:
            # A single sentence longer than a chunk is cut by length.
            for piece_start in range(start, cut, MAX_CHUNK_CHARS):
                piece = text[piece_start : min(piece_start + MAX_CHUNK_CHARS, cut)]
                if piece.strip():
                    left = piece_start + len(piece) - len(piece.lstrip())
                    spans.append((left, left + len(piece.strip())))
            start = cut
    return spans
