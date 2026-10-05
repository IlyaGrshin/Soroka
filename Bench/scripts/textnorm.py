"""Text normalization shared by all scorers (RU/EN): case, ё→е, punctuation, whitespace."""
import re
import unicodedata

PUNCT = ".,!?;:…"
_punct_re = re.compile(r"[^\w\s'-]|_", re.UNICODE)
_space_re = re.compile(r"\s+")


_num_re = re.compile(r"(\d+)(st|nd|rd|th)?\b", re.IGNORECASE)


def spell_numbers(text: str, lang: str) -> str:
    """Digits → words so "10" and "ten" compare equal (RU uses nominative/ordinal base forms)."""
    from num2words import num2words

    def repl(m: re.Match) -> str:
        n = int(m.group(1))
        ordinal = bool(m.group(2))
        try:
            return " " + num2words(n, lang=lang, to="ordinal" if ordinal else "cardinal") + " "
        except (NotImplementedError, OverflowError):
            return m.group(0)

    return _num_re.sub(repl, text)


# Hesitations dropped on both sides (the app removes them too); a lone "а"/"э"-free words are untouched.
_hesitation_re = re.compile(r"(?<![\w-])(?:э+(?:-э+)*|а-а+(?:-а+)*|а{2,}|м-м+|м{2,}|хм+|u+h+|u+m+|e+r+m*)(?![\w-])",
                            re.IGNORECASE)


def normalize(text: str, lang: str | None = None) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _hesitation_re.sub(" ", text)
    # Hyphenated compounds ("Премьер-лиги", "экспресс-заезда") compare equal to spaced forms.
    text = re.sub(r"(?<=\w)-(?=\w)", " ", text)
    if lang in ("ru", "en"):
        text = spell_numbers(text, lang)
    text = text.lower().replace("ё", "е")
    text = _punct_re.sub(" ", text)
    text = re.sub(r"(?<!\w)[-']|[-'](?!\w)", " ", text)
    return _space_re.sub(" ", text).strip()


def punct_tokens(text: str) -> list[tuple[str, str]]:
    """(word, following punctuation) pairs for punctuation F1."""
    out = []
    for m in re.finditer(r"([\w'-]+)([.,!?;:…]*)", unicodedata.normalize("NFC", text or "")):
        out.append((m.group(1).lower().replace("ё", "е"), m.group(2)[:1]))
    return out
