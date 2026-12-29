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


# Languages scored before 2026-12-29 keep `normalize`'s first path, so their numbers stay comparable.
FIRST_LANGUAGES = {None, "ru", "en", "uk", "de", "fr", "es", "it", "pt"}
# Written without spaces between words: scored per character (CER), spaces ignored.
UNSPACED = {"zh", "zh-Hans", "zh-Hant", "yue", "ja", "th", "lo", "km", "my"}


# FLEURS writes Serbian now in Cyrillic, now in Latin: both sides are compared in Latin.
_SERBIAN = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш", ["a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "lj", "m",
                "n", "nj", "o", "p", "r", "s", "t", "ć", "u", "f", "h", "c", "č", "dž", "š"]))


def normalize_any_script(text: str, lang: str) -> str:
    """Case, punctuation and symbols, whitespace. Combining marks stay: they are vowels in Indic, Thai, Khmer and
    Burmese; only Arabic and Hebrew vowel points go, which are optional in writing."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    if lang in ("sr", "sr-Latn"):
        text = "".join(_SERBIAN.get(ch, ch) for ch in text)
    out = []
    for ch in text:
        kind = unicodedata.category(ch)
        if kind == "Cf" or (kind == "Mn" and (0x0591 <= ord(ch) <= 0x05C7 or 0x0610 <= ord(ch) <= 0x0670)):
            continue
        if ch in "'’ʻʼ‘`":  # Uzbek oʻ, Ukrainian-style apostrophes: one form
            out.append("'")
        else:
            out.append(" " if kind[0] in "PSZC" else ch)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", "".join(out))
    return "".join(text.split()) if lang in UNSPACED else _space_re.sub(" ", text).strip()


def normalize(text: str, lang: str | None = None) -> str:
    if lang not in FIRST_LANGUAGES:
        return normalize_any_script(text, lang)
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
