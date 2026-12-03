import re

WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode word/digit runs, with punctuation and underscores as separators."""
    return WORDS.findall(text.lower())
