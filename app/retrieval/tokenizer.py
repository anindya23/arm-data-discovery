import re
import unicodedata

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[_.-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize(
        "NFKC",
        text,
    ).lower()

    tokens: list[str] = []

    for match in TOKEN_PATTERN.finditer(normalized):
        token = match.group()

        tokens.append(token)

        components = re.split(
            r"[_.-]",
            token,
        )

        if len(components) > 1:
            tokens.extend(component for component in components if component)

    return tokens
