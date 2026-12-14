"""Small, inspectable extractors for structured evidence in technical PDFs."""

import re

from app.retrieval import normalize

NUMBERS = {"un": 1, "une": 1, "one": 1, "deux": 2, "two": 2, "trois": 3, "three": 3,
           "quatre": 4, "four": 4, "cinq": 5, "five": 5, "six": 6}
COUNT = r"(\d+|un|une|one|deux|two|trois|three|quatre|four|cinq|five|six)"


def number(value):
    return int(value) if value.isdigit() else NUMBERS[value]


def screw_counts(text):
    """Bind quantities to wattages only when the sentence is structurally clear."""
    pairs = set()
    for sentence in re.split(r"(?<=[.!?])\s+|;", normalize(" ".join(text.split()))):
        counts = [number(value) for value in re.findall(rf"\b{COUNT}\s+(?:captive\s+)?(?:screws?|vis)\b", sentence)]
        watts = [int(value) for value in re.findall(r"\b(\d+)\s*w\b", sentence)]
        if len(counts) == len(watts) == 2 and re.search(r"\brespectiv(?:ely|ement)\b", sentence):
            pairs.update(zip(watts, counts, strict=True))
        elif len(counts) == len(watts) == 2:
            ordered = re.findall(rf"\b(\d+)\s*w\b[^;.!?]{{0,45}}?\b{COUNT}\s+(?:captive\s+)?(?:screws?|vis)\b", sentence)
            if len(ordered) == 2:
                pairs.update((int(wattage), number(count)) for wattage, count in ordered)
        elif len(counts) == 1 and watts:
            if len(watts) == 1 or re.search(r"\b(et|and)\b", sentence):
                pairs.update((w, counts[0]) for w in watts)
    return pairs


def explicit_pages(question):
    """Recognize explicit PDF page references, leaving printed numbering to the caller."""
    q = normalize(question)
    if re.search(r"\b(imprimee?s?|printed)\b", q):
        return ()
    match = re.search(r"\bpages?\s+(\d{1,3})(?:\s*(?:,|et|and|a|to|-|–)\s*(\d{1,3}))?\b", q)
    return tuple(dict.fromkeys(int(value) for value in match.groups() if value)) if match else ()


def led_codes(question):
    q = normalize(question)
    if not re.search(r"\b(leds?|clignot\w*|blink\w*)\b", q):
        return set()
    order = re.findall(rf"\b{COUNT}\s*(?:fois|clignotements?|blinks?|flashes?)?\s*(?:en\s+)?(?:orange|amber)"
                       rf"\b[^.;?]{{0,35}}?\b{COUNT}\s*(?:fois|clignotements?|blinks?|flashes?)?\s*(?:en\s+)?(?:blancs?|white)\b", q)
    labelled = re.findall(rf"\b(?:orange|amber)(?:\s+led)?(?:\s+state)?\s*{COUNT}\b"
                           rf"[^.;?]{{0,35}}?\b(?:blancs?|white)(?:\s+led)?(?:\s+state)?\s*{COUNT}\b", q)
    short = re.findall(r"\b([1-9])\s*[-–]\s*([1-9])\b", q)
    return {(number(a), number(b)) for a, b in order + labelled + short}


def led_rows(passage):
    """Return rows only when the header identifies the ordering of the two LEDs."""
    headers = None
    for line in passage.splitlines():
        if not line.strip().startswith("|"):
            continue
        fields = [field.strip() for field in line.strip().strip("|").split("|")]
        cols = [normalize(field) for field in fields]
        if any("amber" in text and "led" in text for text in cols) and any("white" in text and "led" in text for text in cols):
            headers = (line.strip(), next(i for i, text in enumerate(cols) if "amber" in text),
                       next(i for i, text in enumerate(cols) if "white" in text))
        elif headers and len(fields) > max(headers[1:]):
            amber, white = fields[headers[1]], fields[headers[2]]
            if amber.isdigit() and white.isdigit():
                yield (int(amber), int(white)), headers[0], line.strip()


def reference_headings(passage):
    for heading in re.findall(r"(?im)\bfollow\s+(?:the\s+)?(?:procedure|steps)\s+(?:in|under)\s+([^.!?\n]{8,95})", passage):
        yield normalize(heading.strip(" ‘’\"'"))


def memory_polarity(text):
    q = normalize(text)
    negative = re.search(r"\b(?:no memory (?:is )?detected|memory (?:is )?not detected|aucune memoire (?:n.est )?detectee)\b", q)
    if negative:
        return False
    if re.search(r"\b(?:memory (?:is )?detected|memoire (?:est )?detectee)\b", q):
        return True
    return None
