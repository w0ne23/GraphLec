"""Choose verbatim passages after ranking, without changing the underlying graph or query."""
from functools import lru_cache
import re

from .claim_alignment import tokens

_GAP = "\n[…]\n"


def _boundaries(text, width):
    # Keep sentences and code/table lines intact where possible, even without punctuation.
    breaks = [0]
    for m in re.finditer(r"(?<=[.!?。])\s+|\n+|$", text):
        while m.end() - breaks[-1] > width:
            stop = breaks[-1] + width
            space = text.rfind(" ", stop - width // 2, stop)
            breaks.append(space + 1 if space >= 0 else stop)
        if m.end() > breaks[-1]:
            breaks.append(m.end())
    return list(zip(breaks, breaks[1:]))


@lru_cache(maxsize=256)
def excerpt(text, question, limit):
    if len(text) <= limit or not question or limit < 64:
        return text[:limit]
    terms = tokens(question) | set(re.findall(r"\b[0-9]+\b", question))
    if not terms:
        return text[:limit]
    spans = _boundaries(text, limit // 3)
    hits = []
    for a, b in spans:
        part = text[a:b]
        hits.append(terms & (tokens(part) | set(re.findall(r"\b[0-9]+\b", part))))
    if not any(hits):
        return text[:limit]

    # Cover distinct parts of a question before expanding around matching sentences.
    chosen, covered = set(), set()
    budget = limit
    while len(chosen) < 3:
        choices = [i for i, words in enumerate(hits) if words - covered]
        if not choices:
            break
        idx = max(choices, key=lambda i: (len(hits[i] - covered), len(hits[i]),
                  len(set().union(*hits[max(0, i-1):i+2])), -i))
        cost = spans[idx][1] - spans[idx][0] + (len(_GAP) if chosen else 0)
        if cost > budget:
            break
        chosen.add(idx)
        covered.update(hits[idx])
        budget -= cost
    seeds = sorted(chosen)
    while True:
        nearby = {j for i in chosen for j in (i+1, i-1) if 0 <= j < len(spans)} - chosen
        fits = [i for i in nearby if spans[i][1] - spans[i][0] <= budget]
        if not fits:
            break
        idx = min(fits, key=lambda i: (min(abs(i-j) for j in seeds), -len(hits[i]), -i))
        chosen.add(idx)
        budget -= spans[idx][1] - spans[idx][0]
    pieces = []
    for i in sorted(chosen):
        if pieces and i-1 not in chosen:
            pieces.append(_GAP)
        a, b = spans[i]
        pieces.append(text[a:b])
    return "".join(pieces).strip()
