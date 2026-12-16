"""Expose the selected time-window sources without a second lexical retrieval."""

import re


_NUMBER = r'[0-9]{4,12}(?![\w/])'
_RANGE = r'\s*[-–—~]\s*'
_ENTRY = rf'{_NUMBER}(?:{_RANGE}{_NUMBER})?'
_REFERENCES = re.compile(
    r'(?P<speech>segment/|(?:발화|음성)(?:\s*구간)?\s*[:#]?\s*)'
    r'|(?P<ink>annotation/|(?:화면\s*)?(?:필기|표시|주석)(?:\s*기록)?\s*[:#]?\s*)',
    re.IGNORECASE,
)
_SERIES = re.compile(rf'{_ENTRY}(?:\s*[,·]\s*{_ENTRY})*')
_BOUNDS = re.compile(rf'({_NUMBER})(?:{_RANGE}({_NUMBER}))?')


def temporal_citations(chunks, answer, *, anchor=None, direct=()):
    """Use only IDs in the selected context; keep retrieval order within each tier."""
    spans = {'segment': [], 'annotation': []}
    for label in _REFERENCES.finditer(answer):
        series = _SERIES.match(answer, label.end())
        if series:
            kind = 'segment' if label.lastgroup == 'speech' else 'annotation'
            spans[kind].extend((int(lo), int(hi or lo)) for lo, hi in _BOUNDS.findall(series[0]))

    def priority(chunk):
        match = re.fullmatch(r'(segment|annotation)/(\d+)', chunk.linked_node_id or '')
        if not match or chunk.start_sec is None:
            return 2
        kind, number = match[1], int(match[2])
        cited = any(lo <= number <= hi for lo, hi in spans[kind])
        if anchor and cited and chunk.linked_node_id in direct:
            return -2
        if anchor and chunk.linked_node_id == anchor:
            return -1
        if cited:
            return 0 if kind == 'segment' else 1
        return 2

    ranked = sorted(chunks, key=priority)
    slides = []
    seen = set()
    for chunk in ranked:
        number = chunk.slide_number
        if number is None or number in seen or chunk.start_sec is None:
            continue
        seen.add(number)
        slides.append(dict(slide_number=number, start_sec=chunk.start_sec, score=chunk.score,
                           label=f'슬라이드 {number}'))
    return ranked, slides
