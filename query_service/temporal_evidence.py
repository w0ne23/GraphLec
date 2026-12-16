"""Pack time-window evidence by content and observed links, not node numbering."""

from collections import defaultdict
import hashlib
import json
import math
import re
from .reviewed_context import reviewed_screen_note
from .reviewed_retrieval import target_text
from .temporal_retrieval import without_time


def _terms(text):
    text = without_time(text)
    tokens = re.findall(r'[^\W_]+', text.casefold(), flags=re.UNICODE)
    return {part for token in tokens if len(token) > 1
            for part in ([token] if len(token) <= 3 else
                         [token] + [token[i:i+3] for i in range(len(token)-2)])}


def temporal_cost(by_id, ids, links, per_item_chars):
    total = 300
    for identifier in ids:
        item = by_id[identifier]
        note = (getattr(item, 'row', None) or {}).get('timed_referent_note', '')
        review = reviewed_screen_note(getattr(item, 'row', None), ids, identifier)
        total += min(len(item.text), per_item_chars) + 160 + len(note) + len(review)
    return total + sum(len(json.dumps(link, ensure_ascii=False)) + 2 for link in links
                       if link.get('segment_id') in ids and link.get('annotation_id') in ids)


def select_temporal_evidence(items, question, center, links, max_chars, per_item_chars):
    """Keep linked observations together within the existing maximum context budget.

    Lexical relevance is only a local ordering signal, not a replacement embedding.
    Source IDs are used for joins, never ranking. Every source family gets a turn.
    """
    if not items or max_chars <= 0:
        return []
    key = lambda item: item.linked_node_id or item.uid
    by_id = {key(item): item for item in items}
    query_terms = _terms(question)
    # Screen interpretations appended to a transcript must not change the
    # lexical ordering of the transcript itself in the richer condition.
    def source_text(item):
        row = getattr(item, 'row', None) or {}
        if item.kind == 'annotation':
            return item.text + ' ' + target_text(row)
        return row.get('segment_text') or item.text

    terms = {key(item): _terms(source_text(item)) for item in items}
    core = [terms[key(item)] for item in items if item.kind != 'annotation'] or list(terms.values())
    frequencies = {term: sum(term in values for values in core) for term in query_terms}
    weights = {term: math.log1p(len(core) / (1 + frequency)) for term, frequency in frequencies.items()}
    norm = sum(weights.values()) or 1.0

    def rank(item):
        relevance = math.fsum(weights[term] for term in query_terms & terms[key(item)]) / norm
        if item.start_sec is None:
            distance = float('inf')
        else:
            end = item.end_sec if item.end_sec is not None else item.start_sec
            distance = max(item.start_sec - center, center - end, 0)
        proximity = 0.0 if math.isinf(distance) else 1 / (1 + distance / 30)
        # Content/time tie breakers remain stable when graph node IDs are renamed.
        stable = hashlib.sha256(source_text(item).encode()).hexdigest()
        return (-relevance, -proximity, item.start_sec if item.start_sec is not None else float('inf'), stable)

    adjacent = defaultdict(set)
    for link in links:
        segment, annotation = link.get('segment_id'), link.get('annotation_id')
        if segment in by_id and annotation in by_id:
            adjacent[annotation].add(segment)

    buckets = defaultdict(list)
    for item in items:
        buckets[item.kind].append(item)
    for bucket in buckets.values():
        bucket.sort(key=rank)
    chosen, chosen_ids = [], set()
    # Speech is valid on its own. Add marks only after packing the shared
    # sources; a mark cannot evict a passage or lose its paired speech.
    marks = buckets.pop('annotation', [])
    while any(buckets.values()):
        for kind in sorted(buckets):
            if not buckets[kind]:
                continue
            item = buckets[kind].pop(0)
            identifier = key(item)
            if identifier in chosen_ids:
                continue
            if temporal_cost(by_id, chosen_ids | {identifier}, links, per_item_chars) > max_chars:
                continue
            chosen.append(item)
            chosen_ids.add(identifier)
    for mark in marks:
        identifier = key(mark)
        if identifier in chosen_ids or not adjacent[identifier].issubset(chosen_ids):
            continue
        if temporal_cost(by_id, chosen_ids | {identifier}, links, per_item_chars) <= max_chars:
            chosen.append(mark)
            chosen_ids.add(identifier)
    return chosen
