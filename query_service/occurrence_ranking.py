"""Local evidence preferences, restricted to repetitions of the same statement."""
from __future__ import annotations

import json
import math
import re
from typing import Any
from . import claim_alignment as alignment
from .utterance_ink import MANNER_MENTION


SEGMENT_INK_QUERY = """
    CALL {
        WITH seg, scene
        OPTIONAL MATCH (seg)-[r:TEMPORALLY_OVERLAPS|INK_BEFORE_NAMED_SPEECH|INK_GROWS_DURING|DEICTIC_CANDIDATE]->(mark:AnnotationEmphasis {stem:$stem})
        WHERE EXISTS { (scene)-[:HAS_ANNOTATION]->(mark) }
          AND (type(r) <> 'DEICTIC_CANDIDATE' OR r.match_method IN ['onset_during_utterance','growth_during_utterance'])
        WITH DISTINCT mark, seg ORDER BY mark.id LIMIT 64
        RETURN collect(CASE WHEN mark IS NOT NULL THEN {
            id:mark.id, event_id:mark.evidence_event_id, type:mark.type,
            target:mark.target_content, handwritten:mark.handwritten_content,
            score:mark.score, time:mark.timestamp_sec, onset_hi:mark.ink_onset_hi,
            new_during:EXISTS { (seg)-[:NEW_INK_DURING]->(mark) },
            named_after_ink:EXISTS { (seg)-[:INK_BEFORE_NAMED_SPEECH]->(mark) }
        } END) AS ink_annotations
    }
"""

SEGMENT_NEIGHBOR_QUERY = """
    CALL {
        WITH seg, scene
        OPTIONAL MATCH (scene)-[:HAS_CONTEXT]->(:Context {stem:$stem})-[:HAS_SEGMENT]->(prev:Segment {stem:$stem})
        WHERE prev.id <> seg.id AND prev.start < seg.start AND prev.end >= seg.start - 8
        WITH prev ORDER BY prev.start DESC LIMIT 1
        RETURN collect(CASE WHEN prev IS NOT NULL THEN {id:prev.id, text:prev.text,
                       start:prev.start, end:prev.end} END) AS previous_segments
    }
    CALL {
        WITH seg, scene
        OPTIONAL MATCH (scene)-[:HAS_CONTEXT]->(:Context {stem:$stem})-[:HAS_SEGMENT]->(next:Segment {stem:$stem})
        WHERE next.id <> seg.id AND next.start > seg.start AND next.start <= seg.end + 8
        WITH next ORDER BY next.start LIMIT 1
        RETURN collect(CASE WHEN next IS NOT NULL THEN {id:next.id, text:next.text,
                       start:next.start, end:next.end} END) AS next_segments
    }
    WITH *, previous_segments + next_segments AS neighbor_segments
"""

_SEGMENT_SIGNALS = """
    MATCH (scene:Scene {stem:$stem})-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})
          -[:HAS_SEGMENT]->(seg:Segment {stem:$stem})
    WHERE seg.id IN $segment_ids
""" + SEGMENT_INK_QUERY + SEGMENT_NEIGHBOR_QUERY + """
    RETURN seg.id AS segment_id, seg.text AS segment_text,
           seg.audio_emphasis AS audio_emphasis, seg.deictic_screen AS deictic_screen, ink_annotations, neighbor_segments,
           scene.id AS scene_id, seg.start AS start, seg.end AS end
    ORDER BY seg.id, scene.id LIMIT 512
"""


def marked_speech_rows(session, stem: str, mark_ids: list[str]) -> list[dict]:
    if not mark_ids:
        return []
    query = """
        UNWIND $mark_ids AS mark_id
        MATCH (seg:Segment {stem:$stem})-[:NEW_INK_DURING|INK_GROWS_DURING|INK_BEFORE_NAMED_SPEECH]->(m:AnnotationEmphasis {stem:$stem,id:mark_id})
        MATCH (scene:Scene {stem:$stem})-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})-[:HAS_SEGMENT]->(seg)
        MATCH (scene)-[:USES_SLIDE]->(slide:Slide {stem:$stem})
        WHERE EXISTS { (scene)-[:HAS_ANNOTATION]->(m) }
        WITH DISTINCT scene,ctx,seg,slide
    """ + SEGMENT_INK_QUERY + SEGMENT_NEIGHBOR_QUERY + """
        RETURN seg.id AS segment_id, seg.text AS segment_text, seg.start AS start, seg.end AS end,
               seg.audio_emphasis AS audio_emphasis, seg.deictic_screen AS deictic_screen, scene.id AS scene_id, ctx.id AS context_id,
               slide.id AS slide_id, slide.slide_number AS slide_number, ink_annotations, neighbor_segments
        ORDER BY seg.start, seg.id
    """
    return [dict(r) for r in session.run(query, stem=stem, mark_ids=mark_ids)]


def _number(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return max(0.0, result) if math.isfinite(result) else 0.0


def _object(value: Any) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return {}
    return value if isinstance(value, dict) else {}


def compact(text: Any) -> str:
    return re.sub(r'[^\w]', '', str(text or '').lower())


def spoken_importance(text: str) -> float:
    original = text.lower()
    text = re.sub(r'\s+', '', original)
    if re.search(r'(?:중요|핵심).{0,12}(?:아니|않)|중요하지|notimportant|notessential', text):
        return 0.0
    return float(bool(re.search(r'중요한|중요합니다|중요하다|핵심|꼭기억|기억하세|잊지', text)
                      or re.search(r'\b(?:remember\s+this|important|essential|key\s+point)\b', original)))


def _reference_number(text: str) -> str:
    ordinal = re.search(r'(?:number|step|item)\s+(\d+|one|two|three|four|five)|([1-9]\d*)\s*번', text, re.I)
    if not ordinal:
        return ''
    value = (ordinal.group(1) or ordinal.group(2)).lower()
    return {'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5'}.get(value, value)


def resolved_references(row: dict) -> list[dict]:
    speech = str(row.get('segment_text', row.get('text', '')))
    number = _reference_number(speech)
    if not number:
        if not re.search(r'\b(?:this|that|here|it)\b|이것|그것|여기|이거', speech, re.I):
            return []
        if row.get('start') is None or row.get('end') is None:
            return []
        candidates = []
        for mark in row.get('ink_annotations') or []:
            target = str(mark.get('target') or mark.get('handwritten') or '')
            # A noun in the preceding utterance plus a snapshot of old ink does not
            # make that ink the referent of a new, otherwise unqualified pronoun.
            if mark.get('type') == 'cross' or not mark.get('new_during') or not target:
                continue
            onset = mark.get('onset_hi')
            if onset is None or not float(row['start']) <= float(onset) < float(row['end']):
                continue
            # A single coincident mark is insufficient: require a named local antecedent.
            antecedents = [n for n in row.get('neighbor_segments') or []
                if n.get('end') is not None and 0 <= float(row['start']) - float(n['end']) <= 8
                and alignment.target_match(target, str(n.get('text') or ''))]
            if antecedents and (len(alignment.tokens(speech)) <= 2 or alignment.tokens(speech) & alignment.tokens(target)):
                candidates.append({'annotation_id': mark.get('id'), 'target': target,
                    'antecedent_segment_id': antecedents[-1].get('id'),
                    'method': 'same_scene_temporal_unique_local_antecedent', 'status': 'candidate'})
        return candidates if len({compact(c['target']) for c in candidates}) == 1 else []
    candidates = []
    for mark in row.get('ink_annotations') or []:
        target = str(mark.get('target') or '')
        if mark.get('type') == 'cross' or not re.match(rf'^\s*{re.escape(number)}\s*[.)번:]', target):
            continue
        at = mark.get('onset_hi') if mark.get('new_during') else mark.get('time')
        if at is None or row.get('start') is None or row.get('end') is None:
            continue
        if not float(row['start']) <= float(at) < float(row['end']):
            continue
        candidates.append({'annotation_id': mark.get('id'), 'target': target,
                           'method': 'same_scene_temporal_numbered_reference', 'status': 'candidate'})
    # Ambiguous numbered items must not be guessed.
    return candidates if len({compact(c['target']) for c in candidates}) == 1 else []


def effective_text(row: dict) -> str:
    speech = str(row.get('segment_text', row.get('text', '')))
    references = resolved_references(row)
    if alignment.incomplete(speech) and row.get('end') is not None:
        following = [n for n in row.get('neighbor_segments') or []
                     if n.get('start') is not None and row['end'] - .25 <= n['start'] <= row['end'] + 8]
        if following:
            speech += ' ' + str(following[0].get('text') or '')
    return speech + ('\n' + '\n'.join(r['target'] for r in references) if references else '')


def _nearby_importance(row: dict, focus: str) -> list[dict]:
    sources = []
    if row.get('start') is None or row.get('end') is None:
        return sources
    for near in row.get('neighbor_segments') or []:
        text = str(near.get('text') or '')
        if near.get('start') is None or near.get('end') is None or not spoken_importance(text):
            continue
        before = near.get('end', float('inf')) <= row.get('start', -float('inf')) + 0.25
        after = near.get('start', -float('inf')) >= row.get('end', float('inf')) - 0.25
        gap = min(abs(near.get('end', 0) - row.get('start', 0)), abs(near.get('start', 0) - row.get('end', 0)))
        if gap > 8 or not (before or after):
            continue
        # Only an adjacent referential cue, never every important word in a Context.
        referential = bool(re.search(r"\b(?:this|that|it)\b|그것|이것|이\s*(?:정의|내용)|정리|나열", text, re.I))
        shared = alignment.tokens(text) & alignment.tokens(focus)
        if referential and (shared or len(alignment.tokens(text)) == 0):
            sources.append({'segment_id': near.get('id'), 'text': text, 'start': near.get('start'),
                            'end': near.get('end'), 'method': 'adjacent_referential_importance'})
    return sources


def speech_support(row: dict, question: str = '') -> list[dict]:
    references = resolved_references(row)
    number = _reference_number(str(row.get('segment_text') or ''))
    support = _nearby_importance(row, alignment.focused_text(effective_text(row), question))
    for near in row.get('neighbor_segments') or []:
        if near.get('start') is None or row.get('end') is None:
            continue
        following = -.25 <= near['start'] - row['end'] <= 8
        repeated_reference = references and number and number == _reference_number(str(near.get('text') or ''))
        if following and (alignment.incomplete(str(row.get('segment_text') or '')) or repeated_reference):
            support.append({'segment_id': near['id'], 'text': near['text'], 'start': near['start'],
                            'end': near['end'], 'method': 'observed_adjacent_continuation'})
        if any(ref.get('antecedent_segment_id') == near.get('id') for ref in references):
            support.append({'segment_id': near['id'], 'text': near['text'], 'start': near['start'],
                            'end': near['end'], 'method': 'observed_local_antecedent'})
    return list({s['segment_id']: s for s in support if s.get('segment_id')}.values())


def occurrence_signals(row: dict, question: str = '') -> dict:
    raw = str(row.get('segment_text', row.get('text', '')))
    focus = alignment.focused_text(effective_text(row), question)
    speech = compact(focus)
    references = resolved_references(row)
    events = {}
    matched = []
    match_details = []
    for mark in row.get('ink_annotations') or []:
        # Temporal overlap alone is insufficient; unrelated marks and cross-outs do not boost speech.
        if not isinstance(mark, dict) or mark.get('type') == 'cross' or (mark.get('new_during') is False and not mark.get('named_after_ink')):
            continue
        targets = [str(mark.get(k) or '') for k in ('target', 'handwritten')]
        direct = any(len(compact(t)) >= 2 and compact(t) in speech for t in targets)
        lexical = any(alignment.target_match(t, focus) for t in targets)
        numbered = any(r['annotation_id'] == mark.get('id') for r in references)
        if not (direct or lexical or numbered):
            continue
        identifier = mark.get('event_id') or mark.get('id')
        if not identifier:
            continue
        events[identifier] = max(events.get(identifier, 0.0), _number(mark.get('score')))
        matched.append(str(mark.get('id') or identifier))
        match_details.append({'annotation_id': mark.get('id'), 'target': mark.get('target'),
            'method': 'ink_before_named_speech' if mark.get('named_after_ink') else 'literal' if direct else 'numbered_reference' if numbered else 'morphological_target_coverage'})
    ink = sum(events.values())
    audio = _object(_object(row.get('audio_emphasis')).get('audio'))
    # stressed/topic/Context flags conflate repetition with acoustic emphasis.
    acoustic = _number(audio.get('audio_signal_score', audio.get('std_based_score', 0)))
    neighbors = _nearby_importance(row, focus)
    explicit = max(spoken_importance(focus), float(bool(neighbors)))
    return {'ink_score': ink, 'ink_event_ids': sorted(events), 'ink_annotation_ids': sorted(set(matched)),
            'audio_score': acoustic, 'spoken_importance': explicit,
            'strength': round(0.45 * ink / (3.0 + ink) + 0.30 * min(acoustic / 10.0, 1.0)
                              + 0.25 * explicit, 6),
            'focus_text': focus, 'matched_marks': match_details, 'resolved_references': references,
            'importance_sources': neighbors,
            'method': 'same_scene_temporal_target_alignment;segment_acoustic;adjacent_explicit_speech',
            'semantic_alignment': 'unverified'}


def enrich_segment_rows(session, stem: str, rows: list[dict]) -> None:
    missing = list(dict.fromkeys(str(r.get('segment_id') or '') for r in rows
                                if r.get('segment_id') and ('ink_annotations' not in r or 'neighbor_segments' not in r)))
    fetched = {}
    for offset in range(0, len(missing), 256):
        for record in session.run(_SEGMENT_SIGNALS, stem=stem, segment_ids=missing[offset:offset+256]):
            value = dict(record)
            fetched.setdefault(value['segment_id'], value)
    for row in rows:
        source = fetched.get(str(row.get('segment_id') or ''))
        if source:
            row.update({k: v for k, v in source.items() if k in ('ink_annotations', 'audio_emphasis', 'segment_text', 'neighbor_segments')})
            if source.get('deictic_screen'):
                row.setdefault('deictic_screen', source['deictic_screen'])
        row['resolved_references'] = resolved_references(row)
        row['occurrence_emphasis'] = occurrence_signals(row)


def claim_key(text: str) -> str:
    """Conservative lexical equivalence, not topic clustering or inferred entailment."""
    value = alignment.normalize_spellings(str(text or '').lower().strip())
    value = re.sub(r'^(?:(?:그러니까|즉|다시\s*말해|자|이제)[,\s]+|(?:so|well|again|in other words)[,\s]+)+', '', value)
    value = re.sub(r'(?:꼭\s*기억하세요|이\s*내용은\s*중요합니다|remember\s+this|this\s+is\s+important)[.!\s]*', '', value)
    value = re.sub(r'(?:합니다|하죠|해요)(?=[.!?\s]|$)', '한다', value)
    value = re.sub(r'(?:입니다|이죠|이에요)(?=[.!?\s]|$)', '이다', value)
    # Keep punctuation carrying mathematical meaning and reject unresolved deictic repetitions.
    if MANNER_MENTION.search(value) or re.search(r'\b(?:this|that|here|there|it)\b|이것|저것|그것|여기|저기|이거|저거|'
                 r'(?:^|\s)(?:이|그|저|해당)\s+(?:방법|과정|내용|알고리즘|구조|부분|그림)', value):
        return ''
    value = re.sub(r'[\s,。!]+|\.(?!\d)', '', value)
    return value if len(compact(value)) >= 12 and '?' not in value else ''


def occurrence_locked(question: str) -> bool:
    return bool(re.search(r'처음|최초|마지막|두\s*번째|몇\s*번째|앞부분|뒷부분|'
                          r'반복|몇\s*번|횟수|두\s*번|비교|차이|'
                          r'\d+\s*(?:분|초|번\s*슬라이드)|\d+:\d+|'
                          r'\b(?:first|last|earlier|later|before|after|timestamp|repeat\w*|occurrences|compare)\b', question, re.I))


def unique_repeat_indices(indices: list[int], rows: list[dict], question: str = '') -> list[int]:
    if occurrence_locked(question):
        return list(indices)
    result = []
    for i in indices:
        key = claim_key(rows[i].get('segment_text', '')) if rows[i] else ''
        text = rows[i].get('segment_text', '')
        if alignment.incomplete(text):
            result.append(i)
            continue
        if key and any(claim_key(rows[j].get('segment_text', '')) == key for j in result):
            continue
        result.append(i)
    return result


def definition_candidates(rows: list[dict], question: str) -> list[int]:
    """Complete, topic-matching answers, not merely mentions of a queried word."""
    if not alignment.definition_question(question) or occurrence_locked(question):
        return []
    return [i for i, row in enumerate(rows) if row
            and alignment.query_coverage(effective_text(row), question) >= .5
            and alignment.answer_quality(effective_text(row), question) == 3]


def prefer_repeated_indices(selected: list[int], rows: list[dict], question: str = '',
                            relevance=None, facets=None, margin: float = 0.04,
                            allow_paraphrase: bool = True) -> tuple[list[int], list[dict]]:
    """Only substitute/swap within a repeat group; unrelated selected slots are immutable."""
    result, changes = list(selected), []
    if occurrence_locked(question):
        return result, changes
    texts = [str(row.get('segment_text') or '') for row in rows]
    keys = [claim_key(text) if not alignment.incomplete(text) else '' for text in texts]
    strength = lambda i: occurrence_signals(rows[i], question)['strength']
    strengths = [strength(i) for i in range(len(rows))]
    fixed = set()
    for pos, original in enumerate(list(result)):
        original = result[pos]
        if not texts[original] or original in fixed:
            continue
        eligible = [original]
        for i in range(len(rows)):
            if i in fixed or strengths[i] <= strengths[original] or not texts[i]:
                continue
            if i in result and result.index(i) < pos:
                continue
            exact = keys[original] and keys[i] == keys[original]
            shared = alignment.shared_claim(texts[original], texts[i]) if allow_paraphrase else None
            if not (exact or shared):
                continue
            if i not in result and not exact and not alignment.covers(texts[original], texts[i]):
                continue
            if relevance is not None and float(relevance[i]) < float(relevance[original]) - margin:
                continue
            # Shared claim wording is an independent lexical check; broad vector
            # disagreement still vetoes replacement, but a small paraphrase gap is allowed.
            if any(float(f[i]) < float(f[original]) - (margin if exact else 0.12) for f in (facets or [])):
                continue
            original_focus = alignment.focused_text(texts[original], question)
            candidate_focus = alignment.focused_text(texts[i], question)
            same_focus = alignment.same_claim(original_focus, candidate_focus)
            if question and not same_focus and alignment.focus_score(candidate_focus, question) + 0.15 < \
                    alignment.focus_score(original_focus, question):
                continue
            eligible.append(i)
        preferred = max(eligible, key=lambda i: (strength(i), i == original))
        if strength(preferred) <= strength(original) or preferred == original:
            continue
        if preferred in result:
            result[result.index(preferred)] = original
        result[pos] = preferred
        fixed.add(preferred)
        changes.append({'from_id': rows[original].get('segment_id'), 'to_id': rows[preferred].get('segment_id'),
                        'from_strength': strength(original), 'to_strength': strength(preferred),
                        'reason': 'same_claim_occurrence_preference', 'slot': pos,
                        'alignment': 'normalized_exact' if keys[original] and keys[preferred] == keys[original]
                                     else 'guarded_morphological_claim',
                        'signals': occurrence_signals(rows[preferred], question)})
    return result, changes


def order_selected_speech(rows: list[dict], question: str) -> tuple[list[int], list[dict]]:
    """Permute only selected speech: no independent source is evicted by emphasis."""
    order = list(range(len(rows)))
    if occurrence_locked(question):
        return order, []
    changes = []
    for pos in range(len(order)):
        original = order[pos]
        if not rows[original]:
            continue
        text = effective_text(rows[original])
        quality = alignment.answer_quality(text, question)
        coverage = alignment.query_coverage(text, question)
        eligible = [i for i in order[pos+1:] if rows[i]
                    and alignment.answer_quality(effective_text(rows[i]), question) > quality
                    and alignment.query_coverage(effective_text(rows[i]), question) >= max(.25, coverage - .10)]
        if not eligible:
            continue
        best = max(eligible, key=lambda i: (alignment.answer_quality(effective_text(rows[i]), question),
                   alignment.query_coverage(effective_text(rows[i]), question),
                   occurrence_signals(rows[i], question)['strength']))
        other = order.index(best)
        order[pos], order[other] = best, original
        changes.append({'from_id': rows[original].get('segment_id'), 'to_id': rows[best].get('segment_id'),
                        'reason': 'answer_bearing_speech_before_question_or_example'})
    order, repeats = prefer_repeated_indices(order, rows, question)
    # Keep a numbered-reference explanation next to its reference when both
    # were already selected. This changes no evidence membership or budget.
    for i in list(order):
        if not resolved_references(rows[i]):
            continue
        for support in speech_support(rows[i], question):
            neighbor = next((j for j in order if rows[j].get('segment_id') == support['segment_id']), None)
            if neighbor is not None and order.index(neighbor) > order.index(i) + 1:
                order.remove(neighbor)
                order.insert(order.index(i) + 1, neighbor)
                changes.append({'from_id': support['segment_id'], 'to_id': rows[i].get('segment_id'),
                                'reason': 'reference_followed_by_observed_explanation'})
    return order, changes + repeats


_QUERY_NOISE = {'what', 'why', 'how', 'does', 'the', 'this', 'that', 'about', 'explain', 'please',
                'lecture', 'lecturer', 'tell', 'me', 'is', 'are', '한번', '강의', '교수님', '설명',
                '뭐야', '무엇', '어떤', '내용', '가장', '중요', '알려줘', '설명해줘', '대해서', '역할'}


def anchor_terms(question: str) -> list[str]:
    words = re.findall(r'[^\W_]{2,}', question.lower())
    words = [re.sub(r'(?:에서는|에서|으로|에게|이란|이랑|은|는|을|를|의|가)$', '', w) if len(w) > 2 else w for w in words]
    return list(dict.fromkeys(w for w in words if w and w not in _QUERY_NOISE))[:24]


def select_entity_anchor(records: list[dict], question: str) -> tuple[dict, dict]:
    title = compact((records[0].get('entity') or {}).get('title'))
    terms = [t for t in anchor_terms(question) if compact(t) not in title]
    ranking = []
    for record in records:
        row = {'segment_id': record['segment']['id'], 'segment_text': record['segment'].get('text', ''),
               'audio_emphasis': record['segment'].get('audio_emphasis'),
               'ink_annotations': record.get('ink_annotations', []),
               'neighbor_segments': record.get('neighbor_segments', []),
               'start': record['segment'].get('start'), 'end': record['segment'].get('end')}
        text = effective_text(row)
        hits = alignment.query_coverage(text, question)
        preview = bool(re.search(r'강의를?\s*시작|살펴보겠|알아보겠|알아보고|배워보겠|'
                                 r'will (?:discuss|cover|learn)|let.s (?:start|begin)', text, re.I))
        question_only = text.rstrip().endswith('?') or bool(re.search(r'무엇일까요|어떤\s*것일까요', text))
        signals = occurrence_signals(row, question)
        quality = alignment.answer_quality(text, question) if not preview and not question_only else 0
        ranking.append((record, hits, quality, signals))
    if occurrence_locked(question):
        # Do not use emphasis to override an explicitly requested occurrence.
        direction = -1 if re.search(r'마지막|\blast\b', question, re.I) else 1
        ranking.sort(key=lambda x: (-x[1], direction * x[0]['segment'].get('start', 0), x[0]['segment']['id']))
    else:
        ranking.sort(key=lambda x: (-int(x[2]), -x[1], -x[3]['strength'],
                                    x[0]['segment'].get('start', 0), x[0]['segment']['id']))
    chosen = ranking[0][0]
    return chosen, {'method': 'answer_type_then_query_coverage_then_claim_aligned_emphasis',
                    'candidates': len(records), 'chosen_segment_id': chosen['segment']['id'],
                    'top_candidates': [{'segment_id': r['segment']['id'], 'query_hits': hits,
                                        'substantive': substantive, 'signals': signals}
                                       for r, hits, substantive, signals in ranking[:8]]}
