"""Recover source-checked deictic links by the observed time of the ink, not a slide snapshot."""
import json
from collections import Counter
from dataclasses import dataclass

from .linked_evidence import ink_sources_for_referents
from .temporal_evidence import temporal_cost
from .utterance_ink import CONTEXTUAL_BASIS, SPEECH_RADIUS_SEC


_AT_INK = """
MATCH (a:AnnotationEmphasis {stem:$stem})<-[r:DEICTIC_CANDIDATE]-(s:Segment {stem:$stem})
WHERE r.inference_basis=$basis AND r.resolution_status='inferred'
  AND a.annotation_id=r.annotation_id AND r.evidence_time_sec >= $lo AND r.evidence_time_sec <= $hi
  AND ($sid IS NULL OR s.id=$sid)
MATCH (s)-[ink:NEW_INK_DURING|INK_GROWS_DURING]->(a)
WHERE (type(ink)='NEW_INK_DURING' AND r.match_method='onset_during_utterance')
   OR (type(ink)='INK_GROWS_DURING' AND r.match_method='growth_during_utterance')
MATCH (scene:Scene {stem:$stem})-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})-[:HAS_SEGMENT]->(s)
WHERE EXISTS { (scene)-[:HAS_ANNOTATION]->(a) }
WITH s,a,r,scene,ctx,coalesce(ink.growth_lo,ink.onset_lo) AS lo,coalesce(ink.growth_hi,ink.onset_hi) AS hi
WHERE s.start <= lo AND lo < hi AND hi <= s.end AND abs(hi-r.evidence_time_sec)<0.001
RETURN DISTINCT s.id AS segment_id, s.text AS segment_text, s.start AS start, s.end AS end,
       ctx.id AS context_id, scene.id AS scene_id, scene.slide_number AS slide_number,
       scene.source_slide_id AS slide_id, s.deictic_target AS deictic_target,
       a.annotation_id AS source, a.id AS aid, lo,hi,r.match_method AS method
ORDER BY hi
"""


@dataclass
class Referent:
    anchor: dict
    mark: dict
    witnesses: list
    edge: dict
    note: str


def find_referents(session, stem, center, structured):
    scope = structured.get('_utterance_scope')
    if scope is not None and not scope.get('segment_id'):
        return []
    allowed = {r['annotation_id'] for r in structured.get('annotations', [])} if scope else None
    seeds, pairs = {}, []
    for row in session.run(_AT_INK, stem=stem, basis=CONTEXTUAL_BASIS, lo=center-SPEECH_RADIUS_SEC,
                           hi=center+SPEECH_RADIUS_SEC, sid=scope['segment_id'] if scope else None):
        row = dict(row)
        if allowed is not None and row['aid'] not in allowed:
            continue
        target = row['deictic_target']
        if isinstance(target, str):
            try:
                target = json.loads(target)
            except ValueError:
                continue
        if not isinstance(target, dict):
            continue
        candidates = target.get('candidates')
        ref = target.get('grounded_referent')
        if (not isinstance(candidates, list) or len(candidates) != 1
                or not isinstance(candidates[0], dict) or not isinstance(ref, dict)):
            continue
        candidate = candidates[0]
        support = ref.get('supporting_speech')
        if (target.get('resolution_status') != 'inferred' or ref.get('basis') != CONTEXTUAL_BASIS
                or ref.get('annotation_id') != row['source'] or candidate.get('annotation_id') != row['source']
                or ref.get('status') != 'inferred' or not isinstance(ref.get('target_content'), str)
                or not ref['target_content'].strip() or not ref.get('mention')
                or candidate.get('match_method') != row['method'] or not isinstance(support, list)
                or not 1 <= len(support) <= 2 or not all(isinstance(w, dict) and w.get('segment_id')
                    and isinstance(w.get('quote'), str) and w['quote'].strip() for w in support)):
            continue
        sid = row['segment_id']
        seeds[(sid, row['aid'])] = (row, ref)
        pairs.append(dict(seg=sid, source=row['source'], support_ids=[w['segment_id'] for w in support]))

    groups = []
    for sid, ann, edge in ink_sources_for_referents(session, stem, pairs):
        aid = ann['annotation_id']
        if (sid, aid) not in seeds:
            continue
        row, ref = seeds[sid, aid]
        witnesses = edge.get('_witnesses') or {}
        support = ref['supporting_speech']
        if (edge.get('inference_basis') != CONTEXTUAL_BASIS or edge['method'] != row['method']
                or not any(ref['target_content'] in (ann.get(k) or '') for k in ('target_content','handwritten_content'))
                or not all(w['segment_id'] in witnesses and witnesses[w['segment_id']]['scene_id'] == row['scene_id']
                           and w['quote'] in witnesses[w['segment_id']]['segment_text'] for w in support)):
            continue
        mark = dict(ann,timestamp_sec=row['hi'])  # Keep the separate source-frame playback timestamp.
        timing = "새 획이 관측된" if row['method']=='onset_during_utterance' else "기존 선이 늘어난"
        ids = ', '.join('['+w['segment_id']+']' for w in support)
        note = (f"문맥상 ‘{ref['mention']}’의 추정 대상: {ref['target_content']}. "
                f"이 발화 중 {timing} 필기 [{aid}] ({row['hi']:.2f}초), 대상을 말한 주변 발화 {ids}.")
        groups.append(Referent(row,mark,[witnesses[w['segment_id']] for w in support],
                               {k:v for k,v in edge.items() if k!='_witnesses'},note))
    # One mark with competing anchors must not be given a single referent or display time.
    times = Counter(g.mark['annotation_id'] for g in groups)
    return sorted((g for g in groups if times[g.mark['annotation_id']]==1),
                  key=lambda g: abs(g.mark['timestamp_sec']-center))


def align_sources(structured, groups):
    """A physically dated mark supersedes a weak overlap computed from the snapshot."""
    if not groups:
        return
    anns = {a['annotation_id']:a for a in structured.get('annotations', [])}
    segs = {s['segment_id']:s for s in structured.get('segments', [])}
    for g in groups:
        aid = g.mark['annotation_id']
        # Retain the ordinary time-window source text and its ranking cost.
        # A missing mark can still be recovered even if its snapshot was outside the window.
        anns[aid] = dict(anns.get(aid,g.mark),timestamp_sec=g.mark['timestamp_sec'])
        segs.setdefault(g.anchor['segment_id'],g.anchor)
    structured.update(annotations=list(anns.values()),segments=list(segs.values()))
    marked = {g.mark['annotation_id'] for g in groups}
    structured['temporal_links'] = [l for l in structured.get('temporal_links', []) if not (
        l.get('annotation_id') in marked and l.get('match_method')=='same_scene_observed_point_within_segment')]


def deliver_referents(structured, groups, selected, as_items, max_chars, per_item_chars):
    """Annotate ranked sources; never evict primary evidence to make a mark citable."""
    by_id = {it.linked_node_id or it.uid:it for it in selected}
    original = set(by_id)
    links = structured.get('temporal_links', [])
    for g in groups:
        sid, aid = g.anchor['segment_id'],g.mark['annotation_id']
        if sid not in original and aid not in original:
            continue
        novel = [it for it in as_items({'segments':[g.anchor,*g.witnesses],'annotations':[g.mark]})
                 if it.linked_node_id not in by_id]
        prospective = {**by_id,**{it.linked_node_id:it for it in novel}}
        if temporal_cost(prospective, prospective.keys(), links, per_item_chars) + len(g.note) + 1 > max_chars:
            continue
        selected.extend(novel)
        by_id = prospective
        by_id[sid].row = dict(by_id[sid].row or {},timed_referent_note=g.note)
        known = {r['segment_id'] for r in structured['segments']}
        structured['segments'].extend(w for w in g.witnesses if w['segment_id'] not in known)
        structured.setdefault('deictic_links',[]).append(g.edge)
