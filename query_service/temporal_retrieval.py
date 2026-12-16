"""Retrieve evidence for explicit video times without embedding the time value."""
import re
from .utterance_ink import PRECISE


# Snapshot timestamps describe a visible state. Use a bounded onset to find
# the act of drawing, even when the snapshot falls outside the search window.
_ONSET = """CASE WHEN a.ink_onset_method IN $precise
    AND 0 <= a.ink_onset_lo AND a.ink_onset_lo < a.ink_onset_hi
    AND a.ink_onset_hi - a.ink_onset_lo <= 0.500001
    THEN a.ink_onset_hi END"""


_KOREAN_TIME = re.compile(r'(?<!\d)(\d+)\s*분(?!\s*의\s*\d|기|할|류|석)(?:\s*(\d+)\s*초)?|(?<!\d)(\d+)\s*초(?!기|과)')
_CLOCK = re.compile(r'(?<![\w:])(\d+):([0-5]\d)(?::([0-5]\d))?(?![\d:])')


def without_time(text):
    return _KOREAN_TIME.sub(' ', _CLOCK.sub(' ', text))


def requested_time_seconds(question: str):
    matches = list(_KOREAN_TIME.finditer(question))
    clock_matches = list(_CLOCK.finditer(question))
    if len(matches) + len(clock_matches) != 1:
        return None
    if clock_matches:
        first, second, third = clock_matches[0].groups()
        if third is not None:
            if int(second) >= 60:
                return None
            return int(first) * 3600 + int(second) * 60 + int(third)
        return int(first) * 60 + int(second)
    match = matches[0]
    if match.group(1) is not None:
        seconds = int(match.group(2) or 0)
        if seconds >= 60:
            return None
        return int(match.group(1)) * 60 + seconds
    return int(match.group(3))


def run_temporal_window_queries(session, stem: str, center: float, radius: float = 30.0,
                                *, speech_radius=None, question=""):
    start, end = max(0.0, center - radius), center + radius
    args = {'stem': stem, 'start': start, 'end': end, 'center': center}
    annotations = [dict(x) for x in session.run('''
        MATCH (scene:Scene {stem:$stem})-[:HAS_ANNOTATION]->(a:AnnotationEmphasis {stem:$stem})
        OPTIONAL MATCH (:Segment {stem:$stem})-[pre:INK_BEFORE_NAMED_SPEECH]->(a)
        WITH scene,a,pre, ''' + _ONSET + ''' AS onset
        WITH scene,a,pre,onset,coalesce(onset,pre.onset_hi,a.timestamp_sec) AS at_sec
        WHERE (at_sec >= $start AND at_sec <= $end)
                           OR (pre.speech_start >= $start AND pre.speech_start <= $end)
        RETURN a.id AS annotation_id, a.type AS annotation_type, a.target_content AS target_content,
               a.handwritten_content AS handwritten_content, a.speech_interpretation AS speech_interpretation,
               a.speech_alignment AS speech_alignment, at_sec AS timestamp_sec, a.score AS score,
               a.timestamp_sec AS capture_sec, onset AS onset_hi, properties(a).ink_outline_shape AS ink_outline_shape,
               properties(a).source_snapshot_timestamp_sec AS source_snapshot_timestamp_sec,
               properties(a).writing_observation_range_sec AS writing_observation_range_sec,
               properties(a).annotation_bbox AS annotation_bbox, properties(a).target_bbox AS target_bbox,
               CASE WHEN onset IS NOT NULL THEN a.ink_onset_lo END AS onset_lo,
               CASE WHEN onset IS NOT NULL THEN a.ink_onset_method END AS onset_method,
               scene.id AS scene_id, scene.slide_number AS slide_number
        ORDER BY abs(timestamp_sec - $center), coalesce(a.score, 0) DESC, a.id LIMIT 40
    ''', precise=sorted(PRECISE), **args)]
    speech_args = args if speech_radius is None else {
        **args, 'start': max(0.0, center-speech_radius), 'end': center+speech_radius}
    # A chronological cap applied before quote matching can discard the nearest match.
    segments = [dict(x) for x in session.run('''
        MATCH (scene:Scene {stem:$stem})-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})-[:HAS_SEGMENT]->(seg:Segment {stem:$stem})
        WHERE seg.start <= $end AND seg.end >= $start
        RETURN scene.id AS scene_id, scene.source_slide_id AS slide_id, scene.slide_number AS slide_number,
               ctx.id AS context_id, seg.id AS segment_id, seg.text AS segment_text,
               seg.start AS start, seg.end AS end, seg.deictic_target AS deictic_target,
               seg.deictic_screen AS deictic_screen
        ORDER BY seg.start, seg.end, seg.id
    ''', **speech_args)]
    slides = [dict(x) for x in session.run('''
        MATCH (scene:Scene {stem:$stem})-[:USES_SLIDE]->(slide:Slide {stem:$stem})
        WHERE scene.start_sec <= $end AND scene.end_sec >= $start
          AND (coalesce(slide.slide_text, '') <> '' OR coalesce(slide.t1_structure, '') <> '')
        RETURN slide.id AS slide_id, slide.slide_number AS slide_number,
               slide.title AS title, slide.slide_text AS slide_text,
               slide.t1_structure AS t1_structure, slide.visual_asset_text AS visual_asset_text,
               slide.slide_type AS slide_type, coalesce(slide.emphasis_total, 0) AS emphasis_total,
               min(scene.start_sec) AS start_sec, max(scene.end_sec) AS end_sec
        ORDER BY CASE WHEN start_sec <= $center AND end_sec >= $center THEN 0 ELSE 1 END,
                 abs(start_sec - $center), slide_id LIMIT 8
    ''', **args)]
    visuals = [dict(x) for x in session.run('''
        MATCH (scene:Scene {stem:$stem})-[:USES_SLIDE]->(slide:Slide {stem:$stem})
              -[:HAS_VISUAL_ASSET]->(asset:VisualAsset {stem:$stem})
        WHERE scene.start_sec <= $end AND scene.end_sec >= $start
        RETURN asset.id AS visual_asset_id, asset.asset_type AS asset_type,
               asset.title AS title, asset.description AS description,
               properties(asset).raw_text AS raw_text,
               properties(asset).visual_elements_text AS visual_elements_text,
               properties(asset).visual_relations_text AS visual_relations_text,
               properties(asset).layout_text AS layout_text,
               slide.id AS slide_id, slide.slide_number AS slide_number,
               min(scene.start_sec) AS start_sec, max(scene.end_sec) AS end_sec
        ORDER BY CASE WHEN start_sec <= $center AND end_sec >= $center THEN 0 ELSE 1 END,
                 abs(start_sec - $center), visual_asset_id LIMIT 12
    ''', **args)]
    links = [dict(x) for x in session.run('''
        MATCH (seg:Segment {stem:$stem})-[r:NEW_INK_DURING|TEMPORALLY_OVERLAPS|INK_BEFORE_NAMED_SPEECH]->(a:AnnotationEmphasis {stem:$stem})
        WITH seg,a,r, ''' + _ONSET + ''' AS onset
        WHERE (coalesce(r.onset_hi,a.timestamp_sec) >= $start AND coalesce(r.onset_hi,a.timestamp_sec) <= $end
               OR r.speech_start >= $start AND r.speech_start <= $end)
          AND seg.start <= $end AND seg.end >= $start
          AND (type(r) = 'INK_BEFORE_NAMED_SPEECH'
               OR (type(r) = 'TEMPORALLY_OVERLAPS' AND onset IS NULL)
               OR (type(r) = 'NEW_INK_DURING' AND onset = r.onset_hi
                   AND a.ink_onset_lo = r.onset_lo AND seg.start <= r.onset_lo AND onset < seg.end))
        RETURN seg.id AS segment_id, seg.text AS segment_text, seg.start AS segment_start,
               seg.end AS segment_end, a.id AS annotation_id, a.target_content AS target_content,
               a.handwritten_content AS handwritten_content, coalesce(r.onset_hi,a.timestamp_sec) AS annotation_time,
               CASE WHEN type(r)='NEW_INK_DURING' THEN 'new_during_speech' ELSE r.match_method END AS match_method,
               r.onset_order AS onset_order, r.onset_count AS onset_count,
               r.semantic_alignment AS semantic_alignment
        ORDER BY annotation_time, seg.start LIMIT 80
    ''', precise=sorted(PRECISE), **args)]
    marks = {a["annotation_id"]: a for a in annotations}
    for link in links:
        mark = marks.get(link["annotation_id"])
        if link.get("match_method") == "new_during_speech" and mark is not None:
            mark.update(onset_order=link.get("onset_order"), onset_count=link.get("onset_count"))
        for key in ("onset_order", "onset_count"):
            if link.get(key) is None:
                link.pop(key, None)
    # GraphRAG links are derived from shared text units, not verified sentence-level mentions.
    entities = [dict(x) for x in session.run('''
        MATCH (e:GraphRAGEntity {stem:$stem})-[:GRAPHRAG_MENTIONED_IN_SEGMENT]->(seg:Segment {stem:$stem})
        WHERE seg.start <= $end AND seg.end >= $start
        RETURN DISTINCT e.id AS graphrag_entity_id, e.title AS graphrag_title,
               e.description AS graphrag_description, e.type AS graphrag_type
    ''', **args)]
    return {'annotations': annotations, 'segments': segments, 'slides': slides, 'visual_assets': visuals,
            'graphrag_entities': window_concepts(entities, question, segments, center), 'temporal_links': links}


def window_concepts(entities, question, segments, center, limit=4):
    """A time-local concept must have lexical support independent of pen traces."""
    def clean(value):
        return re.sub(r"\s+", "", str(value or "").casefold())

    def grams(value):
        return {value[i:i+3] for i in range(len(value)-2)}

    def support(title, parts, text, pieces):
        if not title:
            return 0
        if len(title) <= 3:
            # Preserve short symbols without treating e.g. A as a part of RAM.
            return int(bool(re.search(r'(?<![a-z0-9_])'+re.escape(title)+r'(?![a-z0-9_])', text)))
        if title in text:
            return 1
        n = len(parts & pieces)
        return n / len(parts) if n >= 2 else 0

    q = clean(without_time(question))
    query_parts = grams(q)
    lines = []
    for s in segments:
        text = clean(s.get("segment_text"))
        gap = max(s.get('start', center)-center, center-s.get('end', center), 0)
        lines.append((text, grams(text), gap))
    def rank(row):
        title = clean(row.get('graphrag_title'))
        parts = grams(title)
        asked = support(title, parts, q, query_parts)
        spoken = max((support(title, parts, t, p)/(1+d/10) for t,p,d in lines), default=0)
        return (-(2*asked+spoken), title, str(row.get('graphrag_description') or ''),
                str(row.get('graphrag_type') or ''), row.get('graphrag_entity_id',''))
    scored = [(rank(r),r) for r in entities]
    return [row for key,row in sorted(scored,key=lambda pair: pair[0]) if key[0] < 0][:limit]
