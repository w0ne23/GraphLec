"""Ground a numbered-slide request in the requested slide visits, not global relevance."""

import re
from collections import defaultdict
from .reviewed_retrieval import target_text


_NUMBER = r'[0-9]{1,4}'
_ORDINAL = r'(?:\s*(?:번째|번|st|nd|rd|th))?'
_CONNECTOR = r'\s*(?:[,·~–-]|과|와|및|하고|and)\s*'
_SEQUENCE = rf'{_NUMBER}{_ORDINAL}(?:{_CONNECTOR}#?\s*{_NUMBER}{_ORDINAL})*'
_LABEL = r'(?:슬라이드|slides?\b)'
_NUMBERED_SLIDE = re.compile(
    rf'{_LABEL}\s*#?\s*(?P<after>{_SEQUENCE})(?!\d|\s*(?:장|개|가지))'
    rf'|(?<![\w\d])(?:제\s*)?(?P<before>{_SEQUENCE})\s*{_LABEL}',
    re.IGNORECASE,
)
_RANGE = re.compile(r'\d\s*(?:번째|번)?\s*[~–-]\s*\d')
MAX_SLIDES = 8


def requested_slide_numbers(question: str) -> tuple[int, ...]:
    numbers: list[int] = []
    for match in _NUMBERED_SLIDE.finditer(question):
        text = match['after'] or match['before']
        if match['before'] and not re.search(r'(?:번째|번|st|nd|rd|th)\s*$', text, re.IGNORECASE):
            continue
        if re.match(r'\s*(?:의?\s*(?:직전|직후|이전|이후|다음|전후)|가\s*아니라)', question[match.end():]):
            return ()
        found = [int(x) for x in re.findall(_NUMBER, text)]
        if _RANGE.search(text):
            if len(found) != 2 or not 0 <= found[1] - found[0] < MAX_SLIDES:
                return ()
            found = list(range(found[0], found[1] + 1))
        numbers.extend(n for n in found if n > 0 and n not in numbers)
    return tuple(numbers) if len(numbers) <= MAX_SLIDES else ()


_VISITS = '''
    MATCH (slide:Slide {stem:$stem})<-[:USES_SLIDE]-(scene:Scene {stem:$stem})
    WHERE slide.slide_number IN $numbers
      AND NOT coalesce(properties(slide).is_synthetic, false)
      AND NOT coalesce(properties(slide).synthetic, false)
      AND ($time IS NULL OR (scene.start_sec <= $time AND $time < scene.end_sec))
'''


def _rows(session, statement, params):
    return [dict(record) for record in session.run(statement, **params)]


def _sample(rows, limit, keywords, text, priority=lambda _: 0):
    """Keep coverage for broad questions and reserve space for exact local matches."""
    if len(rows) <= limit:
        return rows
    terms = [re.sub(r'\s+', '', word).lower() for word in keywords if not word.isdigit()]

    def score(index):
        value = re.sub(r'\s+', '', text(rows[index])).lower()
        return sum(term in value for term in terms if term), priority(rows[index])

    picked = set(sorted(range(len(rows)), key=score, reverse=True)[:limit // 2])
    remaining = [i for i in range(len(rows)) if i not in picked]
    slots = limit - len(picked)
    picked.update(remaining[round(i * (len(remaining) - 1) / (slots - 1))] for i in range(slots))
    return [rows[i] for i in sorted(picked)]


def run_numbered_slide_queries(session, stem, numbers, keywords, at_time=None, *, sample=True):
    params = {'stem': stem, 'numbers': list(numbers), 'time': at_time}
    visits = _rows(session, _VISITS + '''
        RETURN slide.id AS slide_id, slide.slide_number AS slide_number, slide.title AS title,
               slide.slide_text AS slide_text, slide.t1_structure AS t1_structure,
               slide.slide_type AS slide_type, scene.id AS scene_id,
               scene.start_sec AS start_sec, scene.end_sec AS end_sec
        ORDER BY start_sec, scene_id
    ''', params)
    by_number = {}
    for visit in visits:
        by_number.setdefault(visit['slide_number'], visit)
    slides = [by_number[n] for n in numbers if n in by_number]
    structured = {'slides': slides, 'segments': [], 'visual_assets': [], 'annotations': []}
    if not slides:
        return structured

    # Use interval overlap instead of relabeling speech based on its original scene only.
    speech = _rows(session, _VISITS + '''
        MATCH (seg:Segment {stem:$stem})
        WHERE seg.start < scene.end_sec AND seg.end > scene.start_sec AND seg.start < seg.end
          AND ($time IS NULL OR (seg.start <= $time + 30 AND seg.end >= $time - 30))
        RETURN slide.id AS slide_id, slide.slide_number AS slide_number, scene.id AS scene_id,
               seg.id AS segment_id, seg.text AS segment_text,
               CASE WHEN seg.scene_id=scene.id THEN seg.deictic_screen ELSE null END AS deictic_screen,
               seg.start AS original_start, seg.end AS original_end,
               CASE WHEN seg.start < scene.start_sec THEN scene.start_sec ELSE seg.start END AS start,
               CASE WHEN seg.end > scene.end_sec THEN scene.end_sec ELSE seg.end END AS end
        ORDER BY start, segment_id, scene_id
    ''', params)
    visuals = _rows(session, _VISITS + '''
        MATCH (slide)-[:HAS_VISUAL_ASSET]->(asset:VisualAsset {stem:$stem})
        RETURN slide.id AS slide_id, slide.slide_number AS slide_number,
               asset.id AS visual_asset_id, asset.asset_type AS asset_type, asset.title AS title,
               asset.description AS description, asset.raw_text AS raw_text,
               asset.visual_elements_text AS visual_elements_text,
               asset.visual_relations_text AS visual_relations_text, asset.layout_text AS layout_text,
               min(scene.start_sec) AS start_sec, min(scene.end_sec) AS end_sec
        ORDER BY slide_number, visual_asset_id
    ''', params)
    marks = _rows(session, _VISITS + '''
        MATCH (scene)-[:HAS_ANNOTATION]->(a:AnnotationEmphasis {stem:$stem})
        WHERE a.timestamp_sec IS NOT NULL
          AND scene.start_sec <= a.timestamp_sec AND a.timestamp_sec < scene.end_sec
          AND ($time IS NULL OR abs(a.timestamp_sec - $time) <= 30)
        OPTIONAL MATCH (seg:Segment {stem:$stem})-[:TEMPORALLY_OVERLAPS]->(a)
        WHERE seg.start <= a.timestamp_sec AND a.timestamp_sec <= seg.end
        RETURN slide.id AS slide_id, slide.slide_number AS slide_number, scene.id AS scene_id,
               a.id AS annotation_id, a.type AS annotation_type, a.target_content AS target_content,
               a.handwritten_content AS handwritten_content, a.timestamp_sec AS timestamp_sec,
               a.score AS score, properties(a).evidence_event_id AS evidence_event_id,
               properties(a).speech_interpretation AS speech_interpretation,
               collect(DISTINCT {id:seg.id, text:seg.text}) AS overlapping_speech
        ORDER BY timestamp_sec, annotation_id
    ''', params)

    for kind, rows, limit, key, fields in (
        ('segments', speech, 20, 'segment_id', ('segment_text',)),
        ('visual_assets', visuals, 8, 'visual_asset_id', ('title', 'description', 'visual_relations_text')),
        ('annotations', marks, 10, 'annotation_id', ('target_content', 'handwritten_content', 'speech_interpretation')),
    ):
        grouped = defaultdict(dict)
        for row in rows:
            ident = row.get('evidence_event_id') or row[key]
            grouped[row['slide_number']].setdefault(ident, row)
        for slide in slides:
            pool = list(grouped[slide['slide_number']].values())
            if not sample:
                structured[kind].extend(pool)
                continue
            structured[kind].extend(_sample(pool, limit, keywords,
                lambda row: ' '.join(str(row.get(field) or '') for field in fields) + ' ' + target_text(row),
                lambda row: row.get('score') or 0))
    return structured


def numbered_slide_context(question, structured):
    lines = [f'질문: {question}', '지정된 슬라이드의 다음 근거만 사용한다. '
             '슬라이드 전체를 요약할 때는 제목과 본문의 주요 항목을 중심으로 쓰고, 한 예시를 전체 핵심으로 바꾸지 않는다. '
             '경계 발화의 원문 중 어느 단어가 화면 전환 전후에 나왔는지는 확인되지 않았다. '
             '필기와 발화의 시간 겹침은 의미 일치의 증거가 아니다.']
    for s in structured['slides']:
        sn = s['slide_number']
        lines.append(f"\n[슬라이드 {sn}, {s['slide_id']}] {s.get('title') or ''}\n{str(s.get('slide_text') or '')[:2400]}")
        if s.get('t1_structure'):
            lines.append(f"[배치 설명] {s['t1_structure'][:1200]}")
        for row in structured['visual_assets']:
            if row['slide_number'] == sn:
                text = ' / '.join(str(row.get(k) or '') for k in ('description', 'visual_relations_text', 'layout_text'))
                lines.append(f"[시각자료 {row['visual_asset_id']}] {text[:1200]}")
        for row in structured['segments']:
            if row['slide_number'] == sn:
                boundary = (row['start'], row['end']) != (row['original_start'], row['original_end'])
                timing = f", 겹침 {row['start']:.2f}~{row['end']:.2f}초(발화 원문은 전체)" if boundary else ''
                lines.append(f"[발화 {row['segment_id']}{timing}] {str(row.get('segment_text') or '')[:600]}")
        for row in structured['annotations']:
            if row['slide_number'] == sn:
                text = ' / '.join(str(row.get(k) or '') for k in ('annotation_type', 'target_content', 'handwritten_content'))
                lines.append(f"[표시 {row['annotation_id']} · {row['timestamp_sec']:.2f}초] {text[:700]}")
                linked = [x['text'] for x in row['overlapping_speech'] if x['text']]
                if linked:
                    lines.append('[시간 겹침 발화] ' + ' / '.join(linked)[:650])
    return '\n'.join(lines)
