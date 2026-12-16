"""Pair a visible connector with speech about its endpoints; overlap alone is not meaning."""
import json
import re

from .claim_alignment import normalize_spellings, tokens


SCREEN_QUERY = """
MATCH (a:AnnotationEmphasis {stem:$stem})-[r:CONNECTS_ENDPOINT {index:0}]->(x:ScreenTarget),
      (a)-[:CONNECTS_ENDPOINT {index:1}]->(y:ScreenTarget)
WITH a,r,x,y,
 [(m:AnnotationEmphasis)-[:MARKS_TARGET]->(x) | m{.id,.type}] AS mx,
 [(m:AnnotationEmphasis)-[:MARKS_TARGET]->(y) | m{.id,.type}] AS my,
 [(g:Segment)-[:TEMPORALLY_OVERLAPS]->(a) WHERE g.scene_id=a.scene_id AND g.stem=a.stem |
   g{.id,.text,.start,.end}] AS utterances
WHERE (size($slides)=0 OR a.slide_id IN $slides)
AND (a.id IN $ids OR any(m IN mx+my WHERE m.id IN $ids) OR any(g IN utterances WHERE g.id IN $ids))
RETURN a.id AS arrow, a.slide_id AS slide_id, a.source_snapshot_timestamp_sec AS snapshot_sec,
 r.role AS role, x{.label,.row,.column} AS x,y{.label,.row,.column} AS y,mx,my,utterances
"""


def _describe(end):
    if end.get('row') and end.get('column'):
        return f"‘{end['row']}’ 행의 ‘{end['column']}’ 칸"
    return f"‘{end['label']}’"


def _paired_utterance(utterances, ends, sec, anchors):
    # A table cell is identified by its headers, not by a generic label like "empty cell".
    keys = [{normalize_spellings(name.strip().casefold()) for name in (
        (end['row'],end['column']) if end.get('row') and end.get('column') else (end['label'],))} for end in ends]
    if not all(keys) or not (keys[0] - keys[1]) or not (keys[1] - keys[0]):
        return None
    candidates = []
    for g in utterances:
        start, end, text = g.get('start'), g.get('end'), g.get('text')
        if start is None or end is None or end <= start or not start <= sec <= end+5 or not text:
            continue
        spoken = normalize_spellings(text.casefold())
        if all(_mentions(name, spoken) for name in keys[0] | keys[1]):
            candidates.append(g)
    if candidates:
        return min(candidates, key=lambda g:(g['id'] not in anchors, abs(sec-g['end']), g['id']))


def _mentions(name, spoken):
    # An isolated Korean label and that same noun followed by a particle can tokenize differently.
    pattern = r'(?<!\w)' + r'\s+'.join(re.escape(part) for part in name.split())
    if re.search(r'[가-힣]$',name):
        pattern += r'(?:(?:으로|에서|에게|이랑|이라(?:는|고)?|라는|라고|은|는|이|가|을|를|의|에|와|과|로|도|만))*'
    return bool(re.search(pattern + r'(?!\w)', spoken))


def select_screen_evidence(rows, question, anchors, *, at=None, slide=None, mark_types=()):
    words = tokens(question)
    ranked = []
    for row in rows:
        sec = row['snapshot_sec']
        n = int(row['slide_id'].rsplit('_',1)[-1])
        if sec is None or (slide is not None and slide!=n) or (at is not None and abs(at-sec)>5):
            continue
        ends, marks = [row['x'],row['y']], [row['mx'],row['my']]
        hits = [words & tokens(' '.join(filter(None,end.values()))) for end in ends]
        types = {'arrow', *(m['type'] for group in marks for m in group)}
        if mark_types and not types.intersection(mark_types):
            continue
        both = bool(hits[0] and hits[1] and len(hits[0] | hits[1]) >= 2)
        if not both and not (mark_types and any(hits)):
            continue
        if row['role']=='head':
            ends.reverse()
            marks.reverse()
        ids = [m['id'] for group in marks for m in group] + [row['arrow']]
        utterances = row['utterances']
        speech = sorted({g['id'] for g in utterances} & anchors)
        marked = len(set(ids) & anchors)
        if not marked and not speech:
            continue
        parts = []
        for end,group in zip(ends,marks):
            part = _describe(end)
            if group:
                kind = {'circle':'동그라미','underline':'밑줄'}[group[0]['type']]
                part += f"({kind} 표시)"
            parts.append(part)
        fact = (f"화면의 화살표는 {parts[0]}에서 {parts[1]} 쪽을 가리킵니다." if row['role']!='end'
                else f"화면에 그은 선은 {parts[0]}와 {parts[1]} 사이를 잇습니다.")
        ref = dict(annotation_ids=ids, slide_number=n, snapshot_sec=sec, description=fact,
                   overlapping_retrieved_segments=speech)
        ref['paired_utterance'] = _paired_utterance(utterances, ends, sec, anchors)
        ranked.append(((both,len(hits[0]|hits[1]),bool(ref['paired_utterance']),
                        bool(marked) and bool(speech),bool(speech),marked),ref))
    if not ranked:
        return []
    ranked.sort(key=lambda pair: (pair[0], -pair[1]['snapshot_sec']),reverse=True)
    return [ranked[0][1]]


def screen_context(ref):
    return ref['description'].rstrip('.') + ' (' + ', '.join(ref['annotation_ids']) + ').'


def screen_prompt(ref):
    quote = ref['paired_utterance']
    if not quote:
        return '[화면 관찰] ' + screen_context(ref) + ' 이 표시의 이유를 시간 겹침만으로 단정하지 않는다.'
    citation = ', '.join([quote['id'], *ref['annotation_ids']])
    return (f"[같은 장면의 발화와 필기]\n발화 원문 ({quote['id']}): {quote['text']}\n"
            f"화면 관찰: {screen_context(ref)}\n"
            f"결합 인용: ({citation}). 이 묶음은 위 발화와 화면에 한정되며 다른 시점의 발화는 포함하지 않는다.")


def paired_answer_guidance(ref):
    return (f"\n[필기가 있는 장면에 대한 답변]\n"
            "위 기본 요약 형식 대신 질문에 맞는 길이를 택한다. 위치나 대상만 묻는 질문은 짧게 답한다. "
            "왜 그렇게 표시했는지, 무엇을 뜻하는지 묻는다면 학생에게 그 예제를 다시 설명하듯 한 단락으로 답한다. "
            "근거가 충분하면 3~4개의 짧은 문장을 쓴다. 첫 문장은 강의자가 이 예제에서 무엇을 어떻게 보았는지에 답한다. "
            "이어서 실제 표시의 모양과 출발점·도착점(또는 표시 대상)을 그 판단과 연결하고, "
            "학생이 혼동할 다른 해석이나 처리 방법과 무엇이 달라지는지도 근거가 있을 때 풀어 준다. "
            "‘관련이 있다’거나 대상 이름만 바꾸어 결론을 반복하는 것으로 이유를 대신하지 않는다. "
            "표시 자체를 묘사하는 데서 끝내지 말고 왜 그런 결정을 내릴 수 있는지 풀어 쓴다. "
            "다른 시점의 발화가 이유를 보충하면, 그 발화가 실제로 말한 내용만 별도 문장에 해당 ID로 인용한다. "
            "두 시점의 인용을 하나로 몰아 쓰지 않는다. '가능하다'를 필수 규칙으로 바꾸거나, 예제를 일반화하거나, "
            "단어 또는 시각이 겹친다는 이유로 의도를 지어내지 않는다. 이유를 확인할 수 없으면 관찰까지만 답한다.\n"
            'JSON 객체 {"scene":{"text":"...","sources":["..."]},"support":[{"text":"...","sources":["..."]}]}로 답한다. '
            "scene.text에는 같은 장면에서 학생이 이해해야 할 판단과 그 판단을 보여주는 표시를 연결해 쓴다. "
            "둘을 서로 다른 항목으로 나누지 않는다. 이 예제에서 선택한 해석이 다른 해석과 어떻게 다른지가 "
            "질문을 풀어주는 핵심이라면 생략하지 않는다. 문체는 예제를 옆에서 설명하는 자연스러운 한국어 존댓말로 쓴다. "
            f"scene.sources에는 실제 사용한 ID만 쓴다. 이 장면의 발화 ID는 {ref['paired_utterance']['id']}, "
            f"표시 ID는 {', '.join(ref['annotation_ids'])}이다. 관찰만 확인되면 표시만 인용한다. "
            "support에는 다른 시점의 설명이 실제로 도움이 될 때만 그 내용과 출처를 쓴다. 없으면 빈 배열이다. "
            "text에는 ID나 출처 번호를 적지 않는다. 근거가 부족해 답할 수 없으면 scene은 null이고 support는 빈 배열이다.")


_SOURCE_ID = re.compile(r'(?<![\w/])(?:[a-z][\w-]*/)+[\w-]+', re.ASCII)


def render_paired_answer(raw, evidence_context):
    # Format the model's explicit attributions; never silently add a missing mark or segment.
    known = set(_SOURCE_ID.findall(evidence_context))
    content = json.loads(raw)
    if not isinstance(content, dict) or not isinstance(content.get('support'), list):
        raise ValueError('Invalid paired answer format')
    parts = []
    for block in [content.get('scene'), *content['support']]:
        if not isinstance(block, dict):
            continue
        text, ids = block.get('text'), block.get('sources')
        if not isinstance(text, str) or not text.strip() or not isinstance(ids, list) or not ids:
            continue
        if not all(isinstance(key,str) and key in known for key in ids):
            continue
        parts.append(text.strip().rstrip('.。') + ' (' + ', '.join(dict.fromkeys(ids)) + ').')
    return ' '.join(parts) or '제공된 근거만으로는 답변하기 어렵습니다.'


def jointly_cited(ref, answer):
    quote = ref['paired_utterance']
    if not quote:
        return False
    expected = {quote['id'], *ref['annotation_ids']}
    return any(expected <= set(re.findall(r'(?:segment|annotation)/\d+\b', group))
               for group in re.findall(r'\(([^()\n]*)\)',answer))
