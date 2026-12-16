"""Evidence of instructional emphasis within a topic is not an explicit ranking."""
from __future__ import annotations

import re

from .claim_alignment import tokens
from .occurrence_ranking import compact, occurrence_signals
from .reviewed_context import motion_meaning, screen_refs
from .utterance_ink import SPEECH_RADIUS_SEC, timing_class


# Fetch marks by the *topic slide*, not by expecting the name of the parent
# concept in every child label. Revisited slides remain separate occurrences.
_SCENES = """
MATCH (scene:Scene {stem:$stem})-[:USES_SLIDE]->(slide:Slide {stem:$stem})
WHERE slide.id IN $slide_ids
MATCH (scene)-[:HAS_ANNOTATION]->(a:AnnotationEmphasis {stem:$stem})
WHERE a.type <> 'cross' AND coalesce(a.confidence,'') <> 'low'
WITH scene, slide, a ORDER BY a.timestamp_sec, a.id
WITH scene, slide, collect(a {
    annotation_id:a.id, annotation_type:a.type, .target_content, .handwritten_content,
    .score, .timestamp_sec, .confidence, .evidence_event_id, .source_snapshot_timestamp_sec,
    .annotation_bbox, .target_bbox, onset_lo:a.ink_onset_lo, onset_hi:a.ink_onset_hi,
    onset_method:a.ink_onset_method, scene_id:scene.id, slide_id:slide.id,
    slide_number:slide.slide_number
}) AS marks
CALL {
    WITH slide
    MATCH (ge:GraphRAGEntity {stem:$stem})-[:GRAPHRAG_APPEARS_IN]->(slide)
    RETURN collect(DISTINCT ge.title) AS concepts
}
MATCH (scene)-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})-[:HAS_SEGMENT]->(s:Segment {stem:$stem})
WHERE s.start IS NOT NULL AND s.end IS NOT NULL
WITH scene, slide, marks, concepts, ctx, s ORDER BY s.start, s.id
RETURN scene.start_sec AS scene_start, scene.id AS scene_id, marks, concepts,
       slide.t1_structure AS structure, collect(s {
    segment_id:s.id, segment_text:s.text, .start, .end, .audio_emphasis,
    .deictic_screen, .deictic_target, scene_id:scene.id, context_id:ctx.id,
    slide_id:slide.id, slide_number:slide.slide_number
}) AS speech
ORDER BY scene_start, scene_id
"""

_LAYOUT = set("항목 요소 정보 표시 연결 왼쪽 오른쪽 부분 위쪽 아래쪽 밑줄 동그라미 화살표 전체 내용 사이 그림".split())
_PRIORITY = re.compile(r"(?:가장|제일)\s*(?:중요|핵심|강조)")
_CONTRAST = re.compile(r"구[분별]\s*(?:하는\s*)?(?:기준|방법)|차이(?:점|가|는|를|\s|$)|비교해")
_NON_TOPICS = _LAYOUT | {"강의", "수업", "교수님", "강사", "오늘", "이번"}
_SCOPED = ("cause", "key_point", "emphasis")


def intent_contract(question, obj):
    """Only accept topic anchors the student actually wrote, never inferred answers."""
    mode = obj.get("priority_mode")
    if mode in ("none", "rank"):
        return {"choose_top_member": mode == "rank", "priority_mode": mode}
    terms = obj.get("topic_terms")
    if mode in _SCOPED and isinstance(terms, list):
        anchors = []
        for term in terms:
            if not isinstance(term, str) or len(term) > 80 or not matches(question, [term.strip()]):
                continue
            for word in term.split():
                if (2 <= len(compact(word)) <= 48 and word not in _NON_TOPICS
                        and matches(question, [word]) and word not in anchors):
                    anchors.append(word)
        if anchors:
            return {"choose_top_member": False, "priority_mode": mode, "topic_terms": anchors[:4]}
    return {"choose_top_member": obj.get("choose_top_member") is True}


def topic_terms(question, extract_keywords, contract=None):
    if contract and "priority_mode" in contract:
        return contract.get("topic_terms", [])
    # Compatibility for older classifiers or an unavailable intent service.
    match = _PRIORITY.search(question)
    if not match or _CONTRAST.search(question):
        return []
    prefix = question[:match.start()].strip()
    # A comparison of named alternatives is not a request to infer a topic's focus.
    if re.search(r"(?:중에?|사이에서|가운데|보다)\s*$", prefix):
        return []
    return [w for w in extract_keywords(prefix) if w not in _NON_TOPICS]


def matches(text, terms):
    text = str(text or "").lower()
    return any(re.search(r"(?<![a-z0-9_])" + re.escape(w.lower()) + r"(?![a-z0-9_])", text)
               if w.isascii() else compact(w) in compact(text) for w in terms)


def topic_slides(slides, terms, question):
    aspect = tokens(question) - tokens(" ".join(terms))

    def priority(row):
        title, body = row.get("title"), row.get("slide_text") or ""
        description = " ".join([title or "", body, row.get("t1_structure") or ""])
        return (sum(matches(title, [term]) for term in terms),
                sum(matches(body[:120], [term]) for term in terms), len(aspect & tokens(description)))
    ranked = sorted((s for s in slides if s.get("slide_id") and
                     (matches(s.get("title"), terms) or matches(s.get("slide_text"), terms))),
                    key=priority, reverse=True)
    return [r for r in ranked if priority(r) == priority(ranked[0])][:2]


def topic_speech(rows, terms, pages):
    """Keep on-topic explanations even when the slide is absent or bears no marks."""
    page_ids = {p["slide_id"] for p in pages}
    starts = [p["start_sec"] for p in pages if p.get("start_sec") is not None]
    hits = []
    for row in rows:
        text = row.get("segment_text") or ""
        coverage = sum(matches(text, [term]) for term in terms)
        if not coverage or not row.get("segment_id"):
            continue
        # A transition may start before the slide changes. A page match is a
        # preference, not a condition, and very short fragments provide less context.
        start, end = row.get("start"), row.get("end")
        crosses = start is not None and end is not None and any(start < t < end for t in starts)
        score = (coverage, crosses or row.get("slide_id") in page_ids, min(len(compact(text)), 80),
                 row.get("direct_relevance") or 0)
        hits.append((score, row))
    hits.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in hits[:4]]


def _referenced_marks(row):
    refs = list(screen_refs(row))
    if not motion_meaning(row, refs):
        return set()
    return {r["mark_id"] for r in refs if r.get("mark_id")}


def _links(speech, marks):
    named = [tokens(s.get("segment_text") or "") - _LAYOUT for s in speech]
    grounded = [_referenced_marks(s) for s in speech]
    seen = set()
    for mark in marks:
        if mark.get("confidence") == "low" or mark.get("annotation_type") == "cross":
            continue
        key = mark.get("evidence_event_id") or mark["annotation_id"]
        label = mark.get("handwritten_content") or mark.get("target_content") or ""
        terms = tokens(label) - _LAYOUT
        at = mark.get("onset_hi")
        if at is None:
            at = mark.get("timestamp_sec")
        if key in seen or at is None:
            continue
        near, direct = [], []
        for i, row in enumerate(speech):
            if row["scene_id"] != mark["scene_id"]:
                continue
            if mark["annotation_id"] in grounded[i]:
                direct.append(i)
            if row["start"] - SPEECH_RADIUS_SEC <= at <= row["end"] + SPEECH_RADIUS_SEC:
                near.append(i)
        shared = {term for i in near for term in named[i] & terms}
        # An observation near a sentence does not identify its subject.
        if not direct:
            if not shared or len(shared) < 0.65 * len(terms):
                continue
            # Tokenization can drop digits from labels such as A1 and A2.
            numbers = set(re.findall(r"\d+", label))
            if numbers and not numbers.issubset(re.findall(
                    r"\d+", " ".join(speech[i].get("segment_text") or "" for i in near))):
                continue
        aligned = direct or [i for i in near if named[i] & terms]
        precise = [i for i in aligned if timing_class(mark, speech[i]) == "new_during_speech"]
        if direct:
            method = "resolved_reference"
        elif precise:
            aligned = precise
            method = "new_during_speech"
        else:
            method = "nearby_named_observation"
        seen.add(key)
        yield dict(mark=mark, terms=shared or terms, at=at, aligned=aligned, method=method)


def rank_passages(speech, marks, concepts=(), structure=""):
    """Group independent observations sharing a named target, never just a timestamp."""
    names = set().union(*(tokens(t) for t in concepts)) - _LAYOUT
    visual = tokens(structure or "") - _LAYOUT
    links = list(_links(speech, marks))
    for anchor in links:
        group = [anchor]
        shared_names = anchor["terms"] & names
        for r in sorted(links, key=lambda x: abs(x["at"] - anchor["at"])):
            if (len(group) == 3 or abs(r["at"] - anchor["at"]) > 2 * SPEECH_RADIUS_SEC):
                break
            if (r["mark"]["scene_id"] == anchor["mark"]["scene_id"]
                    and r["terms"] & shared_names and not any(r["terms"] == g["terms"] for g in group)):
                group.append(r)
        indices = sorted({i for r in group for i in r["aligned"]})
        # Preserve the connective speech between fragments of the same explanation.
        related = [s for s in speech[max(0, indices[0]-2):indices[-1]+1]
                   if s["scene_id"] == anchor["mark"]["scene_id"]
                   and s["end"] >= speech[indices[0]]["start"] - SPEECH_RADIUS_SEC]
        related = related[-6:]
        if any(speech[i] not in related for i in indices):
            continue
        signals = [occurrence_signals(speech[i]) for i in indices]
        ink = sum(max(0, float(r["mark"].get("score") or 0)) for r in group)
        audio = max(s["audio_score"] for s in signals)
        spoken = max(s["spoken_importance"] for s in signals)
        # Bound each signal; a single high-scoring stroke should not swamp
        # independent marks and repeated speech about the same object.
        support = len({compact(speech[i]["segment_text"]) for i in indices})
        # Credit the same named subject appearing in the diagram, not a layout
        # word or verb repeated in otherwise unrelated observations.
        corroborated = len(shared_names & visual)
        score = (ink / (3 + ink) + support / (2 + support) + min(audio / 10, 1) * .3
                 + spoken * .25 + corroborated / (2 + corroborated))
        yield dict(score=score, speech=related, marks=[r["mark"] for r in group],
                   links=[dict(mark=r["mark"]["annotation_id"], method=r["method"],
                               speech=[speech[i]["segment_id"] for i in r["aligned"]]) for r in group])


def topic_passage(session, stem, slides):
    ids = [r["slide_id"] for r in slides]
    if not ids:
        return None
    scenes = session.run(_SCENES, stem=stem, slide_ids=ids)
    return max((p for scene in scenes for p in rank_passages(
                   scene["speech"], scene["marks"], scene["concepts"], scene["structure"])),
               key=lambda p: p["score"], default=None)


def explanatory_sources(items, selected, topic, *, retain_direct=True):
    """Retain verified scope and original, topic-bearing speech even without a winner."""
    by_id = {it.linked_node_id: it for it in items if it.linked_node_id}
    keep = dict.fromkeys(it.linked_node_id for it in selected)
    # A reason or example may not repeat its subject. Its verified excerpt
    # still belongs in the writer context, independently of keyword overlap.
    if retain_direct:
        keep.update(dict.fromkeys(it.linked_node_id for it in items
                                  if it.kind == "segment" and (it.row or {}).get("direct_answer_quote")))
    keep.update(dict.fromkeys(topic["ids"]))
    for kind, limit in (("segment", 4), ("slide_text", 2)):
        matches_topic = [it for it in items if it.kind == kind
                         and matches((it.row or {}).get("segment_text") or it.text, topic["terms"])]
        keep.update(dict.fromkeys(it.linked_node_id for it in matches_topic[:limit]))
    # Native text profiles have no segment/slide nodes. An existing quote on a
    # subtopic must not disqualify the original text or the topic definitions.
    units = [it.linked_node_id for it in items
             if (it.linked_node_id or "").startswith("graphrag/text_unit/")
             and matches(it.text, topic["terms"])]
    keep.update(dict.fromkeys(units[:2]))
    concepts = [it.linked_node_id for it in items if it.kind == "graphrag_entity"
                and matches(it.text, topic["terms"])]
    keep.update(dict.fromkeys(concepts[:2]))
    return [by_id[sid] for sid in keep if sid in by_id]


def guidance(links, mode="key_point"):
    labels = {"resolved_reference": "지시 대상 해석과 연결된 표시",
              "new_during_speech": "발화 중 새 획과 표현이 일치한 표시",
              "nearby_named_observation": "주변 발화와 대상이 겹치는 화면 관측(발화 중 그렸다는 뜻은 아님)"}
    task = {
        "cause": "첫 문장은 순위의 유무가 아니라 질문의 현상이 왜 발생하는지 공통 원리를 말하라. 원인과 결과를 구분하고, "
                 "특정 조건에서만 추가되는 요인은 그 조건과 함께 따로 설명하라. "
                 "한 경우가 다른 경우보다 크다는 비교를 모든 원인 중 1위라는 뜻으로 바꾸지 말라.",
        "emphasis": "강사가 실제로 무엇을 강조했는지 관찰 가능한 단서를 근거로 설명하라. "
                    "강사의 직접 발언과 필기·반복 등으로부터 해석한 내용을 구별하라.",
        "key_point": "질문 주제에서 무엇이 왜 중요한지 구체적인 역할과 그 역할이 필요한 상황으로 설명하라. "
                     "강의 내용을 바탕으로 한 해석과 강사의 직접 발언을 구별하라.",
    }[mode]
    return "\n".join([
        task,
        "특정 항목의 순위를 직접 명시한 근거는 확인되지 않았다. 근거의 범위 안에서 답하고, "
        "우열에 대한 단서가 꼭 필요하면 마지막에 짧게 덧붙여라. 검색 순서나 표시 횟수는 순위가 아니다. "
        "각 주장의 바로 뒤에 사용한 원문 출처 ID를 인용하라. 필기는 근거로 사용했을 때만 인용하고, "
        "표시의 형태는 질문에 필요할 때만 설명하라.",
        *(f"{labels[r['method']]}: {r['mark']} / {', '.join(r['speech'])}" for r in links),
    ])
