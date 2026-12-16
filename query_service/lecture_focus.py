"""Find representative, citable explanations, not a winner among alternatives."""
from __future__ import annotations

import re
from collections import Counter

from .occurrence_ranking import compact, occurrence_signals


# Match *only* unqualified takeaways. Leave named topics, locations and
# comparisons ("... 중", "... 자원") to the ordinary scoped retrieval path.
_LECTURE = (r"(?:이|이번|오늘의?|해당|전체)?(?:영상)?(?:강의|수업|동영상|영상)"
            r"(?:전체|전반|내용)?(?:에서|의|를|을|중|는|은|에)?(?:도|는)?")
_SPEAKER = r"(?:교수님?|선생님?|강사님?|강의자)(?:께서|이|가|는)?"
_FOCUS = re.compile(
    rf"^(?:{_SPEAKER})?(?:{_LECTURE})?(?:{_SPEAKER})?"
    r"(?:가장|제일|꼭|반드시|딱|단|진짜|특히|직접|명시적으로|하나만|한가지만)*"
    r"(?:핵심(?:적인)?|중요(?:한|하게|하다고|하다는|하신)|"
    r"기억(?:한다면|해야할|해야하는|할)|강조(?:한|하신|된|하셨던))"
    r"(?:직접|명시적으로|강조|말씀|얘기|말|언급|설명|짚어|하신|하셨던|한|했던|생각하는)*"
    r"(?:핵심|주제|개념|내용|포인트|요점|사항|메시지|부분|말|한마디|것|거|게)*"
    r"(?:들)?(?:이|가|을|를|은|는|만|으로|중에)?"
    r"(?:(?:딱)?(?:하나|한|두|세|[0-9]+)(?:개|가지|문장|줄|마디)?(?:으로|로|만|를|을)?)?"
    r"(?:(?:좀|다시)?(?:요약|정리|설명|추려|골라|꼽아|알려|뽑아|말해)(?:해|해줘|해주세요|해봐|줘|줘요|주세요|줄래요?)?"
    r"|(?:뭐|무엇|뭔|어떤거)[가-힣]{0,8}|인가요?|이야|죠|예요|에요|야|요|지|일까|까|한다면|라면)?"
)


def lecture_focus_mode(question: str) -> str | None:
    text = compact(question)
    if not _FOCUS.fullmatch(text):
        return None
    if re.search(r"교수|선생|강사|강의자|직접|명시적으로|말씀|언급|강조|라고한|다고한", text):
        return "reported"
    return "synthesis"


def focus_instruction(mode: str) -> str:
    if mode == "reported":
        task = ("강사가 실제로 강조하거나 중요하다고 말한 내용을 원문으로 확인한다. "
                "최상위 순위를 직접 밝힌 발화가 없다면 단일 1위라고 하지 말고, "
                "중요하다고 명시한 내용과 앞뒤 맥락을 구분하여 답한다.")
    else:
        task = ("강의 전체의 학습 요점을 묻는 질문이다. 항목 간 우열을 판정하는 질문이 아니다. "
                "강의의 여러 구간에서 설명하는 개념 사이의 관계를 종합하여, "
                "‘이 강의의 핵심은 …’에 해당하는 구체적인 결론부터 말하고 이유를 설명한다. "
                "제목이나 키워드만 나열하지 않는다. 강사가 직접 순위를 매길 필요는 없다.")
    return (task + " 검색 순위, 개념의 빈도나 표시만으로 강사가 직접 순위를 매겼다고 단정하지 않는다. "
            "각 설명 바로 뒤에 실제로 뒷받침하는 발화나 슬라이드의 출처 ID를 인용한다. "
            "표시를 실제 근거로 사용한 경우에만 해당 표시도 인용한다.")


_RANK_CUE = re.compile(r"(?:가장|제일|무엇보다|최고로).{0,12}(?:중요|핵심|기억|강조)")


def select_focus_sources(graph: dict, mode: str, core_score, limit: int) -> dict:
    entities = sorted(graph.get("graphrag_entities", []), key=core_score, reverse=True)
    weights = {compact(e["graphrag_title"]): core_score(e) for e in entities if e.get("graphrag_title")}
    peak = max(weights.values(), default=0) or 1
    rows = [r for r in graph.get("segments", []) if r.get("segment_id") and r.get("segment_text")]
    rows.sort(key=lambda r: (r.get("start") or 0, r["segment_id"]))
    # Reuse the same occurrence-level signals as in topic retrieval. A
    # lecture-wide rank is not a substitute for a lecturer's explicit words.
    signals = [occurrence_signals(r) for r in rows]
    texts = [compact(r["segment_text"]) for r in rows]
    windows = [int((r.get("start") or 0) // 60) for r in rows]
    hits = [[t for t in weights if len(t) > 1 and t in text] for text in texts]
    seen_concepts, seen_windows = Counter(), Counter()
    chosen, used_text = {}, set()
    speech_budget = max(1, limit // 2)

    def cue(i):
        if mode != "reported" or not signals[i]["spoken_importance"]:
            return 0
        return 2 if _RANK_CUE.search(texts[i]) else 1

    def priority(i):
        # Diminishing returns for the same concepts and minute. Prefer
        # complete explanations over a heading or a trailing fragment.
        centrality = sum(weights[t] / (1 + seen_concepts[t]) for t in hits[i][:2]) / peak
        score = (centrality + signals[i]["strength"]) * min(1, len(texts[i]) / 28)
        if not re.search(r"[다죠요.!]$", rows[i]["segment_text"].strip()):
            score *= 0.5
        return cue(i), score / (1 + seen_windows[windows[i]]), -seen_windows[windows[i]], len(texts[i])

    def add(i):
        if len(chosen) >= speech_budget or not texts[i] or texts[i] in used_text:
            return
        chosen[rows[i]["segment_id"]] = (rows[i], signals[i])
        seen_concepts.update(hits[i])
        seen_windows[windows[i]] += 1
        used_text.add(texts[i])

    while len(chosen) < speech_budget:
        remaining = (i for i, text in enumerate(texts)
                     if text and text not in used_text and rows[i]["segment_id"] not in chosen)
        index = max(remaining, key=priority, default=None)
        if index is None:
            break
        add(index)
        # Keep the subject of a brief cue or a split transcript sentence.
        for j in (index - 1, index + 1):
            if not 0 <= j < len(rows):
                continue
            left, right = (rows[j], rows[index]) if j < index else (rows[index], rows[j])
            continued = (j < index and left.get("scene_id") == right.get("scene_id")
                         and not re.search(r"[다죠요.!?]$", left["segment_text"].strip()))
            if (cue(index) or continued) and left.get("end") is not None and right.get("start") is not None:
                if 0 <= right["start"] - left["end"] <= 5:
                    add(j)

    segments, marks = [], {}
    for row, signal in chosen.values():
        segments.append(dict(row, occurrence_signals=signal))
        for mark in row.get("ink_annotations") or ():
            if mark.get("id") not in signal["ink_annotation_ids"]:
                continue
            # For a global takeaway, reserve the remaining slots for other
            # passages rather than several strokes from the same utterance.
            key = row["segment_id"]
            if key in marks and (marks[key]["score"] or 0) >= (mark.get("score") or 0):
                continue
            marks[key] = dict(
                annotation_id=mark["id"], annotation_type=mark.get("type"),
                target_content=mark.get("target"), handwritten_content=mark.get("handwritten"),
                timestamp_sec=mark.get("time"), score=mark.get("score"),
                scene_id=row.get("scene_id"), slide_number=row.get("slide_number"),
                slide_id=row.get("slide_id"), segment_id=row["segment_id"],
            )
    slides = {s["slide_id"]: s for s in graph.get("slides", []) if s.get("slide_id")
              and s.get("slide_number") is not None}
    linked = dict.fromkeys(r.get("slide_id") for r in segments)
    pages = [slides[sid] for sid in linked if sid in slides] if segments else list(slides.values())
    unique_marks = {mark["annotation_id"]: mark for mark in marks.values()}
    return {"segments": segments, "annotations": list(unique_marks.values())[:3],
            "slides": pages[:3], "graphrag_entities": entities[:3]}
