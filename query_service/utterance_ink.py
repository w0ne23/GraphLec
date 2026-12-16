"""Separate an ink onset during an utterance from a nearby snapshot of ink."""
import math
import json
import re
import unicodedata

try:
    from pipeline.contextual_deixis import BASIS as CONTEXTUAL_BASIS
    from pipeline.ink_before_speech import PRECISE
except ModuleNotFoundError:
    from app.backend.pipeline.contextual_deixis import BASIS as CONTEXTUAL_BASIS
    from app.backend.pipeline.ink_before_speech import PRECISE


_QUOTED = re.compile(r"""["'‘“「]([^"'’”」]+)["'’”」]""")
_SPEECH = re.compile(r"발화|말씀|말[할한했하씀]|하셨|설명[하할한]|(?:교수님|강사님).*때|\b(?:said|saying|utterance|speaking)\b", re.I)
_REFERENCE = re.compile(r"이거|저거|그거|이것|그것|저것|이게|그게|저게|이건|그건|저건|가리[키킨켜]|짚[은었으]|새로\s*(?:그|썼|쓴|적)|\b(?:refer to|point(?:ed|ing) at|just drew|just wrote)\b", re.I)
SPEECH_RADIUS_SEC = 5
MANNER_MENTION = re.compile(r"(?<!\w)(?:[이그저요고조]렇게(?:까지|만|도|요)?|[이그저요]런\s+식으로|"
                            r"[이그저]와\s*같이|[이그저]처럼|like (?:this|that)|in (?:this|that) way)(?!\w)", re.I)


def speech_scoped(question):
    return bool(_QUOTED.search(question) or _SPEECH.search(question) or _REFERENCE.search(question)
                or re.search(r"(?<!\w)[얘걔쟤](?:가|를|는|랑|하고|한테)?(?![가-힣])",question)
                or MANNER_MENTION.search(question))


def _conditional_form(text):
    # Normalize a conditional paraphrase for retrieval, never in the quoted evidence.
    def ending(m):
        stem = m[1]
        final = (ord(stem[-1]) - ord("가")) % 28
        return stem + ("면" if final in (0, 8) else "으면")
    return re.sub(r"([가-힣]+)게\s*되면(?=\W|$)", ending, text)


def anchor_segment(segments, question, center):
    norm = lambda s: re.sub(r"[^\w]", "", unicodedata.normalize("NFC", s).casefold())
    quotes = [norm(x) for x in _QUOTED.findall(question)]
    candidates = [s for s in segments if s["end"] >= center-SPEECH_RADIUS_SEC
                  and s["start"] <= center+SPEECH_RADIUS_SEC and s["start"] < s["end"]]
    if quotes:
        exact = [s for s in candidates if any(q and q in norm(s["segment_text"]) for q in quotes)]
        if exact:
            candidates = exact
        else:
            contextual = [norm(_conditional_form(q)) for q in _QUOTED.findall(question)
                          if len(q.split()) >= 3]
            candidates = [s for s in candidates if any(q and q in norm(_conditional_form(s["segment_text"]))
                                                       for q in contextual)]
    else:
        # Without quoted words there is no evidence for attaching speech across a silent gap.
        candidates = [s for s in candidates if s["end"] > center and s["start"] < center + 1]
    if not candidates:
        return None
    def distance(s):
        return (0 if s["start"] <= center < s["end"] else 1,
                round(max(s["start"] - center, center - s["end"], 0), 6),
                0 if not quotes or norm(s["segment_text"]) in quotes else 1)
    best = min(map(distance, candidates))
    tied = [s for s in candidates if distance(s) == best]
    return tied[0] if len(tied) == 1 else None


def timing_class(mark, seg):
    if not seg or mark.get("scene_id") != seg.get("scene_id"):
        return "unanchored"
    start, end = seg["start"], seg["end"]
    lo, hi = mark.get("onset_lo"), mark.get("onset_hi")
    precise = mark.get("onset_method") in PRECISE
    if ((precise or mark.get("onset_method") == "semantic_pixel_birth_bracket_v1")
            and all(isinstance(v, (float, int)) and math.isfinite(v) for v in (lo, hi))
            and 0 <= lo < hi):
        if start <= lo and hi < end:
            return ("new_during_speech" if precise
                    and hi-lo <= .500001 else "onset_uncertain")
        if hi < start:
            return "observed_before"
        if lo >= end:
            return "new_after" if precise else "later_observation_only"
        return "boundary_uncertain"
    # A later observation does not prove the mark appeared later.
    t = mark.get("timestamp_sec")
    if t is None:
        return "unknown"
    return "observed_before" if t < start else "later_observation_only" if t >= end else "observation_only"


def deictic_context(target):
    if isinstance(target, str):
        try:
            target = json.loads(target)
        except ValueError:
            return ""
    if not isinstance(target, dict):
        return ""
    ref = target.get("grounded_referent") or {}
    if ref:
        if ref.get("basis") == CONTEXTUAL_BASIS:
            # The inference itself is rendered only when its physical sources
            # all fit in the answer context.
            return ""
        why = "발화 중 새 획과 대상 종류 일치" if ref.get("basis")=="unique_typed_target_and_new_stroke" else "기존 그래프의 추정"
        return f"\n지시 표현 {ref['mention']}의 추정 대상: {ref['target_content']} ({why}; 확정 아님)"
    if not target.get("candidate_count"):
        return ""
    if target.get("policy") not in ("onset_or_named_observation_v2","onset_growth_or_named_observation_v3"):
        return f"\n지시 대상 미확정: 시간상 인접한 표시 후보 {target['candidate_count']}개"
    timing = {"onset_during_utterance": "이 발화 중 새 획",
              "growth_during_utterance": "이 발화 중 실제로 그리던 선(시작 시각은 별도)",
              "previous_mark_explicitly_named": "앞서 관측, 발화에서 대상명 언급",
              "named_observation_only": "발화 중 관측·명명, 새 획 근거 아님"}
    lines = []
    for c in target.get("candidates", [])[:4]:
        label = c.get("handwritten_content") or c.get("target_content") or c.get("annotation_type")
        method, at = c.get("match_method"), c.get("evidence_time_sec")
        if method in timing and label and isinstance(at, (float, int)):
            lines.append(f"{timing[method]}({at:.2f}초): {str(label)[:120]}")
    if not lines:
        return ""
    scope = "방식·동작 표현의 대상은 미확정" if target.get("manner_only") else "개별 표현의 지시 대상은 미확정"
    return f"\n발화와 관련된 표시 후보 ({scope}): " + "; ".join(lines)


def restrict_to_utterance(session, stem, structured, question, center, types):
    seg = anchor_segment(structured["segments"], question, center)
    for nearby in structured["segments"]:
        if seg is None or nearby["segment_id"] != seg["segment_id"]:
            nearby.pop("deictic_screen", None)
            nearby.pop("deictic_target", None)
    marks = [] if not seg else session.run("""
        MATCH (s:Scene {stem:$stem,id:$scene})-[:HAS_ANNOTATION]->(a:AnnotationEmphasis {stem:$stem})
        WHERE size($types)=0 OR a.type IN $types
        OPTIONAL MATCH (:Segment {stem:$stem,id:$seg})-[ref:DEICTIC_CANDIDATE]->(a)
        WHERE ref.match_method IN ['previous_mark_explicitly_named','named_observation_only']
        OPTIONAL MATCH (:Segment {stem:$stem,id:$seg})-[growth:INK_GROWS_DURING]->(a)
        OPTIONAL MATCH (:Segment {stem:$stem,id:$seg})-[birth:NEW_INK_DURING]->(a)
        RETURN a.id AS annotation_id, s.id AS scene_id, s.slide_number AS slide_number,
               a.annotation_id AS source_annotation_id, ref.match_method AS named_method, growth.growth_hi AS growth_time,
               ref.evidence_time_sec AS named_time,
               a.type AS annotation_type, a.timestamp_sec AS timestamp_sec,
               a.target_content AS target_content, a.handwritten_content AS handwritten_content,
               a.target_bbox AS target_bbox, a.annotation_bbox AS annotation_bbox,
               properties(a).ink_outline_shape AS ink_outline_shape,
               a.ink_onset_lo AS onset_lo, a.ink_onset_hi AS onset_hi, a.ink_onset_method AS onset_method,
               a.ink_origin_x AS ink_origin_x, a.ink_origin_y AS ink_origin_y,
               birth IS NOT NULL AS linked, birth.onset_order AS onset_order, birth.onset_count AS onset_count,
               EXISTS { MATCH (:Segment {stem:$stem,id:$seg})-[:INK_BEFORE_NAMED_SPEECH]->(a) } AS named_after_ink
        ORDER BY coalesce(birth.onset_hi,a.timestamp_sec),a.id
        """, stem=stem, scene=seg["scene_id"], seg=seg["segment_id"], types=types)
    audit, direct, links = [], [], []
    during_only = re.search(r'하면서|동시에|새로\s*(?:그|긋|쓴|쓰|적|표시)|(?:발화|설명|말하는)\s*(?:중|도중|동안)|(?:말할|말하실|말씀하실|설명할)\s*때|\b(?:while|during)\b', question,re.I)
    for raw in marks:
        row = dict(raw)
        status = timing_class(row, seg)
        if status == "new_during_speech" and not row["linked"]:
            status = "no_verified_link"
        if status != "new_during_speech" and row.get("growth_time") is not None:
            status = "growth_during_utterance"
        if status == "observed_before" and row.get("named_after_ink") and not during_only:
            status = "ink_before_named_speech"
        named = row.get("named_method")
        if (not during_only and status not in ("new_during_speech","growth_during_utterance","ink_before_named_speech","new_after")
                and named in ("previous_mark_explicitly_named","named_observation_only") and row.get("named_time") is not None):
            status = named
        audit.append(dict(id=row["annotation_id"], status=status, capture=row["timestamp_sec"],
                          onset=[row["onset_lo"], row["onset_hi"]]))
        if status not in ("new_during_speech","growth_during_utterance","ink_before_named_speech","previous_mark_explicitly_named","named_observation_only"):
            continue
        row["capture_sec"] = row["timestamp_sec"]
        row["timestamp_sec"] = (row["growth_time"] if status == "growth_during_utterance" else
                                row["named_time"] if status == named else row["onset_hi"])
        direct.append(row)
        links.append(dict(segment_id=seg["segment_id"], segment_start=seg["start"], segment_end=seg["end"],
                          annotation_id=row["annotation_id"], annotation_time=row["timestamp_sec"],
                          onset_bounds=[row["onset_lo"], row["onset_hi"]], match_method=status,
                          semantic_alignment="target_named_not_intent_verified" if status=="ink_before_named_speech" else "unverified"))
    # A type/during-only filter must also remove excluded marks from the utterance's prose.
    if seg and (types or during_only):
        from .reviewed_context import screen_object
        screen = dict(screen_object(seg))
        for field in ("reviewed_references","automatic_references"):
            if not screen.get(field):
                continue
            ids = {r["id"] for r in audit}
            screen[field] = [
                r for r in screen[field]
                if (not during_only or r.get("kind") == "stroke_change")
                and (not types or r.get("mark_id") in ids)]
            seg["deictic_screen"] = screen
    target = seg.get("deictic_target") if seg else None
    if isinstance(target, str):
        try:
            target = json.loads(target)
        except ValueError:
            target = None
    if isinstance(target, dict) and isinstance(target.get("candidates"), list):
        allowed = {r["source_annotation_id"] for r in direct if r.get("source_annotation_id")}
        kept = [c for c in target["candidates"] if c.get("annotation_id") in allowed]
        updated = {k:target[k] for k in ("policy","semantic_alignment","reference_scope","manner_only",
                                         "mentions","grounded_referent") if k in target}
        if (target.get("grounded_referent") or {}).get("annotation_id") not in allowed:
            updated.pop("grounded_referent", None)
        updated.update(candidates=kept, candidate_count=len(kept),
                       resolution_status="inferred" if updated.get("grounded_referent") else
                       "ambiguous" if len(kept)>1 else "candidate")
        seg["deictic_target"] = updated if kept else None
    structured.update(annotations=direct, temporal_links=links,
                      _utterance_scope={"segment_id": seg["segment_id"] if seg else None,
                                        "unresolved_quote": seg is None and bool(_QUOTED.search(question)),
                                        "speech_radius_sec": SPEECH_RADIUS_SEC,
                                        "marks": audit, "padding_sec": 0})


SCOPE_NOTE = ("new_during_speech는 발화 중 획이 시작됐다는 근거이고, growth_during_utterance는 그때 선이 늘어났다는 근거이지 시작 시각의 증명은 아니다. ink_before_named_speech는 먼저 표시한 대상을 다음 발화가 명명한 별도 관계이며, "
              "previous_mark_explicitly_named와 named_observation_only는 대상명 일치이지 새 획이나 지시 의도의 증명이 아니다. "
              "말하면서 그렸거나 의도적으로 강조했다는 증거로 쓰지 않는다. "
              "전후 발화와 인쇄 자료는 보조 근거이며, 시각 일치만으로 지시 대상을 단정하지 않는다. "
              "별도로 기준 발화의 원본 프레임 판독이 있으면 그 발화 ID를 인용해 화면의 지시 대상을 설명할 수 있다. "
              "프레임에 보이는 기존 표시나 펜촉을 발화 중 새 필기를 했다는 증거로 바꾸지 않는다.")
