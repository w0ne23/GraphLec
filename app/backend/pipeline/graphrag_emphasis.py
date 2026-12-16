"""
graphrag_emphasis.py
GraphLec 멀티모달 강조 신호를 GraphRAGEntity에 boost 가중치로 저장.

구현 순서:
  Step 1: keyword_match — entity title vs slide_text_score 기반 키워드 (순수 텍스트 신호)
  Step 2: visual_match + annotation_match
    2a. visual_match     — visual_score 기반 키워드 매칭 (시각 채널 독립 신호)
    2b. annotation_match — AnnotationEmphasis target/handwritten 직접 매칭
  Step 3: audio_segment_match — stressed segment 비율 기반 (stressed_count / total)
  Step 4: local boost 정규화 및 final_weight 저장 (breakdown + raw 포함)
  Step 5: relation_boost — GRAPHRAG_RELATES_TO 엣지에 endpoint boost 기반 가중치 부여
  [미구현] Slide/Scene/Context 단위 분리 — 스키마 확정 후 별도 처리
  [보류]   global boost — 추후 별도 배치
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

_EMPHASIS_WEIGHTS = {
    "keyword":    1.0,
    "visual":     1.0,
    "annotation": 1.5,
    "audio":      1.0,
}
_TOTAL_WEIGHT = sum(_EMPHASIS_WEIGHTS.values())  # 4.5

# audio_match: total_segments가 이 값보다 작으면 분모를 고정해 소수 세그먼트 비율 팽창 방지
_MIN_SEGMENT_DENOM = 3


def _kw_text_score(entry: dict[str, Any]) -> float:
    """
    텍스트 채널 신호만 반환 — audio/visual/annotation 중복 집계 방지.
    우선순위:
      1. slide_text_score 있으면 그 값 사용 (sub-score와 무관한 독립 텍스트 신호)
      2. slide_text_score 없고 sub-score(audio/visual/annotation)도 없으면 raw score 사용
      3. slide_text_score 없고 sub-score 있으면 0 반환 (해당 채널이 Step 2/3에서 처리)
    """
    sts = entry.get("slide_text_score")
    if sts is not None:
        try:
            return float(sts)
        except (TypeError, ValueError):
            return 0.0
    has_sub = any(
        entry.get(f) for f in ("audio_score", "visual_score", "annotation_score")
    )
    if has_sub:
        return 0.0
    try:
        return float(entry.get("score") or 0)
    except (TypeError, ValueError):
        return 0.0


def _norm(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "").lower())


def _parse_json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return []


# ── Step 1 ───────────────────────────────────────────────────────────────────

def _slide_signal_map(fused: dict[str, Any], *, visual: bool) -> dict[str, list[tuple[str, float]]]:
    # The same slide can be revisited. Preserve each term once at its strongest value,
    # including on older files which only contain per-scene records.
    scores: dict[str, dict[str, float]] = {}
    for slide in [*(fused.get("slides") or []), *(fused.get("scenes") or [])]:
        sid = str(slide.get("slide_id") or "").strip()
        if not sid:
            continue
        for kw in slide.get("emphasized_keywords") or []:
            text = _norm(kw.get("keyword") or kw.get("text") or kw.get("name"))
            if not text:
                continue
            try:
                score = float(kw.get("visual_score") or 0) if visual else _kw_text_score(kw)
            except (TypeError, ValueError):
                continue
            if score > 0 and math.isfinite(score):
                terms = scores.setdefault(sid, {})
                terms[text] = max(score, terms.get(text, 0.0))
    return {sid: list(terms.items()) for sid, terms in scores.items()}


def _build_slide_keyword_map(fused: dict[str, Any]) -> dict[str, list[tuple[str, float]]]:
    return _slide_signal_map(fused, visual=False)


def compute_keyword_match(
    session,
    stem: str,
    fused_path: Path,
) -> dict[str, Any]:
    """
    Step 1: entity title/description vs slide_text_score 기반 키워드.
    순수 텍스트 신호만 사용해 audio/visual/annotation 채널과 중복 방지.
    Writes emphasis_keyword_match to GraphRAGEntity nodes.
    """
    with fused_path.open(encoding="utf-8") as f:
        fused = json.load(f)

    slide_kw_map = _build_slide_keyword_map(fused)

    records = session.run(
        """
        MATCH (e:GraphRAGEntity {stem: $stem})
        RETURN e.id AS id, e.title AS title, e.description AS description, e.slide_ids AS slide_ids
        """,
        stem=stem,
    ).data()

    updates: list[dict[str, Any]] = []
    for rec in records:
        title_norm = _norm(rec.get("title") or "")
        desc_norm = _norm(rec.get("description") or "")
        slide_ids = _parse_json_list(rec.get("slide_ids"))

        kw_total = 0.0
        matched_kws: set[str] = set()
        for sid in slide_ids:
            for kw_norm, ks in slide_kw_map.get(sid, []):
                if not kw_norm:
                    continue
                if kw_norm in title_norm or kw_norm in desc_norm or (title_norm and title_norm in kw_norm):
                    kw_total += ks
                    matched_kws.add(kw_norm)

        updates.append({
            "id":               rec["id"],
            "keyword_match":    round(kw_total, 4),
            "matched_keywords": sorted(matched_kws),
        })

    session.run(
        """
        UNWIND $rows AS row
        MATCH (e:GraphRAGEntity {stem: $stem, id: row.id})
        SET e.emphasis_keyword_match    = row.keyword_match,
            e.emphasis_matched_keywords = row.matched_keywords
        """,
        stem=stem,
        rows=updates,
    )

    nonzero = sum(1 for u in updates if u["keyword_match"] > 0)
    return {
        "keyword_match_entities": len(updates),
        "keyword_match_nonzero":  nonzero,
    }


# ── Step 2a ──────────────────────────────────────────────────────────────────

def _build_slide_visual_kw_map(fused: dict[str, Any]) -> dict[str, list[tuple[str, float]]]:
    return _slide_signal_map(fused, visual=True)


def compute_visual_match(
    session,
    stem: str,
    fused_path: Path,
) -> dict[str, Any]:
    """
    Step 2a: entity title/description vs visual_score keywords.
    시각 채널(슬라이드 텍스트·필기·하이라이트)에서 강조된 키워드만 사용.
    Writes emphasis_visual_match to GraphRAGEntity nodes.
    """
    with fused_path.open(encoding="utf-8") as f:
        fused = json.load(f)

    slide_kw_map = _build_slide_visual_kw_map(fused)

    records = session.run(
        """
        MATCH (e:GraphRAGEntity {stem: $stem})
        RETURN e.id AS id, e.title AS title, e.description AS description, e.slide_ids AS slide_ids
        """,
        stem=stem,
    ).data()

    updates: list[dict[str, Any]] = []
    for rec in records:
        title_norm = _norm(rec.get("title") or "")
        desc_norm = _norm(rec.get("description") or "")
        slide_ids = _parse_json_list(rec.get("slide_ids"))

        visual_total = 0.0
        matched_kws: set[str] = set()
        for sid in slide_ids:
            for kw_norm, vs in slide_kw_map.get(sid, []):
                if kw_norm in title_norm or kw_norm in desc_norm or (title_norm and title_norm in kw_norm):
                    visual_total += vs
                    matched_kws.add(kw_norm)

        updates.append({
            "id":               rec["id"],
            "visual_match":     round(visual_total, 4),
            "matched_keywords": sorted(matched_kws),
        })

    session.run(
        """
        UNWIND $rows AS row
        MATCH (e:GraphRAGEntity {stem: $stem, id: row.id})
        SET e.emphasis_visual_match    = row.visual_match,
            e.emphasis_visual_keywords = row.matched_keywords
        """,
        stem=stem,
        rows=updates,
    )

    nonzero = sum(1 for u in updates if u["visual_match"] > 0)
    return {
        "visual_match_entities": len(updates),
        "visual_match_nonzero":  nonzero,
    }


# ── Step 2b ──────────────────────────────────────────────────────────────────

def _annotation_ids(value: Any) -> list[str]:
    """Read native or JSON-encoded provenance IDs without inventing null IDs."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [value]
    if not isinstance(value, (list, tuple)):
        value = [value]
    return sorted({str(item).strip() for item in value
                   if isinstance(item, (str, int)) and not isinstance(item, bool)
                   and str(item).strip()})


def _annotation_time(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _annotation_event_key(rec: dict[str, Any]) -> tuple[str, str]:
    """Prefer source event/ink identity; never deduplicate by content alone."""
    observed = rec["first_seen_timestamp_sec"]
    if observed is None:
        observed = rec["timestamp_sec"]
    if rec["source_event_id"]:
        return rec["source_event_id"], rec["evidence_identity_basis"] or "event_id"
    elif rec["record_ids"]:
        basis, identity = "record_ids_and_time", [rec["record_ids"], observed]
    elif rec["source_annotation_id"]:
        basis, identity = "source_annotation_id_and_time", [rec["source_annotation_id"], observed]
    elif rec["annotation_id"]:
        basis, identity = "annotation_id_and_time", [rec["annotation_id"], observed]
    else:
        # Legacy input without IDs can only be identified by its local observation.
        basis, identity = "local_observation", [
            rec["scene_id"], observed, rec["type"], rec["target"], rec["handwritten"],
        ]
    key = json.dumps([rec["slide_id"], basis, identity], ensure_ascii=False, sort_keys=True)
    return "annotation_event/" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24], basis


def _build_annotation_event_map(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Keep scene/time observations while grouping repeated evidence of one event."""
    slides: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in records:
        sid = str(rec.get("slide_id") or "").strip()
        if not sid:
            continue
        score = _annotation_time(rec.get("score")) or 0.0
        observation = {
            "slide_id": sid,
            "scene_id": str(rec.get("scene_id") or ""),
            "annotation_id": str(rec.get("annotation_id") or ""),
            "source_annotation_id": str(rec.get("source_annotation_id") or ""),
            "source_event_id": str(rec.get("evidence_event_id") or rec.get("event_id") or ""),
            "evidence_identity_basis": str(rec.get("evidence_identity_basis") or ""),
            "record_ids": _annotation_ids(rec.get("record_ids")),
            "timestamp_sec": _annotation_time(rec.get("timestamp_sec")),
            "first_seen_timestamp_sec": _annotation_time(rec.get("first_seen_timestamp_sec")),
            "type": str(rec.get("type") or ""),
            "target": str(rec.get("target") or ""),
            "handwritten": str(rec.get("handwritten") or ""),
            "score": score,
        }
        event_id, basis = _annotation_event_key(observation)
        event = slides.setdefault(sid, {}).setdefault(event_id, {
            "event_id": event_id, "identity_basis": basis, "slide_id": sid,
            "observations": {},
        })
        # A graph traversal may return the same observation through multiple paths.
        observation_key = json.dumps(observation, ensure_ascii=False, sort_keys=True)
        event["observations"][observation_key] = observation
    return slides


def _match_annotation_events(
    entity: dict[str, Any],
    slide_events: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    title_norm = _norm(entity.get("title"))
    desc_norm = _norm(entity.get("description"))
    occurrences = []
    for sid in sorted(set(_parse_json_list(entity.get("slide_ids")))):
        for event_id, event in sorted(slide_events.get(sid, {}).items()):
            matches = []
            for _, observation in sorted(event["observations"].items()):
                fields = []
                for field in ("target", "handwritten"):
                    norm = _norm(observation[field])
                    if norm and ((title_norm and (norm in title_norm or title_norm in norm))
                                 or (desc_norm and norm in desc_norm)):
                        fields.append(field)
                if fields:
                    matches.append({**observation, "matched_fields": fields})
            if not matches:
                continue
            occurrences.append({
                "event_id": event_id,
                "evidence_event_id": event_id,
                "identity_basis": event["identity_basis"],
                "slide_id": sid,
                "scene_ids": sorted({m["scene_id"] for m in matches if m["scene_id"]}),
                "annotation_ids": sorted({m["annotation_id"] for m in matches if m["annotation_id"]}),
                "source_annotation_ids": sorted({m["source_annotation_id"] for m in matches if m["source_annotation_id"]}),
                "source_event_ids": sorted({m["source_event_id"] for m in matches if m["source_event_id"]}),
                "record_ids": sorted({rid for m in matches for rid in m["record_ids"]}),
                "score": max(m["score"] for m in matches),
                "evidence_scoring_method": "max_per_evidence_event",
                "match_method": "normalized_text_overlap",
                "evidence_scope": "annotation_occurrence",
                "semantic_alignment": "unverified",
                "observations": matches,
            })
    return occurrences


def compute_annotation_match(
    session,
    stem: str,
) -> dict[str, Any]:
    """
    Step 2b: entity title/description vs AnnotationEmphasis target_content / handwritten_content.
    Scene 노드의 HAS_ANNOTATION 엣지를 통해 해당 강의의 모든 주석을 일괄 조회.
    Keep the slide-level aggregate, but count each matching event only once.
    Local evidence is stored as JSON in emphasis_annotation_occurrences; this
    text heuristic does not verify alignment with a particular speech segment.
    """
    ann_records = session.run(
        """
        MATCH (sc:Scene {stem: $stem})-[:HAS_ANNOTATION]->(a:AnnotationEmphasis {stem: $stem})
        RETURN sc.source_slide_id    AS slide_id,
               sc.id                 AS scene_id,
               a.id                  AS annotation_id,
               a.annotation_id       AS source_annotation_id,
               COALESCE(a.evidence_event_id, a.event_id) AS evidence_event_id,
               a.evidence_identity_basis AS evidence_identity_basis,
               a.record_ids          AS record_ids,
               a.timestamp_sec       AS timestamp_sec,
               a.first_seen_timestamp_sec AS first_seen_timestamp_sec,
               a.type                AS type,
               a.target_content      AS target,
               a.handwritten_content AS handwritten,
               a.score               AS score
        """,
        stem=stem,
    ).data()

    slide_events = _build_annotation_event_map(ann_records)

    entity_records = session.run(
        """
        MATCH (e:GraphRAGEntity {stem: $stem})
        RETURN e.id AS id, e.title AS title, e.description AS description, e.slide_ids AS slide_ids
        """,
        stem=stem,
    ).data()

    updates: list[dict[str, Any]] = []
    for rec in entity_records:
        occurrences = _match_annotation_events(rec, slide_events)

        updates.append({
            "id":               rec["id"],
            "annotation_match": round(sum(item["score"] for item in occurrences), 4),
            "annotation_occurrences": json.dumps(occurrences, ensure_ascii=False, sort_keys=True, allow_nan=False),
            "annotation_event_ids": [item["event_id"] for item in occurrences],
            "annotation_ids": sorted({aid for item in occurrences for aid in item["annotation_ids"]}),
            "annotation_source_ids": sorted({aid for item in occurrences for aid in item["source_annotation_ids"]}),
            "annotation_record_ids": sorted({rid for item in occurrences for rid in item["record_ids"]}),
        })

    session.run(
        """
        UNWIND $rows AS row
        MATCH (e:GraphRAGEntity {stem: $stem, id: row.id})
        SET e.emphasis_annotation_match = row.annotation_match,
            e.emphasis_annotation_occurrences = row.annotation_occurrences,
            e.emphasis_annotation_event_ids = row.annotation_event_ids,
            e.emphasis_annotation_ids = row.annotation_ids,
            e.emphasis_annotation_source_ids = row.annotation_source_ids,
            e.emphasis_annotation_record_ids = row.annotation_record_ids,
            e.emphasis_annotation_evidence_scope = 'slide_text_match',
            e.emphasis_annotation_semantic_alignment = 'unverified'
        """,
        stem=stem,
        rows=updates,
    )

    nonzero = sum(1 for u in updates if u["annotation_match"] > 0)
    return {
        "annotation_match_entities": len(updates),
        "annotation_match_nonzero":  nonzero,
    }


# ── Step 3 ───────────────────────────────────────────────────────────────────

def compute_audio_segment_match(
    session,
    stem: str,
) -> dict[str, Any]:
    """
    Step 3: entity와 GRAPHRAG_MENTIONED_IN_SEGMENT로 연결된 Segment 중
    개별 측정이 있으면 발화의 음향 신호만 사용한다. 이전 자료에만 문맥을 적용한다.

    audio_match = stressed_count / max(total_segments, _MIN_SEGMENT_DENOM)
      - _MIN_SEGMENT_DENOM: 세그먼트 수 적은 entity의 비율 팽창 방지
    Writes emphasis_audio_match, emphasis_audio_stressed_count, emphasis_audio_total_segments.
    """
    records = session.run(
        """
        MATCH (e:GraphRAGEntity {stem: $stem})
        OPTIONAL MATCH (e)-[:GRAPHRAG_MENTIONED_IN_SEGMENT]->(seg:Segment {stem: $stem})
        OPTIONAL MATCH (ctx:Context {stem: $stem})-[:HAS_SEGMENT]->(seg)
        WITH e.id AS id,
             count(DISTINCT
               CASE WHEN seg IS NOT NULL AND (seg.stressed = true OR
                    (coalesce(seg.audio_scope, 'context') <> 'segment' AND ctx.stressed = true))
                    THEN seg ELSE null END
             ) AS stressed_count,
             count(DISTINCT seg) AS total_segments
        RETURN id, stressed_count, total_segments
        """,
        stem=stem,
    ).data()

    updates: list[dict[str, Any]] = []
    for rec in records:
        stressed = rec["stressed_count"]
        total = rec["total_segments"]
        ratio = round(stressed / max(total, _MIN_SEGMENT_DENOM), 4)
        updates.append({
            "id":             rec["id"],
            "audio_match":    ratio,
            "stressed_count": stressed,
            "total_segments": total,
        })

    session.run(
        """
        UNWIND $rows AS row
        MATCH (e:GraphRAGEntity {stem: $stem, id: row.id})
        SET e.emphasis_audio_match          = row.audio_match,
            e.emphasis_audio_stressed_count = row.stressed_count,
            e.emphasis_audio_total_segments = row.total_segments,
            e.emphasis_audio_evidence_scope = 'shared_text_unit',
            e.emphasis_audio_semantic_alignment = 'unverified'
        """,
        stem=stem,
        rows=updates,
    )

    nonzero = sum(1 for u in updates if u["audio_match"] > 0)
    return {
        "audio_match_entities": len(updates),
        "audio_match_nonzero":  nonzero,
    }


# ── Step 4 ───────────────────────────────────────────────────────────────────

def compute_final_weight(
    session,
    stem: str,
) -> dict[str, Any]:
    """
    Step 4: 강의 내 로컬 정규화 → emphasis_boost_local → final_weight 저장.

    각 신호를 강의 최댓값으로 나눠 [0, 1] 정규화 후 가중 평균:
      emphasis_boost_local = Σ(weight_i * norm_i) / total_weight  →  [0, 1]

    graphrag_importance = degree  (GraphRAG 구조적 중요도 base)
    final_weight = graphrag_importance * (1 + emphasis_boost_local)

    저장 프로퍼티:
      graphrag_importance       — degree 기반 GraphRAG 구조 중요도
      emphasis_raw              — 정규화 전 신호값 JSON string {kw, vis, ann, aud}
      emphasis_boost_breakdown  — 채널별 가중 기여도 JSON string {keyword, visual, annotation, audio}
      emphasis_sources          — 비-zero 기여 채널 목록 (Neo4j list property, Cypher IN 조회 가능)
      emphasis_boost_local      — 최종 combined boost [0, 1]
      emphasis_boost_global     — null 초기화 (추후 별도 배치로 주입; 배치 구현 시
                                  이 SET을 제거하고 COALESCE 또는 외부 주입 방식으로 교체)
      final_weight              — graphrag_importance * (1 + boost)
    """
    records = session.run(
        """
        MATCH (e:GraphRAGEntity {stem: $stem})
        RETURN e.id AS id,
               COALESCE(e.emphasis_keyword_match,    0.0) AS kw,
               COALESCE(e.emphasis_visual_match,     0.0) AS vis,
               COALESCE(e.emphasis_annotation_match, 0.0) AS ann,
               COALESCE(e.emphasis_audio_match,      0.0) AS aud,
               COALESCE(e.degree, 1)                      AS degree
        """,
        stem=stem,
    ).data()

    if not records:
        return {"final_weight_entities": 0, "final_weight_nonzero": 0}

    max_kw  = max((r["kw"]  for r in records), default=0.0) or 1.0
    max_vis = max((r["vis"] for r in records), default=0.0) or 1.0
    max_ann = max((r["ann"] for r in records), default=0.0) or 1.0
    # audio는 이미 [0, 1] 비율 — 재정규화 없이 절대 강조 강도 보존
    max_aud = 1.0

    w = _EMPHASIS_WEIGHTS
    updates: list[dict[str, Any]] = []
    for rec in records:
        breakdown = {
            "keyword":    round(w["keyword"]    * (rec["kw"]  / max_kw)  / _TOTAL_WEIGHT, 4),
            "visual":     round(w["visual"]     * (rec["vis"] / max_vis) / _TOTAL_WEIGHT, 4),
            "annotation": round(w["annotation"] * (rec["ann"] / max_ann) / _TOTAL_WEIGHT, 4),
            "audio":      round(w["audio"]      * (rec["aud"] / max_aud) / _TOTAL_WEIGHT, 4),
        }
        boost = round(sum(breakdown.values()), 4)
        graphrag_importance = int(rec["degree"])

        updates.append({
            "id":                  rec["id"],
            "graphrag_importance": graphrag_importance,
            "raw":                 json.dumps(
                                       {"kw":  round(rec["kw"],  4),
                                        "vis": round(rec["vis"], 4),
                                        "ann": round(rec["ann"], 4),
                                        "aud": round(rec["aud"], 4)},
                                       ensure_ascii=False,
                                   ),
            "breakdown":           json.dumps(breakdown, ensure_ascii=False),
            "sources":             [ch for ch, v in breakdown.items() if v > 0],
            "boost":               boost,
            "final_weight":        round(graphrag_importance * (1.0 + boost), 4),
        })

    session.run(
        """
        UNWIND $rows AS row
        MATCH (e:GraphRAGEntity {stem: $stem, id: row.id})
        SET e.graphrag_importance      = row.graphrag_importance,
            e.emphasis_raw             = row.raw,
            e.emphasis_boost_breakdown = row.breakdown,
            e.emphasis_sources         = row.sources,
            e.emphasis_boost_local     = row.boost,
            e.emphasis_boost_global    = null,
            e.final_weight             = row.final_weight
        """,
        stem=stem,
        rows=updates,
    )

    nonzero = sum(1 for u in updates if u["boost"] > 0)
    return {
        "final_weight_entities": len(updates),
        "final_weight_nonzero":  nonzero,
    }


# ── Step 5 ───────────────────────────────────────────────────────────────────

def compute_relation_boost(
    session,
    stem: str,
) -> dict[str, Any]:
    """
    Step 5: GRAPHRAG_RELATES_TO 엣지에 endpoint_boost 저장 (마지막 단계).

    endpoint_boost = 0.7 * max(src_boost, tgt_boost) + 0.3 * min(src_boost, tgt_boost)
      - 한쪽 핵심 개념에 연결된 관계도 중요하다고 보는 강의 맥락 반영
    emphasis_edge_weight = r.weight * (1 + endpoint_boost)
      - 원본 weight 보존, emphasis_edge_weight를 별도 프로퍼티로 추가
    """
    result = session.run(
        """
        MATCH (src:GraphRAGEntity {stem: $stem})-[r:GRAPHRAG_RELATES_TO]->(tgt:GraphRAGEntity {stem: $stem})
        WHERE src.emphasis_boost_local IS NOT NULL AND tgt.emphasis_boost_local IS NOT NULL
        WITH r,
             CASE WHEN src.emphasis_boost_local >= tgt.emphasis_boost_local
                  THEN src.emphasis_boost_local ELSE tgt.emphasis_boost_local END AS max_b,
             CASE WHEN src.emphasis_boost_local <= tgt.emphasis_boost_local
                  THEN src.emphasis_boost_local ELSE tgt.emphasis_boost_local END AS min_b,
             COALESCE(r.weight, 1.0) AS base_w
        SET r.emphasis_edge_weight = round(base_w * (1 + 0.7 * max_b + 0.3 * min_b), 4)
        RETURN count(r) AS updated
        """,
        stem=stem,
    ).single()

    updated = result["updated"] if result else 0
    return {"relation_boost_edges": updated}


def compute_graph_emphasis(session, stem: str, fused_path: Path) -> dict[str, Any]:
    """Run the same four evidence channels before deriving entity and relation weights."""
    counts = {}
    if fused_path.is_file():
        from .fused_to_graphrag_text import BASELINES
        if json.loads(fused_path.read_bytes()).get("evidence_profile") in BASELINES:
            return {"skipped_emphasis": "text_only"}
        counts.update(compute_keyword_match(session, stem, fused_path))
        counts.update(compute_visual_match(session, stem, fused_path))
    else:
        # Legacy graph exports can be loaded without their fused JSON.
        counts["skipped_slide_signals"] = "missing_fused"
    counts.update(compute_annotation_match(session, stem))
    counts.update(compute_audio_segment_match(session, stem))
    counts.update(compute_final_weight(session, stem))
    counts.update(compute_relation_boost(session, stem))
    return counts
