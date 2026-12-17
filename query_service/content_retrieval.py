"""
내용형 질의: 의도 추론(LLM JSON) → Neo4j 광범위 조회 → 임베딩 재순위 → MMR → Lance 2-pass → 섹션 근거 문자열.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from pipeline.embedding_utils import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_PROVIDER,
    embed_documents,
    embed_query,
    get_embedding_client,
)
from pipeline.lance_ingest import default_lance_root, lance_search

from .neo4j_content_queries import run_content_queries, run_overview_queries
from .lecture_focus import lecture_focus_mode, select_focus_sources
from . import topic_priority
from .temporal_retrieval import requested_time_seconds, run_temporal_window_queries
from .utterance_ink import CONTEXTUAL_BASIS, deictic_context, restrict_to_utterance, speech_scoped, SCOPE_NOTE, SPEECH_RADIUS_SEC
from .temporal_evidence import select_temporal_evidence
from .reviewed_context import reviewed_screen_note
from . import reviewed_retrieval
from . import temporal_referents
from .linked_evidence import retrieve_linked_bundles, ink_sources_for_referents
from .mark_lookup import find_marks, mark_types, target_terms
from .numbered_slide_retrieval import requested_slide_numbers, run_numbered_slide_queries
from . import comparison_plan as paired
from . import concept_vectors, query_paths
from . import direct_speech
from .evidence_window import excerpt
from .occurrence_ranking import (enrich_segment_rows, prefer_repeated_indices, unique_repeat_indices,
                                 order_selected_speech, occurrence_signals, resolved_references, speech_support,
                                 definition_candidates, marked_speech_rows, occurrence_locked)


def _load_cfg() -> dict[str, Any]:
    p = Path(__file__).resolve().parent / "intent_config.json"
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


_CFG = _load_cfg()


def _add_intent(weights: dict[str, float], name: str, weight: float = 1.0) -> None:
    weights[name] = max(float(weight), weights.get(name, 0.0))


def _renormalize_intents(weights: dict[str, float]) -> dict[str, float]:
    weights = {k: float(v) for k, v in weights.items() if v and float(v) > 0}
    if not weights:
        return {"general": 1.0}
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _apply_rule_intent_overrides(
    question: str,
    weights: dict[str, float],
    hints: list[Any],
) -> tuple[dict[str, float], list[Any]]:
    """LLM intent를 기본으로 쓰되, 고신뢰 표현은 GraphLec 전용 intent로 보정한다."""
    q = question.replace(" ", "")
    out = dict(weights)

    overview_terms = (
        "강의내용요약",
        "내용요약",
        "전체요약",
        "전체내용",
        "전체흐름",
        "내용정리",
        "강의정리",
        "큰그림",
        "뭘배웠",
        "무엇을배웠",
        "어떤내용",
        "주로뭘",
        "주로무엇",
        "주로다뤄",
        "뭘다뤄",
        "무엇을다뤄",
        "전반적으로",
    )
    if _has_lecture_overview_scope(question) or any(t in q for t in overview_terms):
        _add_intent(out, "lecture_overview", 1.0)
    elif out.get("lecture_overview", 0) > 0:
        out.pop("lecture_overview", None)

    if any(t in q for t in ("핵심키워드", "중요키워드", "주요키워드", "핵심개념", "주요개념", "핵심용어")):
        _add_intent(out, "core_concepts", 1.0)

    if _is_exam_prep_query(question):
        _add_intent(out, "core_concepts", 1.0)

    if "강조" in q or any(t in q for t in ("중요하게다룬", "중요하게말한", "교수가중요", "강의자가중요")):
        _add_intent(out, "emphasis_overview", 0.9)

    if _is_visual_query(question):
        _add_intent(out, "visual_location", 0.95)

    if any(t in q for t in ("장면", "구간", "어디", "언제", "몇초", "몇분", "씬")):
        _add_intent(out, "scene_location", 0.7)

    if _is_slide_importance_query(question):
        _add_intent(out, "slide_importance", 0.95)

    if out.keys() != weights.keys():
        hints = list(hints or [])
        # Hints must come from the question/model, never a hard-coded lecture domain.
    return _renormalize_intents(out), hints


INTENT_SYSTEM_PROMPT = """
너는 강의 질의응답용 검색 의도 분류기다. 사용자 질문을 보고 JSON만 출력한다.

출력 형식(반드시 이 키만):
{
  "intents": [
    {"name": "definition", "weight": 0.0},
    ...
  ],
  "keywords_hint": ["추가로 검색에 쓸 한국어 키워드", "..."],
  "priority_mode": "none",
  "topic_terms": []
}

name은 반드시 아래 중에서만 고른다:
- lecture_overview: 강의 전체 요약·전체 흐름·무엇을 배웠는지·큰 그림
- core_concepts: 핵심 개념·핵심 키워드·주요 용어
- emphasis_overview: 교수/강의자가 강조한 내용·중요하게 다룬 부분
- visual_location: 표·그림·다이어그램·시각자료가 어디 있는지
- scene_location: 관련 장면·구간·시간 위치 찾기
- slide_importance: 중요한 슬라이드·핵심 슬라이드 순위
- definition: 정의·개념·무엇인지
- example: 예시·사례·예를 들어
- explanation: 이유·설명·왜·어떻게 동작
- comparison: 비교·차이·대조
- temporal: 시간·언제·몇 초·구간
- location: 슬라이드 번호·어디·장면
- general: 위에 해당하지 않거나 복합·일반

규칙:
- 질문이 여러 요구를 동시에 하면 intents를 여러 개 넣고 weight를 나눈다 (합은 대략 1.0).
- keywords_hint는 질문에 없지만 검색에 도움이 될 한국어 명사 위주로, 없으면 [].
- priority_mode는 표현이나 어순이 아니라 어떤 답을 요구하는지로 하나만 판정한다.
  cause: 특정 현상의 주된 원인이나 결정적 요인, 무엇이 그 현상을 좌우하는지 설명을 원한다.
  key_point: 한 주제에서 핵심이 되는 요소, 기능이나 우선 이해할 내용을 묻는다.
  emphasis: 한 주제에서 강사가 실제로 강조한 부분을 묻는다.
  rank: 정해진 후보나 집합 중 하나를 고르거나, 강사가 직접 1순위라고 말했는지 확인해야 한다.
  none: 그 외. 일반적인 원인·정의·절차, 차이점, 강의 전체 요약, 횟수·위치 질문은 여기에 속한다.
  최상급 표현이 있어도 현상의 주된 이유나 주제의 핵심을 이해하려는 질문은 rank가 아니다.
- topic_terms: cause, key_point, emphasis이면 설명할 현상이나 주제를 특정하는 명사를
  사용자 질문에서 그대로 뽑는다(조사 제외, 단어별로 1~4개). 예상 답, 동의어, 중요도 표현은 제외한다.
  다른 모드에서는 [].
- JSON 외 텍스트는 쓰지 않는다.
"""


def infer_intents_json(question: str, call_gemini_raw: Callable[[str, str], str], *, answer_contract=None, strict=False) -> tuple[dict[str, float], list[str]]:
    """LLM으로 의도 가중치 + 키워드 힌트. 실패 시 general=1.0."""
    try:
        raw = call_gemini_raw(
            f"사용자 질문:\n{question}\n",
            INTENT_SYSTEM_PROMPT,
        )
    except Exception:
        if strict:
            raise
        return _apply_rule_intent_overrides(question, {"general": 1.0}, [])
    m = re.search(r"\{[\s\S]*\}", raw) if isinstance(raw, str) else None
    if not m:
        if strict:
            raise ValueError("Missing intent object")
        return _apply_rule_intent_overrides(question, {"general": 1.0}, [])
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        if strict:
            raise
        return _apply_rule_intent_overrides(question, {"general": 1.0}, [])
    if answer_contract is not None:
        answer_contract.update(topic_priority.intent_contract(question, obj))
    intents_in = obj.get("intents") or []
    weights: dict[str, float] = {}
    for it in intents_in:
        if not isinstance(it, dict):
            continue
        name = str(it.get("name", "")).strip()
        w = it.get("weight", 0.0)
        try:
            wf = float(w)
        except (TypeError, ValueError):
            continue
        if name and wf > 0:
            weights[name] = weights.get(name, 0.0) + wf
    if not weights:
        return _apply_rule_intent_overrides(question, {"general": 1.0}, obj.get("keywords_hint") or [])
    s = sum(weights.values())
    if s > 0:
        weights = {k: v / s for k, v in weights.items()}
    weights, hints = _apply_rule_intent_overrides(question, weights, obj.get("keywords_hint") or [])
    hints = hints or []
    hints = [str(h).strip() for h in hints if isinstance(h, str) and len(str(h).strip()) >= 2][:12]
    return weights, hints


@dataclass
class EvidenceItem:
    uid: str
    kind: str  # slide_text, slide_concept, segment, sub_concept, graphrag_*, lance_*
    text: str
    row: Optional[dict[str, Any]] = None
    lance_score: Optional[float] = None
    linked_node_id: Optional[str] = None
    chunk_type: str = ""
    slide_number: Optional[int] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    retrieval_score: Optional[float] = None
    score_breakdown: Optional[dict[str, Any]] = None
    lance_support_bonus: float = 0.0
    lance_support_hits: int = 0
    lance_support_reasons: Optional[list[str]] = None
    bundle_ids: Optional[list[str]] = None
    full_text: Optional[str] = None

    def passage(self, question, limit):
        text = self.full_text or self.text
        if self.kind in ("segment", "annotation"):
            return text[:limit]
        return excerpt(text, question, limit)


def _to_float(v: Any) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _to_int(v: Any) -> Optional[int]:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _structured_to_items(structured: dict[str, list[dict[str, Any]]]) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    seen: set[str] = set()

    for r in structured.get("annotations", []):
        aid = str(r.get("annotation_id") or "")
        if not aid or aid in seen:
            continue
        seen.add(aid)
        payload = {k: r[k] for k in ("annotation_type", "target_content", "handwritten_content", "ink_outline_shape",
                         "onset_lo", "onset_hi", "onset_method",
                         "speech_interpretation", "speech_alignment", "annotation_bbox", "target_bbox", "confidence",
                         "writing_observation_range_sec", "timing_basis", "source_event_id") if r.get(k) is not None}
        if r.get("onset_order") and r.get("onset_count"):
            payload["같은 발화 중 시작이 확인된 필기 순서"] = f'{r["onset_order"]}/{r["onset_count"]}'
        text = json.dumps(payload, ensure_ascii=False)
        time = _to_float(r.get("timestamp_sec"))
        items.append(EvidenceItem(uid=f"ann:{aid}", kind="annotation", text=text, row=r,
                                  linked_node_id=aid, chunk_type="annotation",
                                  slide_number=_to_int(r.get("slide_number")), start_sec=time, end_sec=time))

    for r in structured.get("sub_concepts", []):
        sid, cid = str(r.get("sub_id", "")), str(r.get("concept_id", ""))
        sub = str(r.get("sub_concept", ""))
        par = str(r.get("parent_concept", ""))
        text = f"{sub} —(관계)→ {par}".strip()
        uid = f"sc:{sid}:{cid}"
        if uid in seen or not text:
            continue
        seen.add(uid)
        items.append(EvidenceItem(uid=uid, kind="sub_concept", text=text, row=r))

    for r in structured.get("segments", []):
        st = str(r.get("segment_text", ""))
        co = str(r.get("concept", "") or "")
        t0 = r.get("start")
        uid = f"seg:{r.get('segment_id','')}:{t0}"
        if uid in seen or not st:
            continue
        seen.add(uid)
        text = f"{st} (개념: {co})" if co else st
        screen = r.get('deictic_screen') or {}
        if isinstance(screen, str):
            try:
                screen = json.loads(screen)
            except ValueError:
                screen = {}
        for ref in (screen.get('references') or []) if isinstance(screen, dict) else []:
            ordinal = f" {ref['occurrence']}번째" if ref.get('occurrence') else ""
            text += (f"\n같은 발화 중 원본 화면 판독(모델 추정, {ref['observed_sec']:.2f}초): "
                     f"‘{ref['mention']}’{ordinal} → {ref['target']}. 관찰 단서: {ref['cue']}")
        text += deictic_context(r.get('deictic_target'))
        references = resolved_references(r)
        if references:
            r['resolved_references'] = references
            text += '\n같은 장면·시간의 번호 일치 대상 후보: ' + '; '.join(
                f"[{ref['annotation_id']}] {ref['target']}" for ref in references)
        items.append(
            EvidenceItem(
                uid=uid,
                kind="segment",
                text=text,
                row=r,
                linked_node_id=str(r.get('segment_id') or '') or None,
                chunk_type="segment",
                slide_number=_to_int(r.get("slide_number")),
                start_sec=_to_float(r.get("start")),
                end_sec=_to_float(r.get("end")),
            )
        )

    for r in structured.get("slides", []):
        sn = r.get("slide_number")
        body = str(r.get("slide_text", "") or "")
        structure = str(r.get("t1_structure") or r.get("visual_asset_text") or "")
        tit = str(r.get("title", "") or "")
        cid = str(r.get("concept_id", "") or "")
        if cid:
            uid = f"slc:{r.get('slide_id')}:{cid}"
            if uid in seen:
                continue
            seen.add(uid)
            visual = f"\n시각자료 설명:\n{structure}" if structure.strip() else ""
            text = f"슬라이드 {sn} {tit}\n{body}{visual}".strip()
            if text:
                items.append(
                    EvidenceItem(
                        uid=uid,
                        kind="slide_concept",
                        text=text,
                        row=r,
                        linked_node_id=str(r.get('slide_id') or '') or None,
                        chunk_type="slide",
                        slide_number=_to_int(sn),
                        start_sec=_to_float(r.get("start_sec")),
                        end_sec=_to_float(r.get("end_sec")),
                    )
                )
        else:
            uid = f"slt:{r.get('slide_id')}"
            if uid in seen:
                continue
            seen.add(uid)
            visual = f"\n시각자료 설명:\n{structure}" if structure.strip() else ""
            text = f"슬라이드 {sn} {tit}\n{body}{visual}".strip()
            if text:
                items.append(
                    EvidenceItem(
                        uid=uid,
                        kind="slide_text",
                        text=text,
                        row=r,
                        linked_node_id=str(r.get('slide_id') or '') or None,
                        chunk_type="slide",
                        slide_number=_to_int(sn),
                        start_sec=_to_float(r.get("start_sec")),
                        end_sec=_to_float(r.get("end_sec")),
                    )
                )

    for r in structured.get("visual_assets", []):
        aid = str(r.get("visual_asset_id", ""))
        sn = r.get("slide_number")
        asset_type = str(r.get("asset_type", "") or "visual")
        title = str(r.get("title", "") or "")
        desc = str(r.get("description", "") or "")
        raw_text = str(r.get("raw_text", "") or "")
        elements = str(r.get("visual_elements_text", "") or "")
        relations = str(r.get("visual_relations_text", "") or "")
        layout = str(r.get("layout_text", "") or "")
        uid = f"vis:{aid or sn}:{asset_type}"
        if uid in seen or not (desc or raw_text or elements or relations or layout):
            continue
        seen.add(uid)
        body = "\n".join(
            part for part in [
                desc,
                raw_text,
                f"시각 요소:\n{elements}" if elements else "",
                f"시각 관계:\n{relations}" if relations else "",
                f"배치:\n{layout}" if layout else "",
            ]
            if part
        )
        text = f"시각자료({asset_type}) - 슬라이드 {sn} {title}\n{body}".strip()
        items.append(
            EvidenceItem(
                uid=uid,
                kind="visual_asset",
                text=text,
                row=r,
                linked_node_id=aid or None,
                chunk_type="slide",
                slide_number=_to_int(sn),
                start_sec=_to_float(r.get("start_sec")),
                end_sec=_to_float(r.get("end_sec")),
            )
        )

    for r in structured.get("graphrag_entities", []):
        eid = str(r.get("graphrag_entity_id", ""))
        title = str(r.get("graphrag_title", "") or "")
        desc = str(r.get("graphrag_description", "") or "")
        gtype = str(r.get("graphrag_type", "") or "")
        slides = [x for x in (r.get("slide_numbers") or []) if x not in (None, "")]
        concepts = [x for x in (r.get("concept_names") or []) if x]
        scene_ids = [str(x) for x in (r.get("scene_ids") or []) if x]
        uid = f"gre:{eid}"
        if uid in seen or not (title or desc):
            continue
        seen.add(uid)
        meta = []
        if gtype:
            meta.append(f"유형: {gtype}")
        boost = _to_float(r.get("emphasis_boost_local"))
        final_weight = _to_float(r.get("final_weight"))
        emphasis_sources = [str(x) for x in (r.get("emphasis_sources") or []) if x]
        emphasis_keywords = []
        for key in ("emphasis_matched_keywords", "emphasis_visual_keywords"):
            for keyword in r.get(key) or []:
                keyword = str(keyword).strip()
                if keyword and keyword not in emphasis_keywords:
                    emphasis_keywords.append(keyword)
        if boost and boost > 0:
            desc_parts = [f"boost {boost:.2f}"]
            if final_weight is not None:
                desc_parts.append(f"final_weight {final_weight:.2f}")
            if emphasis_sources:
                desc_parts.append("sources: " + ", ".join(emphasis_sources[:4]))
            meta.append("강조 신호: " + " / ".join(desc_parts))
        if emphasis_keywords:
            meta.append("강조 키워드: " + ", ".join(emphasis_keywords[:8]))
        if concepts:
            meta.append("기존 개념 연결: " + ", ".join(str(x) for x in concepts[:4]))
        if slides:
            meta.append("관련 슬라이드: " + ", ".join(str(x) for x in slides[:6]))
        text = f"{title}\n{desc}".strip()
        if meta:
            text += "\n" + " / ".join(meta)
        items.append(
            EvidenceItem(
                uid=uid,
                kind="graphrag_entity",
                text=text,
                row=r,
                chunk_type="graphrag_entity",
                linked_node_id=eid,
            )
        )

    for r in structured.get("graphrag_relationships", []):
        sid, tid = str(r.get("src_id", "")), str(r.get("tgt_id", ""))
        src = str(r.get("src_title", "") or "")
        tgt = str(r.get("tgt_title", "") or "")
        desc = str(r.get("rel_description", "") or "")
        # Directed edges are not nodes. Use a stable citation key, including the whole
        # description so parallel edges with a common prefix do not collapse.
        source_id = "graphrag/relationship/" + paired.fingerprint([sid or src, tid or tgt, desc])[:32]
        uid = source_id
        if uid in seen or not (src or tgt or desc):
            continue
        seen.add(uid)
        text = f"{src} —(GraphRAG 관계)→ {tgt}"
        if desc:
            text += f"\n{desc}"
        edge_weight = _to_float(r.get("emphasis_edge_weight"))
        if edge_weight and edge_weight > _to_float(r.get("weight") or 0):
            text += f"\n강조 반영 관계 가중치: {edge_weight:.2f}"
        items.append(
            EvidenceItem(
                uid=uid,
                kind="graphrag_relationship",
                linked_node_id=source_id,
                text=text,
                row=r,
                chunk_type="graphrag_relationship",
            )
        )

    return items


def _collect_ids(structured: dict[str, list[dict[str, Any]]]) -> set[str]:
    ids: set[str] = set()
    for key in ("sub_concepts", "segments", "slides", "visual_assets", "annotations"):
        for r in structured.get(key, []):
            for fld in ("sub_id", "concept_id", "slide_id", "segment_id", "visual_asset_id", "annotation_id"):
                v = r.get(fld)
                if v:
                    ids.add(str(v).strip())
    for r in structured.get("graphrag_entities", []):
        for fld in ("graphrag_entity_id",):
            v = r.get(fld)
            if v:
                ids.add(str(v).strip())
        for fld in ("concept_ids", "slide_ids", "scene_ids"):
            for v in r.get(fld) or []:
                if v:
                    ids.add(str(v).strip())
    for r in structured.get("graphrag_relationships", []):
        for fld in ("src_id", "tgt_id"):
            v = r.get(fld)
            if v:
                ids.add(str(v).strip())
        for fld in ("src_concept_ids", "tgt_concept_ids"):
            for v in r.get(fld) or []:
                if v:
                    ids.add(str(v).strip())
    return {x for x in ids if x}


def _intent_prior_for_kind(kind: str, intent_weights: dict[str, float], prior_map: dict[str, dict[str, float]]) -> float:
    acc = 0.0
    for intent_name, w in intent_weights.items():
        row = prior_map.get(intent_name) or prior_map.get("general", {})
        acc += w * float(row.get(kind, 0.7))
    return acc


def _kw_score(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    t = text.lower()
    hits = sum(1 for k in keywords if k.lower() in t)
    return min(1.0, hits / max(3, len(keywords) * 0.5))


def _is_slide_importance_query(question: str) -> bool:
    q = re.sub(r'\s+', '', question)
    return bool(re.search(r'(?:중요한|핵심적인|강조된)슬라이드|슬라이드(?:의)?(?:순위|중요도|랭킹)', q))


def _is_exam_prep_query(question: str) -> bool:
    q = question.replace(" ", "")
    return any(k in q for k in ("시험", "출제", "시험대비", "나올것같", "나올만한"))


def _is_example_query(question: str, intent_weights: dict[str, float] | None = None) -> bool:
    if intent_weights and _intent_weight(intent_weights, "example") >= 0.25:
        return True
    q = question.replace(" ", "")
    return any(k in q for k in ("예시", "사례", "예를들", "예는", "예가", "예로"))


def _example_subject_terms(question: str, keywords: list[str]) -> list[str]:
    terms: list[str] = []
    m = re.search(r"(.+?)의\s*(?:예시|사례|예는|예가|예로)", question.strip())
    if m:
        subject = m.group(1).strip(" ?!.,，。")
        if subject:
            terms.append(subject)
    for kw in keywords:
        kw = str(kw or "").strip()
        if len(kw) >= 2 and kw not in {"예시", "사례"} and kw not in terms:
            terms.append(kw)
    return terms[:5]


def _example_directness_score(it: EvidenceItem, subject_terms: list[str]) -> float:
    raw = it.text or ""
    compact = re.sub(r"\s+", "", raw.lower())
    if not compact or not subject_terms:
        return 0.0
    has_subject = any(
        term.lower() in raw.lower() or term.lower().replace(" ", "") in compact
        for term in subject_terms
    )
    if not has_subject:
        return 0.0
    if any(marker in compact for marker in ("예시", "사례", "예를들", "예로", "대표적예")):
        return 1.0
    if "등" in compact:
        return 0.75
    if re.search(r"\([^)]*,[^)]*\)", raw):
        return 0.6
    return 0.0


def _is_overview_item(it: EvidenceItem) -> bool:
    text = (it.text or "").replace(" ", "").lower()
    return any(k in text for k in ("강의목표", "강의의목표", "학습목표", "목차", "개요", "chapter"))


def _is_visual_query(question: str) -> bool:
    return any(k in question for k in ("시각자료", "그림", "이미지", "도표", "비교표", "다이어그램", "구조도", "화살표", "양방향")) or bool(
        re.search(r'(?:^|\s)표(?:에서|에는|에|를|의|는|가|와|로|\s|$)', question))


def _is_current_visual_query(question: str) -> bool:
    if _is_visual_list_query(question):
        return False
    return _is_visual_query(question) and any(
        k in question for k in ("이 ", "이것", "이거", "저 ", "저것", "저거", "현재", "지금", "보고 있는", "보고있는")
    )


def _is_visual_list_query(question: str) -> bool:
    if not _is_visual_query(question):
        return False
    q = question.replace(" ", "")
    return (
        any(k in q for k in ("이강의에서", "전체", "모두", "전부"))
        and any(k in q for k in ("나오는", "등장하는", "있는장면", "있는슬라이드", "장면들", "슬라이드들", "슬라이드만"))
    )


def _is_visual_interpretation_query(question: str) -> bool:
    if not _is_visual_query(question):
        return False
    q = question.replace(" ", "")
    return any(k in q for k in ("뭘의미", "무엇을의미", "의미해", "의미야", "왜", "이유", "설명해", "나타내", "말하는"))


def _is_emphasis_overview_query(question: str) -> bool:
    return "강조" in question and any(k in question for k in ("내용", "뭐", "무엇", "어떤", "핵심", "중요", "키워드", "개념"))


def _is_core_keyword_query(question: str) -> bool:
    return _is_exam_prep_query(question) or any(k in question for k in ("핵심 키워드", "중요 키워드", "주요 키워드", "핵심 개념", "주요 개념")) or (
        any(k in question for k in ("핵심", "중요", "주요"))
        and any(k in question for k in ("키워드", "개념", "용어", "내용"))
    )


def _intent_weight(intent_weights: dict[str, float], name: str) -> float:
    try:
        return float(intent_weights.get(name, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _is_lecture_overview_query(question: str, intent_weights: dict[str, float] | None = None) -> bool:
    if intent_weights and _intent_weight(intent_weights, "lecture_overview") >= 0.25 and _has_lecture_overview_scope(question):
        return True
    if intent_weights and _intent_weight(intent_weights, "lecture_overview") >= 0.25:
        return False
    return _has_lecture_overview_scope(question)


def _has_lecture_overview_scope(question: str) -> bool:
    q = question.replace(" ", "")
    overview_terms = (
        "강의내용요약",
        "내용요약",
        "전체요약",
        "전체내용",
        "전체흐름",
        "내용정리",
        "강의정리",
        "수업정리",
        "큰그림",
        "뭘배웠",
        "무엇을배웠",
        "어떤내용",
        "주로뭘",
        "주로무엇",
        "주로다뤄",
        "뭘다뤄",
        "무엇을다뤄",
        "전반적으로",
    )
    scoped_summary = bool(re.search(r'(?:강의|수업)(?:전체|전반)?(?:를|을)?(?:요약|정리)|전체(?:내용|흐름|요약|정리)', q))
    return any(
        k in q
        for k in overview_terms
    ) or scoped_summary


def _row_float(row: dict[str, Any] | None, key: str, default: float = 0.0) -> float:
    if not row:
        return default
    try:
        return float(row.get(key) or default)
    except (TypeError, ValueError):
        return default


def _entity_core_score(row: dict[str, Any] | None) -> float:
    """GraphRAG 개념 노드의 강의 중심성 + 강조 신호를 하나의 비교 점수로 묶는다."""
    return (
        _row_float(row, "final_weight")
        + 0.75 * _row_float(row, "emphasis_boost_local")
        + 0.20 * _row_float(row, "frequency")
        + 0.10 * _row_float(row, "degree")
    )


def _select_lecture_overview_items(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """전체 요약용 근거: 슬라이드 흐름을 보존하고, 핵심 개념/관계/강조/시각자료를 보강한다."""
    slides = [it for it in items if it.kind in {"slide_text", "slide_concept"} and it.slide_number is not None]
    slides.sort(key=lambda it: int(it.slide_number or 10**9))

    entities = [it for it in items if it.kind == "graphrag_entity"]
    entities.sort(key=lambda it: _entity_core_score(it.row), reverse=True)

    rels = [it for it in items if it.kind == "graphrag_relationship"]
    rels.sort(
        key=lambda it: (
            _row_float(it.row, "emphasis_edge_weight"),
            _row_float(it.row, "combined_degree"),
            _row_float(it.row, "weight"),
        ),
        reverse=True,
    )

    segments = [it for it in items if it.kind == "segment"]
    segments.sort(
        key=lambda it: (
            max(_row_float(it.row, "scene_emphasis_total"), _row_float(it.row, "slide_emphasis_total")),
            -(it.start_sec or 0.0),
        ),
        reverse=True,
    )

    visuals = [it for it in items if it.kind == "visual_asset"]
    visuals.sort(key=lambda it: int(it.slide_number or 10**9))

    selected: list[EvidenceItem] = []
    selected.extend(slides[:14])
    selected.extend(entities[:8])
    selected.extend(rels[:6])
    selected.extend(segments[:5])
    selected.extend(visuals[:5])
    annotations = sorted((it for it in items if _is_annotation_item(it)),
                         key=lambda it: (-_row_float(it.row, 'score'), it.uid))
    selected.extend(annotations[:4])

    seen: set[str] = set()
    out: list[EvidenceItem] = []
    for it in selected:
        if it.uid in seen:
            continue
        seen.add(it.uid)
        out.append(it)
    return out


def _cosine_mat(vectors: list[np.ndarray]) -> np.ndarray:
    """rows normalized, returns sim matrix len x len."""
    if not vectors:
        return np.array([])
    m = np.stack([v / (np.linalg.norm(v) + 1e-9) for v in vectors], axis=0)
    return m @ m.T


def _mmr(
    order_by_score: list[int],
    relevance: np.ndarray,
    sim_all: np.ndarray,
    k: int,
    lambda_: float,
) -> list[int]:
    """order_by_score: indices sorted by pre-score desc. Returns selected indices."""
    if not order_by_score:
        return []
    if k <= 0:
        return []
    if len(order_by_score) == 1 or sim_all.size == 0:
        return order_by_score[:k]
    selected: list[int] = []
    pool = list(order_by_score)
    while len(selected) < k and pool:
        best_i = -1
        best_val = -1e9
        for i in pool:
            div = 0.0
            if selected:
                div = max(float(sim_all[i, j]) for j in selected)
            val = lambda_ * float(relevance[i]) - (1.0 - lambda_) * div
            if val > best_val:
                best_val = val
                best_i = i
        selected.append(best_i)
        pool.remove(best_i)
    return selected


def _is_media_evidence(it: EvidenceItem) -> bool:
    return it.kind in {"segment", "slide_text", "slide_concept", "visual_asset"} or it.start_sec is not None


def _evidence_key(item: EvidenceItem) -> str:
    if item.linked_node_id:
        return 'node:' + item.linked_node_id
    return item.uid


def _append_vector_concepts(selected, structured, rows):
    """Give concepts their own small budget, without replacing existing physical evidence."""
    known = {r["graphrag_entity_id"] for r in structured.get("graphrag_entities", [])}
    retained = {item.linked_node_id for item in selected}
    added = []
    for item in _structured_to_items({"graphrag_entities": rows}):
        node = item.linked_node_id
        if node not in known:
            structured.setdefault("graphrag_entities", []).append(item.row)
        if node not in retained:
            item.retrieval_score = item.row["vector_cosine"]
            item.score_breakdown = {"concept_cosine": item.retrieval_score}
            item.row["final_evidence_rank"] = len(selected) + 1
            selected.append(item)
            added.append(node)
    structured["_retrieval_audit"]["concept_vectors"]["added_ids"] = added


def _dedupe_evidence(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """The same physical source from graph and vector search consumes one slot."""
    result: dict[str, EvidenceItem] = {}
    for item in items:
        key = _evidence_key(item)
        previous = result.get(key)
        if previous is None or (previous.kind.startswith('lance') and not item.kind.startswith('lance')):
            result[key] = item
    events: dict[str, EvidenceItem] = {}
    unique = []
    for item in result.values():
        event_id = str((item.row or {}).get('evidence_event_id') or '') if _is_annotation_item(item) else ''
        if not event_id:
            unique.append(item)
        elif event_id not in events or _row_float(item.row, 'score') > _row_float(events[event_id].row, 'score'):
            events[event_id] = item
    return unique + list(events.values())


def _prioritized_content_query(question: str, mode: str | None = None) -> bool:
    if mode is not None:
        # A major cause need not be the topic the lecturer called important.
        return mode in ("key_point", "emphasis")
    q = re.sub(r'\s+', '', question)
    return bool(re.search(r'(?:가장|제일)(?:중요|핵심|강조)', q)) or (
        any(term in q for term in ('중요', '핵심', '기억'))
        and any(term in q for term in ('정의', '문장', '내용', '개념', '한마디')))


def _repeated_mark_pair(items, question, scene_bounds=None, *, priority_intent=False):
    """Corroborating observations, not evidence of ink onset or of a unique maximum."""
    if not (priority_intent or _prioritized_content_query(question)):
        return ()
    speech = [(i, s) for i, s in enumerate(items) if s.kind == 'segment']
    best = max((s.retrieval_score or 0 for _, s in speech), default=0)
    pairs = []
    for j, m in enumerate(items):
        r = m.row or {}
        if (m.kind != 'annotation' or r.get('annotation_type') not in ('circle','underline')
                or r.get('confidence') == 'low' or not r.get('scene_id') or m.start_sec is None):
            continue
        target = str(r.get('target_content') or '').strip()
        if not 2 <= len(target) <= 60 or not re.search(r'\w', target):
            continue
        pattern = r'(?<!\w)' + r'\s*'.join(map(re.escape,target.split())) + (
            r'(?:이라고|라고|이란|이|가|을|를|은|는|에|도|의|만)?(?!\w)')
        for i, s in speech:
            row = s.row or {}
            if (s.start_sec is None or s.end_sec is None
                    or not s.start_sec <= m.start_sec < s.end_sec
                    or (s.retrieval_score or 0) < 0.85 * best
                    or (s.score_breakdown or {}).get('raw_semantic', 0) < 0.45):
                continue
            if row.get('scene_id') != r['scene_id']:
                before = (scene_bounds or {}).get(row.get('scene_id'))
                after = (scene_bounds or {}).get(r['scene_id'])
                if not (before and after and abs(before[1] - after[0]) <= .001
                        and before[0] <= s.start_sec < before[1]
                        and after[0] <= m.start_sec < after[1]):
                    continue
            repeats = len(re.findall(pattern, str(row.get('segment_text') or ''), re.I))
            if repeats >= 2:
                pairs.append((s.retrieval_score, min(repeats,4), _row_float(r,'score'), i, j))
    if not pairs:
        return ()
    *_, i, j = max(pairs)
    return (i, j)


def _importance_signal(text: str) -> float:
    compact = re.sub(r'\s+', '', text)
    if re.search(r'(?:중요|핵심).{0,12}(?:아니|않)|중요하지', compact):
        return 0.0
    return float(bool(re.search(
        r'중요한|중요합니다|중요하다|핵심|꼭기억|기억하세|기억하면|되살리|한문장|잊지', compact)))


def _local_importance(item: EvidenceItem) -> float:
    row = item.row or {}
    speech = row.get('nearby_speech') or []
    if not isinstance(speech, list):
        speech = [str(speech)]
    # Only saved local speech, never slide scores or inferred global importance.
    return max([_importance_signal(str(x)) for x in speech] +
               [_importance_signal(item.text) if _source_family(item) == 'speech' else 0.0])


def _source_family(item: EvidenceItem) -> str:
    if _is_annotation_item(item):
        return 'annotation'
    identifier = item.linked_node_id or ''
    if item.kind == 'segment' or identifier.startswith('segment/'):
        return 'speech'
    if item.kind in ('slide_text', 'slide_concept', 'visual_asset') or identifier.startswith('slide_'):
        return 'visual'
    return 'graph'


def _balanced_candidates(items: list[EvidenceItem], cap: int, keywords: list[str], question: str = '',
                         *, priority_mode=None) -> list[EvidenceItem]:
    buckets: dict[str, list[EvidenceItem]] = {}
    for item in _dedupe_evidence(items):
        buckets.setdefault(item.kind, []).append(item)
    prioritize = _prioritized_content_query(question, priority_mode)
    for bucket in buckets.values():
        bucket.sort(key=lambda it: (-(_local_importance(it) if prioritize else 0),
                                   -_kw_score(_semantic_text(it), keywords),
                                   -_row_float(it.row, 'direct_relevance'),
                                   -_row_float(it.row, 'relevance'), it.uid))
        indices, _ = _prefer_speech_occurrences(list(range(len(bucket))), bucket, question, allow_paraphrase=False)
        bucket[:] = [bucket[i] for i in indices]
    result = []
    # Round-robin avoids a large annotation/segment bucket hiding all graph concepts.
    while len(result) < cap and any(buckets.values()):
        for kind in sorted(buckets):
            if buckets[kind] and len(result) < cap:
                result.append(buckets[kind].pop(0))
    return result


def _speech_occurrence_rows(items):
    return [dict(item.row or {}, segment_id=item.linked_node_id,
                 segment_text=(item.row or {}).get('segment_text') or item.text)
            if _source_family(item) == 'speech' else {} for item in items]


def _marked_speech_additions(session, stem, question, retained, rows, limit=6):
    """Supplement, never evict, base candidates before their semantic rerank."""
    if occurrence_locked(question) or limit <= 0:
        return []
    marks = [x.linked_node_id for x in retained if x.kind == 'annotation' and x.linked_node_id]
    if not marks:
        return []
    owners = marked_speech_rows(session, stem, marks)
    existing = {x.linked_node_id for x in retained}
    # A condition and its consequence can straddle two immediately adjacent
    # speech segments. Only recover neighbors already returned by lexical search.
    adjacent = {}
    for index, item in enumerate(retained):
        if item.kind == 'segment':
            for near in (item.row or {}).get('neighbor_segments') or []:
                if near.get('start') is not None and item.end_sec is not None and -.25 <= near['start'] - item.end_sec <= 2:
                    adjacent.setdefault(near['id'], index)
    by_id = {r['segment_id']: r for r in rows if r.get('segment_id') in adjacent}
    by_id.update({r['segment_id']: r for r in owners})
    additions = []
    for key, row in by_id.items():
        if key in existing:
            continue
        signals = occurrence_signals(row, question)
        direct = {m['id'] for m in row.get('ink_annotations') or [] if m.get('new_during') or m.get('named_after_ink')}
        aligned = direct.intersection(signals['ink_annotation_ids'])
        if not aligned or not signals['ink_score']:
            continue
        hits = [i for i, m in enumerate(marks) if m in aligned]
        if not hits and key not in adjacent:
            continue
        priority = min(hits or [len(marks) + adjacent[key]])
        additions.append((priority, key, dict(row, occurrence_emphasis=signals)))
    return [r for _, _, r in sorted(additions)[:limit]]


def _prefer_speech_occurrences(selected, items, question='', relevance=None, facets=None, allow_paraphrase=True):
    rows = _speech_occurrence_rows(items)
    return prefer_repeated_indices(selected, rows, question, relevance, facets, allow_paraphrase=allow_paraphrase)


def _retain_definition_evidence(primary, items, question, relevance, limit):
    rows = _speech_occurrence_rows(items)
    candidates = definition_candidates(rows, question)
    candidates.sort(key=lambda i: (-occurrence_signals(rows[i], question)['strength'],
                                   -float(relevance[i]), items[i].uid))
    # Reserve at most two supplemental slots, never evict an existing primary source.
    additions = [i for i in candidates if i not in primary][:max(0, min(2, limit - len(primary)))]
    chosen = list(dict.fromkeys(additions + list(primary)))
    return chosen, [items[i].linked_node_id or items[i].uid for i in additions]


def _is_annotation_item(item: EvidenceItem) -> bool:
    return item.kind == 'annotation' or str(item.linked_node_id or '').startswith('annotation/')


def _lead_with_direct_speech(question, selected, structured, call, limit):
    if not selected:
        return selected
    raw = {}
    for row in structured.get('segments', []):
        key = row.get('segment_id')
        if key and row.get('segment_text') and (key not in raw or
                len(row.get('ink_annotations') or []) > len(raw[key].get('ink_annotations') or [])):
            raw[key] = row
    keys = list(dict.fromkeys([it.linked_node_id for it in selected if it.linked_node_id in raw] + list(raw)))
    audit = direct_speech.choose(question, [raw[k] for k in keys], call, selected[0].linked_node_id)
    structured['_retrieval_audit']['direct_speech'] = audit
    if not audit.get('parts'):
        return selected
    # Allocate distinct answers before expanding nearby slides/marks. Keep the
    # original primary budget and never split a bundle to make room afterwards.
    state = structured['_retrieval_audit']
    pinned = set(state['protected_base_ids'] + state.get('requested_annotation_ids', []))
    available = {it.linked_node_id or it.uid: it for it in selected}
    pinned.intersection_update(available)
    matches = {m['id']: m for m in audit['matches']}
    direct = []
    for part in audit['parts']:
        key = part['winner']
        if key not in pinned and len(pinned) >= limit:
            part['excluded'] = 'protected_capacity'
            continue
        item = available.pop(key, None)
        if item is None or item.kind != 'segment':
            item, = _structured_to_items({'segments': [raw[key]]})
        rec = matches[key]
        item.row = dict(item.row or {}, direct_answer_quote=rec['quote'], direct_answer_marks=rec['marks'])
        direct.append(item)
        pinned.add(key)
    audit['retained_ids'] = [it.linked_node_id for it in direct]
    if not direct:
        audit['not_applied'] = 'all_slots_protected'
        return selected
    remaining = sorted(available.items(), key=lambda pair: pair[0] not in pinned)
    return (direct + [it for _, it in remaining])[:limit]


def _semantic_text(item: EvidenceItem) -> str:
    """Rank content, not timestamps, coordinates, IDs or previously computed scores."""
    row = item.row or {}
    if _is_annotation_item(item):
        if not row:
            try:
                row = json.loads(item.text)
            except (ValueError, TypeError):
                row = {}
        keys = ('annotation_type', 'type', 'target_content', 'handwritten_content', 'speech_interpretation', 'linked_speech')
    elif item.kind == 'segment':
        keys = ('segment_text', 'concept')
    elif item.kind in ('slide_text', 'slide_concept'):
        keys = ('title', 'slide_text', 't1_structure', 'visual_asset_text')
    elif item.kind == 'graphrag_entity':
        keys = ('graphrag_title', 'graphrag_description', 'graphrag_type')
    elif item.kind == 'graphrag_relationship':
        keys = ('src_title', 'tgt_title', 'rel_description')
    elif item.kind == 'visual_asset':
        keys = ('title', 'description', 'raw_text', 'visual_elements_text', 'visual_relations_text')
    else:
        keys = ()
    text = '\n'.join(str(row[key]) for key in keys if row.get(key))
    if not text:
        text = re.sub(r'\[(?:segment/\d+|slide_\d+)\]\s*', '', item.text)
    if _source_family(item) == 'speech':
        references = resolved_references(row)
        if references:
            text += '\n' + '\n'.join(ref['target'] for ref in references)
        targets = reviewed_retrieval.target_text(row)
        if targets:
            text += '\n' + targets
    return text


def _final_occurrence_order(session, stem, question, selected, structured):
    linked_speech = [item for item in selected if _source_family(item) == 'speech'
                     and (item.row or {}).get('evidence_link_method')]
    if linked_speech:
        rows = _speech_occurrence_rows(linked_speech)
        enrich_segment_rows(session, stem, rows)
        for item, row in zip(linked_speech, rows):
            item.row = row
    rows = _speech_occurrence_rows(selected)
    order, changes = order_selected_speech(rows, question)
    result = [selected[i] for i in order]
    audit = structured.setdefault('_retrieval_audit', {})
    direct = audit.get('direct_speech', {}).get('retained_ids', [])
    if direct:
        priority = {key: i for i, key in enumerate(direct)}
        result.sort(key=lambda it: priority.get(it.linked_node_id, len(priority)))
    audit['final_occurrence_order'] = changes
    audit['selected_ids_before_final_order'] = [item.linked_node_id or item.uid for item in selected]
    for rank, item in enumerate(result, 1):
        item.row = dict(item.row or {}, final_evidence_rank=rank)
        if _source_family(item) == 'speech':
            signals = occurrence_signals(item.row or {}, question)
            item.row = dict(item.row or {}, occurrence_emphasis=signals)
            # Render observed neighboring cues with their own physical source IDs.
            cues = speech_support(item.row, question)
            if cues:
                item.row['supporting_speech'] = cues
                item.text += '\n인접한 원문 발화(연결 후보): ' + '; '.join(
                    f"[{cue['segment_id']}] {cue['text']}" for cue in cues)
    return result


def _pair_referent_sources(session, stem, question, selected, structured, result, limit):
    about_speech = speech_scoped(question)
    scope = structured.get('_utterance_scope')
    candidates = []
    for item in selected:
        sid = item.linked_node_id
        if not sid or not sid.startswith("segment/") or (scope is not None and sid != scope.get("segment_id")):
            continue
        target = (item.row or {}).get("deictic_target")
        if isinstance(target, str):
            try:
                target = json.loads(target)
            except ValueError:
                continue
        marks = target.get("candidates") if isinstance(target, dict) else None
        if not isinstance(marks, list) or len(marks) != 1:
            continue
        mark = marks[0]
        ref = target.get("grounded_referent") or {}
        if (ref.get("basis")!=CONTEXTUAL_BASIS or ref.get("annotation_id")!=mark.get("annotation_id")
                or not ref.get("supporting_speech")):
            ref = {}
        if not about_speech and not ref:
            continue
        if (mark.get("match_method") in ("onset_during_utterance","growth_during_utterance")
                and mark.get("annotation_id") and (mark.get("target_content") or mark.get("handwritten_content"))):
            candidates.append((item,mark["annotation_id"],ref))
    if not candidates:
        return
    matches = {sid:(ann,link) for sid,ann,link in ink_sources_for_referents(session, stem, [
        {"seg":item.linked_node_id,"source":source,
         **({"support_ids":[w["segment_id"] for w in ref["supporting_speech"]]} if ref else {})}
        for item,source,ref in candidates])}
    by_id = {item.linked_node_id:item for item in result}
    # Keep primary evidence. A verified pair needs at most two of the optional
    # expansion slots; don't spend those slots on unrelated neighbors first.
    for item, _, ref in sorted(candidates,key=lambda entry:not entry[2]):
        sid = item.linked_node_id
        if sid not in matches:
            continue
        ann, link = matches[sid]
        witnesses = link.pop("_witnesses",{})
        aid = ann["annotation_id"]
        if len(result) + int(sid not in by_id) + int(aid not in by_id) > limit:
            continue
        if sid not in by_id:
            result.append(item)
            by_id[sid] = item
        if aid not in by_id:
            source, = _structured_to_items({"annotations":[ann]})
            result.append(source)
            by_id[aid] = source
        label = "선이 실제로 늘어난" if link["method"] == "growth_during_utterance" else "새 획이 시작된"
        by_id[sid].text += f"\n이 발화 중 {label} 화면 기록: [{aid}] (지시 대상의 시각적 단서)."
        by_id[aid].text += f"\n해당 시각의 발화 원본: [{sid}]."
        support = ref.get("supporting_speech") or []
        expected = [w["segment_id"] for w in support]
        if (support and link.get("inference_basis")==CONTEXTUAL_BASIS
                and all(w["segment_id"] in witnesses and w["quote"] in witnesses[w["segment_id"]]["segment_text"]
                        for w in support) and len(result)+len(set(expected)-by_id.keys()) <= limit):
            for wid in expected:
                if wid not in by_id:
                    source, = _structured_to_items({"segments":[witnesses[wid]]})
                    by_id[wid] = source
                    result.append(source)
                    structured.setdefault("segments",[]).append(witnesses[wid])
            by_id[sid].text += (f"\n문맥상 ‘{ref['mention']}’의 추정 대상: {ref['target_content']}. "
                               f"근거: 그때의 화면 필기 [{aid}]와 대상을 말한 주변 발화 "
                               + ", ".join(f"[{wid}]" for wid in expected) + ".")
        structured.setdefault("annotations",[]).append(ann)
        structured.setdefault("deictic_links",[]).append(link)


def _attach_linked_evidence(session, stem, question, selected, structured, limit=18, *, priority_mode=None):
    state = structured.get('_retrieval_audit', {})
    protected = state.get('protected_base_ids')
    if protected is not None and state.get('direct_speech', {}).get('retained_ids'):
        protected = [*protected, *state['direct_speech']['retained_ids'], *state.get('requested_annotation_ids', [])]
    primary = ([x for x in selected if (x.linked_node_id or x.uid) in protected] if protected is not None
               else [x for x in selected if not _is_annotation_item(x)][:min(12, limit)])
    marking_query = any(term in question for term in ('강조', '밑줄', '동그라미', '필기', '표시', '짚'))
    mark_ids = (structured.get('_mark_lookup') or {}).get('ids', [])
    pinned = {x.linked_node_id:x for x in selected if x.linked_node_id in mark_ids}
    prioritize = _prioritized_content_query(question, priority_mode)
    anchors = sorted(selected, key=lambda x: (
        0 if x.linked_node_id in pinned else 1,
        -(_local_importance(x) if prioritize else 0),
        not _is_annotation_item(x) if marking_query else _is_annotation_item(x),
        -float(x.retrieval_score or 0)))
    anchor_order, _ = _prefer_speech_occurrences(list(range(len(anchors))), anchors, question)
    anchors = [anchors[i] for i in anchor_order]
    seeds = [{'id': x.linked_node_id, 'kind': x.kind, 'text': x.text,
              'score': x.retrieval_score, 'slide_number': x.slide_number}
             for x in anchors if x.linked_node_id]
    bundles = retrieve_linked_bundles(session, stem, seeds, question, max_bundles=4)
    result = ([pinned[key] for key in mark_ids if key in pinned] + list(primary))[:limit]
    _pair_referent_sources(session, stem, question, selected, structured, result, limit)
    chosen = {_evidence_key(x): x for x in result}
    used = []
    for number, bundle in enumerate(bundles):
        anchor = [x for x in selected if x.linked_node_id == bundle.get('anchor_id')]
        additions = _dedupe_evidence(anchor + _structured_to_items(bundle.get('structured', {})))
        novel = [x for x in additions if _evidence_key(x) not in chosen]
        if len(result) + len(novel) > limit:
            continue
        bundle_id = f"linked:{number}:{bundle.get('anchor_id', '')}"
        for item in additions:
            key = _evidence_key(item)
            if key not in chosen:
                result.append(item)
                chosen[key] = item
            member = chosen[key]
            member.bundle_ids = list(dict.fromkeys((member.bundle_ids or []) + [bundle_id]))
            member.row = dict(member.row or {}, evidence_link_method=bundle.get('reason'),
                              semantic_alignment=bundle.get('semantic_alignment', 'unverified'))
        used.append({**{k: v for k, v in bundle.items() if k != 'structured'},
                     'bundle_id': bundle_id, 'member_ids': [x.linked_node_id for x in additions]})
        for kind, rows in bundle.get('structured', {}).items():
            structured.setdefault(kind, []).extend(rows)
        for link in bundle.get('links', []):
            if link.get('relationship_type') in ('TEMPORALLY_OVERLAPS', 'DEICTIC_CANDIDATE', 'REFERS_TO_REVIEWED_MARK','REFERS_TO_OBSERVED_MARK'):
                key = 'temporal_links' if link['relationship_type'] == 'TEMPORALLY_OVERLAPS' else 'deictic_links'
                structured.setdefault(key, []).append(link)
    for item in selected:
        key = _evidence_key(item)
        if key not in chosen and len(result) < limit:
            result.append(item)
            chosen[key] = item
    structured['_linked_bundles'] = used
    return result


def _select_primary_sources(items, order, relevance, similarity, facet_similarities, count, lambda_):
    """Protect relevant speech and multi-part requests without a slide-only quota fill."""
    primary = [i for i in order if not _is_annotation_item(items[i])]
    selected = []
    speech = [i for i in primary if _source_family(items[i]) == 'speech']
    if speech:
        best = max(float(relevance[i]) for i in speech)
        eligible = [i for i in speech if float(relevance[i]) >= max(0.25, best * 0.65)]
        for similarities in facet_similarities:
            if eligible and len(selected) < count:
                best_i = max(eligible, key=lambda i: float(similarities[i]))
                if float(similarities[best_i]) >= 0.25 and best_i not in selected:
                    selected.append(best_i)
        for i in _mmr(eligible, relevance, similarity, min(4, count), lambda_):
            if i not in selected and len(selected) < min(4, count):
                selected.append(i)
    ranked = _mmr(primary, relevance, similarity, len(primary), lambda_)
    for i in ranked:
        if len(selected) >= count:
            break
        if i in selected:
            continue
        if _source_family(items[i]) == 'visual':
            if sum(_source_family(items[j]) == 'visual' for j in selected) >= 3:
                continue
            if sum(_source_family(items[j]) == 'visual' and items[j].slide_number == items[i].slide_number
                   for j in selected) >= 2:
                continue
        selected.append(i)
    return selected


def _distance_to_score(dist: Optional[float]) -> float:
    if dist is None or (isinstance(dist, float) and math.isnan(dist)):
        return 0.0
    return 1.0 / (1.0 + float(dist))


def _df_to_lance_items(df, *, strict: bool, allowed_ids: set[str]) -> list[EvidenceItem]:
    out: list[EvidenceItem] = []
    if df is None or len(df) == 0:
        return out
    for _, row in df.iterrows():
        dist = row.get("_distance")
        try:
            d = float(dist) if dist is not None else None
        except (TypeError, ValueError):
            d = None
        full_text = str(row.get("text", ""))
        text = full_text[:4000]
        linked = str(row.get("linked_node_id", "") or "").strip()
        kind = "lance_strict" if (linked and linked in allowed_ids) else "lance_soft"
        if strict and kind != "lance_strict":
            continue
        if not strict and kind != "lance_soft":
            continue
        sc = _distance_to_score(d) if d is not None else 0.5
        uid = f"lance:{row.get('chunk_id','')}"
        out.append(
            EvidenceItem(
                uid=uid,
                kind=kind,
                text=text,
                row=None,
                lance_score=sc,
                full_text=full_text,
                linked_node_id=linked or None,
                chunk_type=str(row.get("chunk_type", "") or ""),
                slide_number=row.get("slide_number"),
                start_sec=float(row["start_sec"]) if row.get("start_sec") is not None else None,
                end_sec=float(row["end_sec"]) if row.get("end_sec") is not None else None,
            )
        )
    return out


def _lance_two_pass(
    stem: str,
    question: str,
    lance_root: Path,
    allowed_ids: set[str],
    top1: int,
    top2: int,
    min_strict: int,
    query_vector=None,
) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
    """strict: linked in allowed_ids. soft: all stem hits, for gap filling."""
    strict_items: list[EvidenceItem] = []
    soft_items: list[EvidenceItem] = []
    try:
        opts = {} if query_vector is None else {"query_vector": query_vector}
        df1 = lance_search(stem=stem, query=question, lance_root=lance_root, top_k=top1, **opts)
        strict_items = _df_to_lance_items(df1, strict=True, allowed_ids=allowed_ids)
        if len(strict_items) < min_strict:
            df2 = lance_search(stem=stem, query=question, lance_root=lance_root, top_k=top2, **opts)
            soft_items = _df_to_lance_items(df2, strict=False, allowed_ids=allowed_ids)
            # dedupe by chunk id
            seen = {i.uid for i in strict_items}
            soft_items = [x for x in soft_items if x.uid not in seen]
    except Exception:
        if query_vector is not None:
            raise
        pass
    return strict_items, soft_items


def _l4_document_supplement(root, stem, question, query, keywords, model, *, take,
                            pool_size, semantic_weight, keyword_weight, diversity):
    """Rank only the lecture's GraphRAG passages; never compete for the physical slots."""
    hits = lance_search(stem=stem, query=question, lance_root=root, top_k=pool_size,
                        query_vector=query)
    if hits.empty:
        raise ValueError("No L4 text units for the requested lecture")
    if not ((hits["stem"] == stem) & (hits["chunk_type"] == "text_unit")
            & (hits["embedding_model"] == model)
            & (hits["embedding_provider"] == DEFAULT_EMBEDDING_PROVIDER)).all():
        raise ValueError("Unexpected L4 document index")
    entries = _df_to_lance_items(hits, strict=False, allowed_ids=set())
    vectors = np.asarray(hits["vector"].tolist(), dtype=np.float32)
    cosine = (vectors @ query) / ((np.linalg.norm(vectors, axis=1) + 1e-9) *
                                  (np.linalg.norm(query) + 1e-9))
    scores = np.array([semantic_weight * float(cosine[i]) +
                       keyword_weight * _kw_score(_semantic_text(item), keywords)
                       for i, item in enumerate(entries)])
    order = sorted(range(len(entries)), key=lambda i: (-scores[i], entries[i].uid))
    eligible = [i for i in order if cosine[i] >= 0.25]
    picked = _mmr(eligible, scores, _cosine_mat(list(vectors)), take, diversity)
    for i in picked:
        entries[i].retrieval_score = float(scores[i])
    return [entries[i] for i in picked], {
        "candidates": [entries[i].linked_node_id for i in order],
        "selected": [entries[i].linked_node_id for i in picked],
    }


def _lance_mode(cfg: dict[str, Any], *, comparison=False) -> str:
    lance_cfg = cfg.get("lance") if isinstance(cfg.get("lance"), dict) else {}
    raw = (
        os.getenv("GRAPHLEC_LANCE_MODE")
        or cfg.get("lance_mode")
        or lance_cfg.get("mode")
        or ("context" if comparison else "bonus_only")
    )
    mode = str(raw).strip().lower()
    if mode in {"off", "disabled", "disable", "none", "false", "0", "no"}:
        return "off"
    if mode in {"context", "prompt", "direct", "true", "1", "on"}:
        return "context"
    if mode in {"bonus", "bonus_only", "support", "signal"}:
        return "bonus_only"
    return "bonus_only"


def _lance_support_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    raw = cfg.get("lance_support") if isinstance(cfg.get("lance_support"), dict) else {}
    base_override = raw.get("base_bonus") if isinstance(raw.get("base_bonus"), dict) else {}
    weight_override = raw.get("match_weight") if isinstance(raw.get("match_weight"), dict) else {}
    return {
        "max_bonus_per_item": float(raw.get("max_bonus_per_item", 0.12)),
        "base_bonus": {
            "visual_asset": 0.10,
            "slide_text": 0.08,
            "slide_concept": 0.08,
            "segment": 0.05,
            "graphrag_entity": 0.05,
            "graphrag_relationship": 0.03,
            "sub_concept": 0.03,
            **base_override,
        },
        "match_weight": {
            "linked_node_id": 1.00,
            "slide_number": 0.75,
            "time_overlap": 0.60,
            **weight_override,
        },
    }


def _normalize_id(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _add_id(ids: set[str], v: Any) -> None:
    s = _normalize_id(v)
    if s:
        ids.add(s)


def _item_ids(it: EvidenceItem) -> set[str]:
    ids: set[str] = set()
    _add_id(ids, it.linked_node_id)
    if ":" in it.uid:
        for part in it.uid.split(":")[1:]:
            _add_id(ids, part)
    row = it.row or {}
    for fld in (
        "sub_id",
        "concept_id",
        "slide_id",
        "segment_id",
        "visual_asset_id",
        "graphrag_entity_id",
        "src_id",
        "tgt_id",
    ):
        _add_id(ids, row.get(fld))
    for fld in ("concept_ids", "slide_ids", "scene_ids", "src_concept_ids", "tgt_concept_ids"):
        for v in row.get(fld) or []:
            _add_id(ids, v)
    return ids


def _time_overlaps(a0: Optional[float], a1: Optional[float], b0: Optional[float], b1: Optional[float]) -> bool:
    if a0 is None or b0 is None:
        return False
    a_end = a1 if a1 is not None else a0
    b_end = b1 if b1 is not None else b0
    return max(float(a0), float(b0)) <= min(float(a_end), float(b_end)) + 1.0


def _lance_match_reasons(it: EvidenceItem, hit: EvidenceItem) -> list[str]:
    reasons: list[str] = []
    linked = _normalize_id(hit.linked_node_id)
    if linked and linked in _item_ids(it):
        reasons.append("linked_node_id")
    item_slide = _to_int(it.slide_number)
    hit_slide = _to_int(hit.slide_number)
    if item_slide is not None and hit_slide is not None and item_slide == hit_slide:
        reasons.append("slide_number")
    if _time_overlaps(it.start_sec, it.end_sec, hit.start_sec, hit.end_sec):
        reasons.append("time_overlap")
    return reasons


def _apply_lance_support_bonus(
    items: list[EvidenceItem],
    lance_hits: list[EvidenceItem],
    cfg: dict[str, Any],
) -> None:
    support_cfg = _lance_support_cfg(cfg)
    max_bonus = float(support_cfg["max_bonus_per_item"])
    base_bonus: dict[str, float] = support_cfg["base_bonus"]
    match_weight: dict[str, float] = support_cfg["match_weight"]
    for it in items:
        it.lance_support_bonus = 0.0
        it.lance_support_hits = 0
        it.lance_support_reasons = []

    for hit in lance_hits:
        hit_score = float(hit.lance_score or 0.5)
        for it in items:
            if it.kind.startswith("lance"):
                continue
            reasons = _lance_match_reasons(it, hit)
            if not reasons:
                continue
            strongest = max(float(match_weight.get(r, 0.0)) for r in reasons)
            if strongest <= 0:
                continue
            base = float(base_bonus.get(it.kind, 0.03))
            bonus = base * hit_score * strongest
            if bonus <= 0:
                continue
            it.lance_support_bonus = min(max_bonus, it.lance_support_bonus + bonus)
            it.lance_support_hits += 1
            reason_text = ",".join(reasons)
            if it.lance_support_reasons is not None and reason_text not in it.lance_support_reasons:
                it.lance_support_reasons.append(reason_text)


def build_sectioned_context(
    question: str,
    intent_weights: dict[str, float],
    items: list[EvidenceItem],
    max_chars: int,
) -> str:
    lines = [
        f"질문: {question}",
        "",
        "[질문 의도(모델 추론)]",
        ", ".join(f"{k}: {v:.2f}" for k, v in sorted(intent_weights.items(), key=lambda x: -x[1]) if v >= 0.03),
        "",
        "[검색·재순위로 선택된 근거]",
        "아래 내용만 사실로 사용한다. 서로 다른 출처를 골랐다.",
    ]
    if sum(bool((it.row or {}).get('direct_answer_quote')) for it in items) > 1:
        lines.append("질문의 각 부분에 해당하는 발화를 함께 검토한다. 각 주장에 실제 사용한 출처만 인용한다. "
                     "첫 발화나 필기 수로 서로 다른 항목의 중요도를 판단하지 않는다.")
    elif items and (items[0].row or {}).get('direct_answer_quote'):
        lines.append("첫 발화의 직접 답변 구절을 확인하라. 실제 답을 뒷받침하면 그 주장 바로 뒤에 "
                     "해당 segment/번호를 인용하라. 뒷받침하지 않으면 인용하지 말라.")
    for context in build_prompt_contexts(intent_weights, items, max_chars, question=question):
        lines.append(context)
        lines.append("")
    pair = {it.kind:it for it in items if (it.row or {}).get('repeated_mark_support')}
    if 'segment' in pair and 'annotation' in pair:
        speech, mark = pair['segment'], pair['annotation']
        lines.append(f"중요도 질문의 대조 근거: {speech.linked_node_id}에서 반복한 표현 "
                     f"{mark.row['target_content']!r}이 {mark.linked_node_id}의 표시 대상과 일치한다. "
                     "질문과 관련되면 무엇을 강조했는지 내용으로 답한다. 반복 발화와 같은 표현의 표시를 "
                     "함께 근거로 삼은 문장 바로 뒤에 두 출처 ID를 한 괄호로 인용한다. "
                     "표시 자체를 묻지 않았다면 모양을 설명하는 문장을 따로 만들지 않는다. "
                     "관련이 없으면 사용하지 않는다. 이것만으로 단일 항목의 최상위 순위나 획을 그린 순간을 "
                     "단정하지 않는다.")
    if _intent_weight(intent_weights, "lecture_overview") >= 0.25:
        lines.append(
            "강의 전체 요약 질문이다. 슬라이드 순서를 중심으로 전체 흐름을 요약하고, 핵심 개념과 중요한 시각자료/강조 근거는 보조로만 사용한다. "
            "답변은 한 문장 요약, 강의 흐름 3~5개, 핵심 개념 3~5개로 간결하게 작성한다."
        )
    else:
        lines.append(
            "질문에 정의·예시·설명 등 여러 요구가 섞여 있으면, 위 근거에서 가능한 범위로 각각에 답하고 "
            "특정 유형에 근거가 없으면 그 점을 정중하게 짧게 밝힌다."
        )
    return "\n".join(lines).strip()


def _prompt_ordered_items(
    intent_weights: dict[str, float],
    items: list[EvidenceItem],
) -> list[EvidenceItem]:
    """Return evidence in the same order used inside the answer prompt."""
    if items and all(isinstance((item.row or {}).get('final_evidence_rank'), int) for item in items):
        return sorted(items, key=lambda item: item.row['final_evidence_rank'])
    buckets: dict[str, list[EvidenceItem]] = {}
    for it in items:
        buckets.setdefault(it.kind, []).append(it)

    if _intent_weight(intent_weights, "lecture_overview") >= 0.25:
        order = [
            "slide_text",
            "slide_concept",
            "graphrag_entity",
            "graphrag_relationship",
            "segment",
            "annotation",
            "visual_asset",
            "sub_concept",
            "lance_strict",
            "lance_soft",
        ]
    else:
        order = [
            "visual_asset",
            "graphrag_entity",
            "graphrag_relationship",
            "sub_concept",
            "slide_text",
            "slide_concept",
            "segment",
            "annotation",
            "lance_strict",
            "lance_soft",
        ]
    ordered: list[EvidenceItem] = []
    for bk in order:
        ordered.extend(buckets.get(bk, []))
    grouped = []
    seen = set()
    for item in ordered:
        if item.uid in seen:
            continue
        related = [x for x in ordered if set(x.bundle_ids or []) & set(item.bundle_ids or [])]
        for member in [item] + related:
            if member.uid not in seen:
                grouped.append(member)
                seen.add(member.uid)
    return grouped


def build_prompt_contexts(
    intent_weights: dict[str, float],
    items: list[EvidenceItem],
    max_chars: int,
    *, question: str = "",
) -> list[str]:
    """Build evidence snippets in the exact evidence order used by the prompt."""
    contexts: list[str] = []
    source_ids = {it.linked_node_id for it in items if it.linked_node_id}
    for it in _prompt_ordered_items(intent_weights, items):
        tag = {
            "sub_concept": "개념 관계",
            "graphrag_entity": "GraphRAG 개념",
            "graphrag_relationship": "GraphRAG 개념 관계",
            "visual_asset": "시각자료",
            "slide_text": "슬라이드 본문",
            "slide_concept": "슬라이드-개념",
            "segment": "음성 구간",
            "annotation": "화면 필기 및 표시",
            "lance_strict": "의미 검색(그래프 연동)",
            "lance_soft": "의미 검색(보조)",
        }.get(it.kind, it.kind)
        meta = f"[{tag}]"
        if it.linked_node_id:
            meta += f" 출처 {it.linked_node_id}"
        if it.bundle_ids:
            meta += ' · 연결 묶음 ' + ', '.join(it.bundle_ids)
            meta += ' · 연결 방식 ' + str((it.row or {}).get('evidence_link_method', 'source_link'))
            meta += ' (출처 연결이며 시간 근접만으로 의미 일치를 보장하지 않음)'
        if it.slide_number is not None:
            meta += f" 슬라이드 {it.slide_number}"
        if it.start_sec is not None:
            meta += f" · 약 {it.start_sec:.1f}초"
        if it.kind == "lance_soft":
            meta += " (그래프 id 미일치 보조)"
        context = f"{meta}\n{it.passage(question, max_chars)}"
        context += reviewed_screen_note(it.row, source_ids, it.linked_node_id)
        if (it.row or {}).get('timed_referent_note'):
            context += '\n' + it.row['timed_referent_note']
        if (it.row or {}).get('direct_answer_quote'):
            context += '\n직접 답변 원문: ' + it.row['direct_answer_quote']
            for m in it.row['direct_answer_marks']:
                context += f"\n같은 발화 중 새로 표시된 답 관련 대상: {m['target']} ({m['id']})"
        contexts.append(context)
    return contexts


def _mark_metadata(marks, types, terms, truncated):
    ids = [r['annotation_id'] for r in marks]
    note = ("표시의 종류·대상·관측 시각은 관측 사실이다. 표시한 이유는 별개다. "
            "같은 시각이나 인접 발화는 설명 맥락이며, 발화가 이유를 직접 밝히지 않으면 단정하지 않는다.")
    if ids:
        note += " 종류·설명·동시 발화로 찾은 표시 후보: " + ", ".join(ids) + ". 설명에 도형이 있다는 사실만으로 그 도형을 따로 그렸다고 단정하지 않는다."
    if len(ids) > 1:
        note += " 조건에 맞는 관측이 여러 건이다. 서로 다른 대상을 하나로 단정하지 않는다."
    if truncated:
        note += " 후보 중 일부만 표시했다."
    return {'ids': ids, 'types': types, 'terms': terms, 'note': note}


def _scoped_mark_evidence(session, stem, question, marks, lookup, weights, max_chars):
    ids = lookup['ids']
    structured = {'annotations': list(marks), '_mark_lookup': lookup}
    if not ids:
        return '', weights, set(), structured, []
    anchors = _structured_to_items(structured)
    seeds = [{'kind':'annotation','id':key} for key in ids]
    bundles = retrieve_linked_bundles(session,stem,seeds,question,max_bundles=len(seeds))
    selected = list(anchors)
    for bundle in bundles:
        for key, field in [('annotations','annotation_id'),('slides','slide_id'),('segments','segment_id')]:
            known = {r[field] for r in structured.get(key,[])}
            structured.setdefault(key,[]).extend(r for r in bundle['structured'][key] if r[field] not in known)
        for link in bundle['links']:
            key = {'TEMPORALLY_OVERLAPS':'temporal_links','DEICTIC_CANDIDATE':'deictic_links',
                   'REFERS_TO_REVIEWED_MARK':'deictic_links','REFERS_TO_OBSERVED_MARK':'deictic_links'}.get(link['relationship_type'])
            if key:
                structured.setdefault(key,[]).append(link)
        selected.extend(_structured_to_items(bundle['structured']))
    # Anchors were actually observed. Neighbors must not displace or relabel them.
    unique = {}
    for it in selected:
        unique.setdefault(_evidence_key(it),it)
    selected = list(unique.values())
    for rank,it in enumerate(selected,1):
        it.row = dict(it.row or {},final_evidence_rank=rank)
    context = build_sectioned_context(question,weights,selected,max_chars) + '\n' + lookup['note']
    return context, weights, _collect_ids(structured), structured, selected


def comparison_question(question, extract, call, model, current_slide, current_scene):
    def vectorize(text):
        return embed_query(get_embedding_client(DEFAULT_EMBEDDING_PROVIDER), text,
                           model=DEFAULT_EMBEDDING_MODEL, provider=DEFAULT_EMBEDDING_PROVIDER)

    return paired.get_plan(
        question, model=model, embedding=[DEFAULT_EMBEDDING_PROVIDER, DEFAULT_EMBEDDING_MODEL],
        current_slide=current_slide, current_scene=current_scene, prompt=INTENT_SYSTEM_PROMPT,
        extract=extract, vectorize=vectorize,
        infer=lambda contract: infer_intents_json(question, call, answer_contract=contract, strict=True))


def _visit_sources(session, stem, question, numbers, info, limits):
    """Use the complete matching visits, never the first N database rows."""
    structured = run_numbered_slide_queries(
        session, stem, numbers, info["keywords"], at_time=info["time"], sample=False)
    candidates = _structured_to_items(structured)
    links = [dict(segment_id=seg["id"], annotation_id=mark["annotation_id"])
             for mark in structured["annotations"] for seg in mark["overlapping_speech"] if seg["id"]]
    per_item = int(limits.get("max_context_chars_per_item", 900))
    budget = int(limits.get("mmr_pick_k", 18)) * per_item
    # No preferred timestamp for a title. Include both early and late visits.
    center = info["time"] if info["time"] is not None else float("inf")
    items = select_temporal_evidence(candidates, question, center, links, budget, per_item)
    items.sort(key=lambda it: (it.start_sec if it.start_sec is not None else math.inf, it.uid))
    for rank, item in enumerate(items, 1):
        item.row["final_evidence_rank"] = rank
    structured["_retrieval_audit"] = dict(
        template="slide_visits", resolved_slides=list(numbers),
        candidate_ids=[it.linked_node_id for it in candidates],
        selected_ids=[it.linked_node_id for it in items])
    context = build_sectioned_context(question, info["intent"], items, per_item) if items else ""
    if context:
        context += ("\n지정한 슬라이드의 각 등장 시점을 구분한다. 서로 다른 시점의 상태를 섞지 않는다. "
                    "화면과 겹친 발화의 일부는 화면 전환 전후에 걸칠 수 있다.")
        missing = set(numbers) - {s["slide_number"] for s in structured["slides"]}
        if missing:
            context += f"\n근거가 없는 슬라이드 번호: {sorted(missing)}. 이 부분은 추측하지 않는다."
    return context, info["intent"], _collect_ids(structured), structured, items


def run_enhanced_content_pipeline(
    session,
    stem: str,
    question: str,
    extract_keywords_fn: Callable[[str], list[str]],
    call_gemini_raw: Callable[[str, str], str],
    current_slide_number: int | None = None,
    answer_contract: dict | None = None,
    plan: dict | None = None,
) -> tuple[str, dict[str, float], set[str], dict[str, list[dict[str, Any]]], list[EvidenceItem]]:
    """
    Returns:
      context_str, intent_weights, allowed_ids, structured (full graph용), selected_items (표시/청크용)
    """
    cfg = _CFG or {}
    lim = cfg.get("limits") or {}
    score_cfg = cfg.get("scoring") or {}
    mmr_cfg = cfg.get("mmr") or {}
    prior_map = cfg.get("intent_source_prior") or {}

    info = plan["info"] if plan else None
    requested_time = info["time"] if info else requested_time_seconds(question)
    types = info["marks"] if info else mark_types(question)
    if info:
        if answer_contract is not None:
            answer_contract.update(info["contract"])
        visits = tuple(info["numbers"])
        # A descriptive title can match a different slide elsewhere in the lecture.
        # Only an explicit slide number constrains a time-scoped search.
        if not visits and requested_time is None:
            visits = paired.resolve_title(session, stem, info["title_hint"])
        if visits and not (types or info["axis"] or (requested_time is not None and speech_scoped(question))):
            return _visit_sources(session, stem, question, visits, info, lim)
    focus = lecture_focus_mode(question)
    if focus and requested_time is None and not types and not requested_slide_numbers(question):
        # A learning takeaway doesn't require an explicit comparison among alternatives.
        if answer_contract is not None:
            answer_contract.update(lecture_focus=focus, choose_top_member=False)
        weights = {"lecture_focus": 1.0}
        graph, _ = run_overview_queries(session, stem, focus=True)
        limit = int(lim.get("mmr_pick_k", 18))
        structured = select_focus_sources(graph, focus, _entity_core_score, limit)
        items = _structured_to_items(structured)
        items.sort(key=lambda it: it.kind != "segment")
        items = items[:limit]
        accepted = {it.linked_node_id for it in items}
        for rank, item in enumerate(items, 1):
            item.row["final_evidence_rank"] = rank
            if item.kind == "segment":
                marks = item.row["occurrence_signals"]["ink_annotation_ids"]
                item.bundle_ids = [mid for mid in marks if mid in accepted]
            elif item.kind == "annotation":
                item.bundle_ids = [item.linked_node_id]
        context = build_sectioned_context(
            question, weights, items, int(lim.get("max_context_chars_per_item", 900))
        ) if items else ""
        return context, weights, _collect_ids(structured), structured, items

    if info:
        intent_weights, hints = info["intent"].copy(), info["hints"]
    else:
        intent_weights, hints = infer_intents_json(question, call_gemini_raw, answer_contract=answer_contract)
    lookup = None
    strict_time = requested_time is not None and speech_scoped(question)
    # With a playback time, search the observation descriptions and contemporaneous
    # speech together. A mark category describes the stored observation, not every
    # shape inside it (e.g. several traced shapes can be a single observation).
    if types and not strict_time and (requested_time is None or requested_slide_numbers(question)):
        terms = target_terms(question, types, extract_keywords_fn)
        marks, truncated = find_marks(session, stem, question, types, terms, current_slide_number, requested_time)
        lookup = _mark_metadata(marks, types, terms, truncated)
        if requested_slide_numbers(question) or (marks and _is_lecture_overview_query(question, intent_weights)):
            return _scoped_mark_evidence(session, stem, question, marks, lookup, intent_weights,
                                         int(lim.get('max_context_chars_per_item', 900)))
        if not marks:
            lookup = None
    if requested_time is not None:
        structured = run_temporal_window_queries(session, stem, requested_time, question=question,
                                                 speech_radius=SPEECH_RADIUS_SEC if strict_time else None)
        if strict_time:
            restrict_to_utterance(session, stem, structured, question, requested_time, types)
            if structured['_utterance_scope']['unresolved_quote']:
                return "", intent_weights, set(), structured, []
        referents = temporal_referents.find_referents(session, stem, requested_time, structured)
        temporal_referents.align_sources(structured, referents)
        items = _dedupe_evidence(_structured_to_items(structured))
        if not items:
            return "", intent_weights, set(), structured, []
        per_item_chars = int(lim.get('max_context_chars_per_item', 900))
        max_chars = int(lim.get('mmr_pick_k', 18)) * per_item_chars
        items = select_temporal_evidence(
            items, question, requested_time, structured.get('temporal_links', []), max_chars, per_item_chars,
        )
        temporal_referents.deliver_referents(structured, referents, items, _structured_to_items, max_chars, per_item_chars)
        if strict_time:
            accounted = {g.anchor["segment_id"] for g in referents}
            anchors = [it for it in items if it.linked_node_id==structured["_utterance_scope"]["segment_id"]
                       and it.linked_node_id not in accounted]
            _pair_referent_sources(session,stem,question,anchors,structured,items,int(lim.get("mmr_pick_k",18)))
        visible_ids = {item.linked_node_id for item in items if item.linked_node_id}
        if info and info["title_hint"]:
            active = [s["slide_id"] for s in structured.get("slides", [])
                      if s["slide_id"] in visible_ids and s["start_sec"] <= requested_time < s["end_sec"]]
            structured.setdefault("_retrieval_audit", {})["slides_at_time"] = active
        structured['temporal_links'] = [link for link in structured.get('temporal_links', [])
            if link.get('segment_id') in visible_ids and link.get('annotation_id') in visible_ids]
        context = build_sectioned_context(question, intent_weights, items, int(lim.get("max_context_chars_per_item", 900)))
        context += (f"\n시간 기준: {requested_time}초 전후 30초에 관측된 근거. "
                    "시각 일치는 의미 관계의 증명이 아니며, 관측된 표시만으로 강조 전체 순위를 단정하지 않는다.")
        if strict_time:
            context += (f"\n기준 발화 탐색 범위: 요청 시각 전후 {SPEECH_RADIUS_SEC}초. "
                        + SCOPE_NOTE + " 기준 발화: " + str(structured['_utterance_scope']['segment_id']))
        if structured.get("temporal_links"):
            label = ("기준 발화의 필기 관계(필기와 발화의 순서는 match_method로 구분)" if strict_time
                     else "시간 근거: new_during_speech는 발화 중 새 획 시작, ink_before_named_speech는 필기 뒤 이름을 말한 경우다. 단순 관측은 새 획이 아니다. 시간 일치는 지시 의미의 증명이 아니다.")
            context += "\n" + label + ":\n" + json.dumps(
                structured["temporal_links"], ensure_ascii=False)
        return context, intent_weights, _collect_ids(structured), structured, items
    visual_query = _is_visual_query(question)
    slide_importance_query = _is_slide_importance_query(question)
    terms = []
    if (answer_contract is not None and not lookup and not types and not visual_query
            and not slide_importance_query and current_slide_number is None):
        terms = topic_priority.topic_terms(question, extract_keywords_fn, answer_contract)
    topic_mode = answer_contract.get("priority_mode") if terms else None
    prioritize = _prioritized_content_query(question, topic_mode)
    lecture_overview_query = not terms and _is_lecture_overview_query(question, intent_weights)
    kws = list(info["keywords"]) if info else extract_keywords_fn(question)
    if terms:
        kws = [*terms, *kws]
    elif prioritize:
        kws.extend(['중요', '핵심', '기억', '정의'])
    for h in hints:
        if h not in kws:
            kws.append(h)
    # dedupe preserve order
    seen_k: set[str] = set()
    keywords: list[str] = []
    for x in kws:
        if x and x not in seen_k:
            seen_k.add(x)
            keywords.append(x)
    if lecture_overview_query:
        structured, _raw = run_overview_queries(session, stem)
        n_total = sum(len(v) for v in structured.values())
        if n_total == 0:
            return "", intent_weights, set(), structured, []
        allowed_ids = _collect_ids(structured)
        graph_items = _structured_to_items(structured)
        selected = _balanced_candidates(_select_lecture_overview_items(graph_items), int(lim.get('mmr_pick_k', 18)), keywords)
        if not selected:
            return "", intent_weights, allowed_ids, structured, []
        selected = _attach_linked_evidence(session, stem, question, selected, structured, int(lim.get('mmr_pick_k', 18)))
        context = build_sectioned_context(question, intent_weights, selected, int(lim.get("max_context_chars_per_item", 900)))
        return context, intent_weights, allowed_ids, structured, selected

    topic_pool = {}
    pool_options = {"topic_speech_pool": topic_pool} if terms else {}
    if plan:
        pool_options["stable"] = True
    structured, _raw = run_content_queries(session, stem, keywords, question=question, **pool_options) if keywords else ({}, [])
    # Independently recall a deictic utterance even when the spoken words do not
    # name the object. Let it compete in the ordinary semantic rerank.
    reviewed = reviewed_retrieval.search_anchors(session, stem, question, keywords) if not lookup else []
    if lookup:
        ordinary = {r['annotation_id'] for r in structured.get('annotations', [])}
        structured.setdefault('annotations', []).extend(r for r in marks if r['annotation_id'] not in ordinary)
        structured['_mark_lookup'] = lookup

    allowed_ids = _collect_ids(structured)
    graph_items = _structured_to_items(structured)

    cap = int(lim.get("graph_candidate_cap", 96))
    raw_graph_counts = {kind: sum(it.kind == kind for it in graph_items) for kind in {it.kind for it in graph_items}}
    graph_items = _balanced_candidates(graph_items, cap, keywords, question, priority_mode=topic_mode)
    if reviewed:
        existing = {r['segment_id'] for r in structured.get('segments', [])}
        structured.setdefault('segments', []).extend(r for r in reviewed if r['segment_id'] not in existing)
        allowed_ids.update(r['segment_id'] for r in reviewed)
        graph_items = _dedupe_evidence(graph_items + _structured_to_items({'segments': reviewed}))
    supplements = [] if lookup else _marked_speech_additions(
        session, stem, question, graph_items, structured.get('segments', []))
    if supplements:
        graph_items.extend(_structured_to_items({'segments': supplements}))
        existing = {r.get('segment_id') for r in structured.get('segments', [])}
        structured.setdefault('segments', []).extend(r for r in supplements if r['segment_id'] not in existing)
        allowed_ids.update(r['segment_id'] for r in supplements)
    if lookup:
        # Protect physical matches before either the graph cap or the embedding rank can discard them.
        graph_items = (_structured_to_items({'annotations': marks}) +
                       [it for it in graph_items if it.linked_node_id not in lookup['ids']])[:cap]
    structured['_retrieval_audit'] = {'keywords': keywords, 'graph_before_cap': raw_graph_counts,
        'reviewed_search_candidates': [{'id':r['segment_id'],'terms':r['reviewed_term_hits']} for r in reviewed],
        'recovered_marked_speech_ids': [r['segment_id'] for r in supplements],
        'graph_after_cap': {kind: sum(it.kind == kind for it in graph_items) for kind in {it.kind for it in graph_items}}}

    # Lance
    lance_mode = _lance_mode(cfg, comparison=plan is not None)
    if plan:
        structured["_retrieval_audit"]["lance_mode"] = lance_mode
    strict_l: list[EvidenceItem] = []
    soft_l: list[EvidenceItem] = []
    if lance_mode != "off":
        lance_root = query_paths.index("lancedb") or default_lance_root()
        top1 = int(lim.get("lance_pass1_top_k", 40))
        top2 = int(lim.get("lance_pass2_top_k", 24))
        min_strict = int(lim.get("min_strict_lance", 4))
        opts = {"query_vector": plan["vectors"][question]} if plan else {}
        strict_l, soft_l = _lance_two_pass(stem, question, lance_root, allowed_ids, top1, top2, min_strict, **opts)

    if lance_mode == "context":
        max_lance_ctx = int(lim.get("max_lance_in_context", 10))
        all_items = _dedupe_evidence(graph_items + strict_l + soft_l[:max_lance_ctx])
    else:
        all_items = graph_items
        if lance_mode == "bonus_only":
            max_support_hits = int(lim.get("max_lance_support_hits", 20))
            _apply_lance_support_bonus(all_items, (strict_l + soft_l)[:max_support_hits], cfg)

    if lookup:
        source_slides = {r['slide_number'] for r in marks}
        pinned = _structured_to_items({'annotations': marks})
        all_items = pinned + [it for it in all_items if it.linked_node_id not in lookup['ids'] and
                              (it.slide_number in source_slides or
                               source_slides.intersection((it.row or {}).get('slide_numbers') or []))]
    elif current_slide_number is not None and _is_current_visual_query(question):
        try:
            current_sn = int(current_slide_number)
        except (TypeError, ValueError):
            current_sn = None
        if current_sn is not None:
            current_items = [
                it for it in all_items
                if it.slide_number is not None and int(it.slide_number) == current_sn
            ]
            if current_items:
                all_items = current_items

    # Scoped searches must not expand into unrelated lecture content.
    search_concepts = (lance_mode == "context" and not lookup and not types
                       and not (info and (info.get("axis") or info.get("numbers")))
                       and not (current_slide_number is not None and _is_current_visual_query(question)))
    if not all_items and not search_concepts:
        return "", intent_weights, allowed_ids, structured, []

    # Vector hits carry text, not physical per-occurrence ink/acoustic properties.
    vector_speech = [it for it in all_items if it.kind.startswith('lance')
                     and str(it.linked_node_id or '').startswith('segment/')]
    if vector_speech:
        rows = [dict(it.row or {}, segment_id=it.linked_node_id) for it in vector_speech]
        enrich_segment_rows(session, stem, rows)
        for item, row in zip(vector_speech, rows):
            item.row = row

    # Embedding rerank + MMR
    client = get_embedding_client(DEFAULT_EMBEDDING_PROVIDER) if all_items or not plan else None
    model = DEFAULT_EMBEDDING_MODEL
    texts = [_semantic_text(it)[:8000] for it in all_items]
    def query_embedding(text):
        vector = plan["vectors"][text] if plan else embed_query(
            client, text, model=model, provider=DEFAULT_EMBEDDING_PROVIDER)
        return np.asarray(vector, dtype=np.float32)

    q_emb = query_embedding(question)
    vector_rows = []
    if search_concepts:
        vector_rows, concept_audit = concept_vectors.search(
            session, stem, lance_root, q_emb, model=model,
            limit=int(lim.get("concept_vector_top_k", 4)),
            min_cosine=float(lim.get("concept_vector_min_cosine", 0.25)))
        structured["_retrieval_audit"]["concept_vectors"] = concept_audit
    if not all_items and not vector_rows:
        return "", intent_weights, allowed_ids, structured, []

    doc_embs: list[np.ndarray] = []
    bs = 32
    for i in range(0, len(texts), bs):
        batch = texts[i : i + bs]
        vecs = embed_documents(client, batch, model=model, provider=DEFAULT_EMBEDDING_PROVIDER)
        doc_embs.extend([np.array(v, dtype=np.float32) for v in vecs])

    sim_to_q = np.array(
        [
            float(np.dot(q_emb, d) / ((np.linalg.norm(q_emb) + 1e-9) * (np.linalg.norm(d) + 1e-9)))
            for d in doc_embs
        ]
    )
    facets = paired.question_facets(question)
    facet_similarities = []
    if len(facets) > 1:
        for facet in facets:
            vector = query_embedding(facet)
            similarities = np.array([float(np.dot(vector, d) / ((np.linalg.norm(vector) + 1e-9) *
                                      (np.linalg.norm(d) + 1e-9))) for d in doc_embs])
            facet_similarities.append(similarities)
        sim_to_q = np.maximum(sim_to_q, 0.9 * np.max(facet_similarities, axis=0))
    else:
        facet_similarities = [sim_to_q]
    structured['_retrieval_audit']['query_facets'] = facets or [question]
    sim_all = _cosine_mat(doc_embs) if doc_embs else np.array([])

    sw = float(score_cfg.get("semantic_weight", 0.52))
    iw = float(score_cfg.get("intent_weight", 0.33))
    kw_w = float(score_cfg.get("keyword_weight", 0.15))
    current_visual_query = _is_current_visual_query(question)
    emphasis_overview_query = topic_mode == "emphasis" if topic_mode else _is_emphasis_overview_query(question)
    core_keyword_query = _is_core_keyword_query(question)
    example_query = _is_example_query(question, intent_weights)
    example_subject_terms = _example_subject_terms(question, keywords) if example_query else []
    max_slide_emphasis = max(
        [_row_float(it.row, "emphasis_total") for it in all_items if it.kind in {"slide_text", "slide_concept"}] or [0.0]
    )
    max_entity_weight = max(
        [_row_float(it.row, "final_weight") for it in all_items if it.kind == "graphrag_entity"] or [0.0]
    )
    max_rel_weight = max(
        [_row_float(it.row, "emphasis_edge_weight") for it in all_items if it.kind == "graphrag_relationship"] or [0.0]
    )
    max_entity_core = max(
        [_entity_core_score(it.row) for it in all_items if it.kind == "graphrag_entity"] or [0.0]
    )

    combined = np.zeros(len(all_items))
    for i, it in enumerate(all_items):
        ip = _intent_prior_for_kind(
            "lance" if it.kind.startswith("lance") else it.kind,
            intent_weights,
            prior_map,
        )
        if it.kind == "lance_soft":
            ip *= 0.72
        kw = _kw_score(_semantic_text(it), keywords)
        semantic_component = sw * float(sim_to_q[i])
        intent_component = iw * ip
        keyword_component = kw_w * kw
        bonus_total = 0.0
        breakdown = {
            "semantic": semantic_component,
            "intent_prior": intent_component,
            "keyword": keyword_component,
            "bonus": 0.0,
        }
        combined[i] = semantic_component + intent_component + keyword_component
        if slide_importance_query and it.kind in {"slide_text", "slide_concept"} and max_slide_emphasis > 0:
            bonus = 0.45 * (_row_float(it.row, "emphasis_total") / max_slide_emphasis)
            combined[i] += bonus
            bonus_total += bonus
        if visual_query:
            if it.kind == "visual_asset":
                bonus_total += 0.08 * max(0.0, float(sim_to_q[i]))
            if current_visual_query and current_slide_number is not None and it.slide_number == current_slide_number:
                combined[i] += 0.60
                bonus_total += 0.60
        if emphasis_overview_query:
            if it.kind in {"slide_text", "slide_concept"} and max_slide_emphasis > 0:
                bonus = 0.30 * (_row_float(it.row, "emphasis_total") / max_slide_emphasis)
                combined[i] += bonus
                bonus_total += bonus
            elif it.kind == "graphrag_entity" and max_entity_weight > 0:
                bonus = 0.35 * (_row_float(it.row, "final_weight") / max_entity_weight)
                combined[i] += bonus
                bonus_total += bonus
            elif it.kind == "graphrag_relationship" and max_rel_weight > 0:
                bonus = 0.25 * (_row_float(it.row, "emphasis_edge_weight") / max_rel_weight)
                combined[i] += bonus
                bonus_total += bonus
        if core_keyword_query:
            if it.kind == "graphrag_entity" and max_entity_core > 0:
                bonus = 0.55 * (_entity_core_score(it.row) / max_entity_core)
                combined[i] += bonus
                bonus_total += bonus
            elif it.kind == "graphrag_relationship" and max_rel_weight > 0:
                bonus = 0.20 * (_row_float(it.row, "emphasis_edge_weight") / max_rel_weight)
                combined[i] += bonus
                bonus_total += bonus
            elif it.kind in {"slide_text", "slide_concept"} and max_slide_emphasis > 0:
                bonus = 0.15 * (_row_float(it.row, "emphasis_total") / max_slide_emphasis)
                combined[i] += bonus
                bonus_total += bonus
        if example_query:
            directness = _example_directness_score(it, example_subject_terms)
            if directness > 0:
                if it.kind in {"visual_asset", "slide_text", "slide_concept"}:
                    bonus = 0.45 * directness
                elif it.kind in {"graphrag_entity", "graphrag_relationship"}:
                    bonus = 0.35 * directness
                else:
                    bonus = 0.18 * directness
                combined[i] += bonus
                bonus_total += bonus
                breakdown["example_directness"] = directness
        if _is_annotation_item(it) and any(term in question for term in ('강조', '밑줄', '동그라미', '필기', '표시', '짚')):
            local_score = max(0.0, _row_float(it.row, 'score'))
            local_bonus = float(score_cfg.get('emphasis_weight', 0.08)) * local_score / (1.0 + local_score)
            bonus_total += local_bonus
            breakdown['occurrence_emphasis'] = local_bonus
        if prioritize and float(sim_to_q[i]) >= 0.35:
            importance_bonus = 0.18 * _local_importance(it)
            bonus_total += importance_bonus
            breakdown['explicit_local_importance'] = importance_bonus
        if lance_mode == "bonus_only" and it.lance_support_bonus > 0:
            combined[i] += it.lance_support_bonus
            bonus_total += it.lance_support_bonus
            breakdown["lance_support"] = it.lance_support_bonus
            breakdown["lance_support_hits"] = it.lance_support_hits
            breakdown["lance_support_reasons"] = it.lance_support_reasons or []
        else:
            breakdown["lance_support"] = 0.0
        # Bounded boosts cannot turn unrelated highlighted material into a top answer.
        raw_bonus = bonus_total
        bonus_total = min(float(score_cfg.get('max_bonus', 0.25)), max(0.0, bonus_total))
        if float(sim_to_q[i]) < 0.25 and kw == 0:
            bonus_total = 0.0
        combined[i] = semantic_component + intent_component + keyword_component + bonus_total
        breakdown["bonus_before_cap"] = raw_bonus
        breakdown["bonus"] = bonus_total
        breakdown["total"] = float(combined[i])
        breakdown["raw_semantic"] = float(sim_to_q[i])
        breakdown["raw_intent_prior"] = float(ip)
        breakdown["raw_keyword"] = float(kw)
        it.retrieval_score = float(combined[i])
        it.score_breakdown = breakdown

    order = (sorted(range(len(all_items)), key=lambda i: (-combined[i], all_items[i].uid))
             if plan else list(np.argsort(-combined)))
    mmr_k = int(lim.get("mmr_pick_k", 18))
    ex_w = intent_weights.get("example", 0.0) + intent_weights.get("definition", 0.0)
    lambda_mmr = float(mmr_cfg.get("lambda_example_heavy", 0.62)) if ex_w > 0.45 else float(mmr_cfg.get("lambda_default", 0.78))
    relevance = np.clip(combined / max(sw + iw + kw_w + float(score_cfg.get('max_bonus', 0.25)), 1e-9), 0, 1)
    primary_order = [i for i in order if not _is_annotation_item(all_items[i])]
    primary_idx = _select_primary_sources(all_items, order, relevance, sim_all, facet_similarities,
                                          min(12, mmr_k, len(primary_order)), lambda_mmr)
    primary_before = list(primary_idx)
    primary_idx, repeat_changes = _prefer_speech_occurrences(
        primary_idx, all_items, question, relevance, facet_similarities)
    primary_idx, retained_definitions = _retain_definition_evidence(
        primary_idx, all_items, question, relevance, mmr_k)
    occurrence_rows = _speech_occurrence_rows(all_items)
    primary_count = len(primary_idx)
    primary_idx = unique_repeat_indices(primary_idx, occurrence_rows, question)
    # Reclaim duplicate slots, while retaining every previously selected distinct source.
    for i in primary_order:
        if len(primary_idx) >= primary_count:
            break
        if i in primary_idx or len(unique_repeat_indices(primary_idx + [i], occurrence_rows, question)) == len(primary_idx):
            continue
        if _source_family(all_items[i]) == 'visual' and (
            sum(_source_family(all_items[j]) == 'visual' for j in primary_idx) >= 3 or
            sum(_source_family(all_items[j]) == 'visual' and all_items[j].slide_number == all_items[i].slide_number
                for j in primary_idx) >= 2):
            continue
        primary_idx.append(i)
    requested_annotations = []
    if lookup:
        by_id = {it.linked_node_id:i for i,it in enumerate(all_items)}
        requested_annotations = [by_id[key] for key in lookup['ids'] if key in by_id]
    elif any(term in question for term in ('강조', '밑줄', '동그라미', '필기', '표시', '짚')):
        requested_annotations = [i for i in order if _is_annotation_item(all_items[i]) and
            (sim_to_q[i] >= 0.25 or _kw_score(all_items[i].text, keywords) > 0)][:2]
    pair = ()
    priority_intent = bool(terms or (answer_contract or {}).get('choose_top_member'))
    if (not lookup and not visual_query and current_slide_number is None
            and (priority_intent or prioritize) and any(it.kind == 'annotation' for it in all_items)):
        bounds = {r["id"]: (r["start"],r["end"]) for r in session.run(
            "MATCH (s:Scene {stem:$stem}) WHERE s.start_sec IS NOT NULL AND s.end_sec IS NOT NULL "
            "RETURN s.id AS id, s.start_sec AS start, s.end_sec AS end", stem=stem)}
        pair = _repeated_mark_pair(all_items, question, bounds, priority_intent=priority_intent)
    # Use spare supplemental slots only; do not evict an existing primary answer.
    if pair and len(set(primary_idx + requested_annotations + list(pair))) <= mmr_k:
        primary_idx = list(dict.fromkeys([*pair, *primary_idx]))
    else:
        pair = ()
    protected = (requested_annotations + primary_idx if lookup else primary_idx + requested_annotations)[:mmr_k]
    picked_idx = unique_repeat_indices(
        protected + [i for i in _mmr(order, relevance, sim_all, len(order), lambda_mmr) if i not in protected],
        occurrence_rows, question)[:mmr_k]
    picked_idx, remaining_changes = _prefer_speech_occurrences(
        picked_idx, all_items, question, relevance, facet_similarities)
    structured['_retrieval_audit']['primary_ids_before_occurrence_preference'] = [
        all_items[i].linked_node_id or all_items[i].uid for i in primary_before]
    structured['_retrieval_audit']['occurrence_preference'] = repeat_changes + remaining_changes
    structured['_retrieval_audit']['retained_definition_ids'] = retained_definitions
    structured['_retrieval_audit']['protected_base_ids'] = [all_items[i].linked_node_id or all_items[i].uid for i in primary_idx]
    structured['_retrieval_audit']['requested_annotation_ids'] = [all_items[i].linked_node_id for i in requested_annotations]
    structured['_retrieval_audit']['candidate_ranking'] = [
        {'id': all_items[i].linked_node_id or all_items[i].uid, 'kind': all_items[i].kind,
         'score': float(combined[i]), 'breakdown': all_items[i].score_breakdown} for i in order]
    selected = [all_items[i] for i in picked_idx]
    if visual_query and not lookup:
        visual_items = [it for it in all_items if it.kind == "visual_asset"]
        visual_items.sort(key=lambda it: it.retrieval_score if it.retrieval_score is not None else 0.0, reverse=True)
        if _is_visual_list_query(question) and visual_items:
            selected = visual_items[: min(8, len(visual_items))]
            structured['_retrieval_audit']['protected_base_ids'] = [
                item.linked_node_id or item.uid for item in selected]
        elif visual_items and not any(it.kind == "visual_asset" for it in selected):
            selected.insert(0, visual_items[0])
    selected_uids = {it.uid for it in selected}
    if not any(_is_media_evidence(it) for it in selected):
        for i in order:
            candidate = all_items[i]
            if _is_media_evidence(candidate) and candidate.uid not in selected_uids:
                selected.append(candidate)
                break

    max_c = int(lim.get("max_context_chars_per_item", 900))
    selected = _dedupe_evidence(selected)
    if (not lookup and not visual_query and not occurrence_locked(question)
            and not current_slide_number and not slide_importance_query
            and not emphasis_overview_query and not core_keyword_query):
        selected = _lead_with_direct_speech(question, selected, structured,
                                            paired.stable_selector(plan, stem, call_gemini_raw), mmr_k)
    selected = _attach_linked_evidence(session, stem, question, selected, structured, mmr_k,
                                       priority_mode=topic_mode)
    selected = _final_occurrence_order(session, stem, question, selected, structured)
    if pair:
        pair_ids = [all_items[i].linked_node_id for i in pair]
        by_id = {it.linked_node_id: it for it in selected}
        if all(k in by_id for k in pair_ids):
            members = [by_id[k] for k in pair_ids]
            for it in members:
                it.row = dict(it.row or {}, repeated_mark_support=True)
            keep_lead = (selected[0].row or {}).get('direct_answer_quote') and selected[0].linked_node_id not in pair_ids
            lead = selected[:1] if keep_lead else []
            selected = lead + members + [it for it in selected[len(lead):] if it.linked_node_id not in pair_ids]
            for rank,it in enumerate(selected,1):
                it.row = dict(it.row or {}, final_evidence_rank=rank)
            structured['_retrieval_audit']['repeated_mark_pair'] = pair_ids
    if terms:
        # The same primary speech budget applies even without a slide or any ink.
        pages = topic_priority.topic_slides(structured.get("slides", []), terms, question)
        for row in structured.get("segments", []):
            topic_pool[row.get("segment_id")] = row
        speech = topic_priority.topic_speech(topic_pool.values(), terms, pages)
        passage = topic_priority.topic_passage(session, stem, pages)
        support = {"slides": pages, "segments": speech}
        if passage:
            support["segments"].extend(passage["speech"])
            support["annotations"] = passage["marks"]
        for key, field in (("segments", "segment_id"), ("annotations", "annotation_id")):
            present = {r[field] for r in structured.get(key, [])}
            for row in support.get(key, []):
                if row[field] not in present:
                    structured.setdefault(key, []).append(row)
                    present.add(row[field])
        supplements = _structured_to_items(support)
        primary_ids = {it.linked_node_id for it in selected}
        selected.extend(it for it in supplements if it.linked_node_id not in primary_ids)
        priority = {"mode": answer_contract.get("priority_mode", "key_point"),
                    "terms": terms, "ids": [it.linked_node_id for it in supplements],
                    "links": passage["links"] if passage else []}
        structured["_retrieval_audit"]["topic_priority"] = priority
        allowed_ids.update(_collect_ids(support))
    if vector_rows:
        _append_vector_concepts(selected, structured, vector_rows)
        allowed_ids.update(row["graphrag_entity_id"] for row in vector_rows)
    unit_root = os.getenv("GRAPHLEC_L4_CONTEXT_ROOT")
    if (unit_root and plan and stem.endswith("-L4") and search_concepts and
            requested_time is None and not current_slide_number and not info.get("current_scene")):
        extra, report = _l4_document_supplement(
            Path(unit_root), stem, question, q_emb, keywords, model, take=4,
            pool_size=int(lim.get("max_lance_in_context", 10)),
            semantic_weight=sw, keyword_weight=kw_w, diversity=lambda_mmr)
        existing = {_evidence_key(item) for item in selected}
        for item in extra:
            if _evidence_key(item) not in existing:
                item.row = {"final_evidence_rank": len(selected) + 1}
                selected.append(item)
                existing.add(_evidence_key(item))
                allowed_ids.add(item.linked_node_id)
        structured["_retrieval_audit"]["document_supplement"] = report
    structured['_retrieval_audit']['selected_ids'] = [it.linked_node_id or it.uid for it in selected]
    context = build_sectioned_context(question, intent_weights, selected, max_c)
    if lookup:
        context += '\n' + lookup['note']
    return context, intent_weights, allowed_ids, structured, selected
