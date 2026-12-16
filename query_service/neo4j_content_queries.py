"""고정 Cypher 템플릿으로 내용형 Neo4j 조회 (키워드 + stem)."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from .occurrence_ranking import (SEGMENT_INK_QUERY, SEGMENT_NEIGHBOR_QUERY, occurrence_signals,
                                 prefer_repeated_indices, resolved_references, definition_candidates)

def _run_cypher_dicts(session, cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    result = session.run(cypher, **params)
    return [dict(record) for record in result]


def _load_neo4j_limits() -> dict[str, int]:
    p = Path(__file__).resolve().parent / "intent_config.json"
    if p.is_file():
        with open(p, encoding="utf-8") as f:
            cfg = json.load(f)
        neo = cfg.get("neo4j_limits") or {}
        return {
            "seg_per_kw": int(neo.get("seg_per_kw", 22)),
            "slide_per_kw": int(neo.get("slide_per_kw", 10)),
            "sub_per_kw": int(neo.get("sub_per_kw", 28)),
            "graphrag_entity_per_kw": int(neo.get("graphrag_entity_per_kw", 12)),
            "graphrag_rel_per_kw": int(neo.get("graphrag_rel_per_kw", 12)),
        }
    return {
        "seg_per_kw": 22,
        "slide_per_kw": 10,
        "sub_per_kw": 28,
        "graphrag_entity_per_kw": 12,
        "graphrag_rel_per_kw": 12,
    }


_NEO_LIM = _load_neo4j_limits()
SEG_LIM = int(os.getenv("GRAPHLEC_CONTENT_SEG_LIMIT", str(_NEO_LIM["seg_per_kw"])))
SEG_POOL_LIM = max(SEG_LIM, 256)
SLIDE_LIM = int(os.getenv("GRAPHLEC_CONTENT_SLIDE_LIMIT", str(_NEO_LIM["slide_per_kw"])))
SUB_LIM = int(os.getenv("GRAPHLEC_CONTENT_SUB_LIMIT", str(_NEO_LIM["sub_per_kw"])))
GR_ENTITY_LIM = int(os.getenv("GRAPHLEC_GRAPHRAG_ENTITY_LIMIT", str(_NEO_LIM["graphrag_entity_per_kw"])))
GR_REL_LIM = int(os.getenv("GRAPHLEC_GRAPHRAG_REL_LIMIT", str(_NEO_LIM["graphrag_rel_per_kw"])))


_ANNOTATION_RETURN_FIELDS = """
    ann.id AS annotation_id, ann.type AS annotation_type,
    ann.target_content AS target_content, ann.handwritten_content AS handwritten_content,
    ann.speech_interpretation AS speech_interpretation, ann.speech_alignment AS speech_alignment,
    ann.timestamp_sec AS timestamp_sec, ann.score AS score, ann.confidence AS confidence,
    ann.annotation_id AS source_annotation_id,
    ann.evidence_event_id AS evidence_event_id, ann.evidence_identity_basis AS evidence_identity_basis,
    ann.bbox AS bbox, ann.annotation_bbox AS annotation_bbox, ann.target_bbox AS target_bbox,
    properties(ann).ink_outline_shape AS ink_outline_shape,
    ann.record_ids AS record_ids, ann.pixel_records AS pixel_records, ann.track_ids AS track_ids,
    ann.first_seen_timestamp_sec AS first_seen_timestamp_sec,
    ann.source_snapshot_path AS source_snapshot_path,
    ann.source_snapshot_timestamp_sec AS source_snapshot_timestamp_sec,
    ann.source_annot_index AS source_annot_index,
    ann.source_event_timestamp_sec AS source_event_timestamp_sec,
    ann.source_annotation_path AS source_annotation_path,
    ann.timing_basis AS timing_basis, ann.transcript_source AS transcript_source,
    ann.writing_observation_range_sec AS writing_observation_range_sec,
    ann.score_contribution AS score_contribution, ann.evidence_event_score AS evidence_event_score,
    ann.evidence_event_observation_count AS evidence_event_observation_count,
    ann.evidence_scoring_method AS evidence_scoring_method,
    scene.id AS scene_id, scene.slide_number AS slide_number
"""


def _relevance_score(text: str, keywords: list[str]) -> int:
    t = text.lower()
    return sum(1 for kw in keywords if kw.lower() in t)


def _requested_visual_types(keywords: list[str]) -> set[str]:
    joined = " ".join(str(k or "").lower() for k in keywords)
    types: set[str] = set()
    table_requested = (
        any(k in joined for k in ("비교표", "도표", "테이블", "table"))
        or any(str(k or "").strip().lower() == "표" for k in keywords)
    )
    if table_requested:
        types.add("table")
    if any(k in joined for k in ("다이어그램", "구조도", "화살표", "양방향", "diagram", "arrow")):
        types.add("diagram")
    if any(k in joined for k in ("차트", "그래프", "chart", "graph")):
        types.add("chart")
    if any(k in joined for k in ("그림", "이미지", "figure", "image")):
        types.update({"diagram", "figure", "image"})
    if any(k in joined for k in ("목록", "리스트", "list")):
        types.add("list")
    return types


_ENTITY_DETAILS = """
    OPTIONAL MATCH (ge)-[:GRAPHRAG_APPEARS_IN]->(slide:Slide {stem: $stem})
    WITH ge, hits, collect(DISTINCT slide.slide_number) AS slide_numbers, collect(DISTINCT slide.id) AS slide_ids
    OPTIONAL MATCH (ge)-[:GRAPHRAG_APPEARS_IN_SCENE]->(scene:Scene {stem: $stem})
    OPTIONAL MATCH (scene)-[:USES_SLIDE]->(observed:Slide {stem: $stem})
    RETURN coalesce(ge.id, '') AS graphrag_entity_id,
           ge.title AS graphrag_title,
           ge.type AS graphrag_type,
           ge.description AS graphrag_description,
           ge.degree AS degree,
           ge.frequency AS frequency,
           ge.emphasis_boost_local AS emphasis_boost_local,
           ge.final_weight AS final_weight,
           ge.emphasis_sources AS emphasis_sources,
           ge.emphasis_matched_keywords AS emphasis_matched_keywords,
           ge.emphasis_visual_keywords AS emphasis_visual_keywords,
           [] AS concept_ids,
           [] AS concept_names,
           slide_numbers, slide_ids,
           collect(DISTINCT coalesce(scene.id, '')) AS scene_ids,
           collect(DISTINCT scene { .id, .start_sec, .end_sec, slide_number: observed.slide_number }) AS slide_occurrences,
           size(hits) AS relevance
"""


def vector_entity_rows(session, stem: str, raw_ids: list[str]) -> dict[str, dict]:
    """Resolve raw GraphRAG vector IDs to this lecture's (possibly merged) Neo4j nodes."""
    if not raw_ids:
        return {}
    mapping = {raw: f"graphrag/entity/{raw}" for raw in raw_ids}
    # The importer stores all aliases on the surviving entity, as a JSON array.
    for row in session.run("""
        MATCH (ge:GraphRAGEntity {stem: $stem})
        WHERE ge.merged_entity_count > 1
        RETURN ge.id AS id, ge.graphrag_ids AS aliases
    """, stem=stem):
        aliases = row["aliases"] or []
        if isinstance(aliases, str):
            aliases = json.loads(aliases)
        for raw in aliases:
            if raw in mapping:
                mapping[raw] = row["id"]
    rows = _run_cypher_dicts(session, """
        MATCH (ge:GraphRAGEntity {stem: $stem})
        WHERE ge.id IN $ids
        WITH ge, [] AS hits
    """ + _ENTITY_DETAILS, {"stem": stem, "ids": sorted(set(mapping.values()))})
    by_id = {row["graphrag_entity_id"]: row for row in rows}
    return {raw: by_id[node] for raw, node in mapping.items() if node in by_id}


def run_content_queries(
    session, stem: str, keywords: list[str], question: str = '', *, topic_speech_pool=None, stable=False,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_all: list[dict[str, Any]] = []
    seen_segs: set[tuple[Any, Any]] = set()
    seen_slides: set[Any] = set()
    seen_visual_assets: set[Any] = set()
    seen_gr_entities: set[Any] = set()
    seen_gr_rels: set[tuple[Any, Any, Any]] = set()
    seen_annotations: set[str] = set()
    requested_visual_types = _requested_visual_types(keywords)

    q_slide_text = f"""
    MATCH (slide:Slide {{stem: $stem}})
    WITH slide,
         toLower(coalesce(slide.title,'')) AS title_text,
         toLower(coalesce(slide.t1_structure,'') + ' ' + coalesce(slide.visual_asset_text,'') + ' ' + coalesce(slide.slide_type,'')) AS visual_text
    WITH slide, title_text, visual_text,
         CASE
           WHEN visual_text CONTAINS '표' OR visual_text CONTAINS '비교표' OR visual_text CONTAINS 'table' THEN ' 표 도표 비교표 table'
           ELSE ''
         END +
         CASE
           WHEN visual_text CONTAINS '다이어그램' OR visual_text CONTAINS '구조도' OR visual_text CONTAINS 'diagram' THEN ' 다이어그램 구조도 diagram'
           ELSE ''
         END +
         CASE
           WHEN visual_text CONTAINS '차트' OR visual_text CONTAINS '그래프' OR visual_text CONTAINS 'chart' THEN ' 차트 그래프 chart graph'
           ELSE ''
         END +
         CASE
           WHEN visual_text <> '' THEN ' 시각자료 visual'
           ELSE ''
         END AS visual_alias
    WITH slide, title_text,
         toLower(
        coalesce(slide.title,'') + ' ' +
        coalesce(slide.slide_text,'') + ' ' +
        coalesce(slide.t1_structure,'') + ' ' +
        coalesce(slide.visual_asset_text,'') + ' ' +
        coalesce(slide.slide_type,'') + ' ' +
        coalesce(slide.emphasis_keywords_text,'') + ' ' +
        visual_alias + ' ' +
        (CASE WHEN coalesce(slide.emphasis_total, 0) > 0 OR coalesce(slide.emphasis_keywords_text, '') <> ''
              THEN '강조 emphasized highlight 핵심 중요' ELSE '' END)
    ) AS haystack
    WITH slide, haystack, title_text,
         replace(haystack, ' ', '') AS compact_haystack,
         replace(title_text, ' ', '') AS compact_title
    WITH slide, haystack,
         [k IN $keywords
          WHERE haystack CONTAINS toLower(k)
             OR compact_haystack CONTAINS replace(toLower(k), ' ', '')] AS hits,
         [k IN $keywords
          WHERE title_text CONTAINS toLower(k)
             OR compact_title CONTAINS replace(toLower(k), ' ', '')] AS title_hits,
         compact_haystack
    WHERE haystack CONTAINS toLower($kw)
       OR compact_haystack CONTAINS replace(toLower($kw), ' ', '')
    OPTIONAL MATCH (scene:Scene {{stem: $stem}})-[:USES_SLIDE]->(slide)
    RETURN slide.slide_number AS slide_number, coalesce(slide.id,'') AS slide_id,
           slide.title AS title, slide.slide_text AS slide_text,
           slide.t1_structure AS t1_structure,
           slide.visual_asset_text AS visual_asset_text,
           slide.slide_type AS slide_type,
           min(scene.start_sec) AS start_sec, max(scene.end_sec) AS end_sec,
           coalesce(slide.emphasis_total, 0) AS emphasis_total,
           coalesce(slide.annotation_emphasis_total, 0) AS annotation_emphasis_total,
           coalesce(slide.annotation_event_count, 0) AS annotation_event_count,
           size(hits) AS relevance,
           size(title_hits) AS title_relevance
    ORDER BY title_relevance DESC, relevance DESC, emphasis_total DESC, slide.slide_number LIMIT {SLIDE_LIM}
    """
    q_visual_asset = f"""
    MATCH (slide:Slide {{stem: $stem}})-[:HAS_VISUAL_ASSET]->(asset:VisualAsset)
    WITH slide, asset,
         CASE
           WHEN coalesce(asset.asset_type, '') = 'table' THEN ' 표 도표 비교표 table'
           WHEN coalesce(asset.asset_type, '') = 'diagram' THEN ' 다이어그램 구조도 화살표 양방향 arrow diagram'
           WHEN coalesce(asset.asset_type, '') = 'chart' THEN ' 차트 그래프 chart graph'
           WHEN coalesce(asset.asset_type, '') IN ['figure', 'image'] THEN ' 그림 이미지 figure image'
           WHEN coalesce(asset.asset_type, '') = 'list' THEN ' 목록 리스트 list'
           ELSE ''
         END AS type_alias
    WITH slide, asset, toLower(
        coalesce(slide.title,'') + ' ' +
        coalesce(slide.slide_text,'') + ' ' +
        coalesce(asset.title,'') + ' ' +
        coalesce(asset.asset_type,'') + ' ' +
        coalesce(asset.description,'') + ' ' +
        coalesce(properties(asset).raw_text,'') + ' ' +
        coalesce(properties(asset).visual_elements_text,'') + ' ' +
        coalesce(properties(asset).visual_relations_text,'') + ' ' +
        coalesce(properties(asset).layout_text,'') + ' ' +
        type_alias + ' ' +
        '시각자료 visual'
    ) AS haystack
    WITH slide, asset, haystack, replace(haystack, ' ', '') AS compact_haystack
    WITH slide, asset, haystack,
         [k IN $keywords
          WHERE haystack CONTAINS toLower(k)
             OR compact_haystack CONTAINS replace(toLower(k), ' ', '')] AS hits,
         compact_haystack
    WHERE haystack CONTAINS toLower($kw)
       OR compact_haystack CONTAINS replace(toLower($kw), ' ', '')
    OPTIONAL MATCH (scene:Scene {{stem: $stem}})-[:USES_SLIDE]->(slide)
    RETURN coalesce(asset.id, '') AS visual_asset_id,
           asset.asset_type AS asset_type,
           asset.description AS description,
           properties(asset).raw_text AS raw_text,
           properties(asset).visual_elements_text AS visual_elements_text,
           properties(asset).visual_relations_text AS visual_relations_text,
           properties(asset).layout_text AS layout_text,
           asset.title AS title,
           slide.slide_number AS slide_number,
           coalesce(slide.id,'') AS slide_id,
           min(scene.start_sec) AS start_sec,
           max(scene.end_sec) AS end_sec,
           size(hits) AS relevance
    ORDER BY relevance DESC, slide.slide_number{", visual_asset_id" if stable else ""} LIMIT {SLIDE_LIM}
    """
    q_seg_text = f"""
    MATCH (scene:Scene {{stem: $stem}})-[:USES_SLIDE]->(slide:Slide {{stem: $stem}})
    MATCH (scene)-[:HAS_CONTEXT]->(ctx:Context {{stem: $stem}})-[:HAS_SEGMENT]->(seg:Segment {{stem: $stem}})
    WITH slide, scene, ctx, seg,
         toLower(coalesce(seg.text,'')) AS direct_text,
         toLower(coalesce(ctx.text,'') + ' ' + coalesce(seg.text,'')) AS haystack
    WITH slide, scene, ctx, seg, direct_text, haystack, replace(haystack, ' ', '') AS compact_haystack
    WITH slide, scene, ctx, seg, haystack,
         size([k IN $keywords WHERE replace(direct_text, ' ', '') CONTAINS replace(toLower(k), ' ', '')]) AS direct_relevance,
         [k IN $keywords
          WHERE haystack CONTAINS toLower(k)
             OR compact_haystack CONTAINS replace(toLower(k), ' ', '')] AS hits,
         compact_haystack
    WHERE haystack CONTAINS toLower($kw)
       OR compact_haystack CONTAINS replace(toLower($kw), ' ', '')
    CALL {{
        WITH ctx, seg
        MATCH (ctx)-[:HAS_SEGMENT]->(near:Segment {{stem:$stem}})
        WHERE near.start <= seg.end + 15 AND near.end >= seg.start - 15
        WITH near, seg ORDER BY abs(near.start - seg.start), near.id LIMIT 3
        RETURN collect(near.text) AS nearby_speech
    }}
    {SEGMENT_INK_QUERY}
    {SEGMENT_NEIGHBOR_QUERY}
    RETURN coalesce(seg.text,'') AS segment_text, seg.start AS start, seg.end AS end,
           seg.deictic_target AS deictic_target, seg.deictic_screen AS deictic_screen,
           slide.slide_number AS slide_number,
           coalesce(slide.id,'') AS slide_id, coalesce(seg.id,'') AS segment_id,
           coalesce(scene.id,'') AS scene_id, coalesce(ctx.id,'') AS context_id,
           scene.start_sec AS scene_start_sec, scene.end_sec AS scene_end_sec,
           coalesce(slide.emphasis_total, 0) AS slide_emphasis_total,
           coalesce(scene.emphasis_total, 0) AS scene_emphasis_total,
           direct_relevance, nearby_speech, seg.audio_emphasis AS audio_emphasis, ink_annotations, neighbor_segments,
           size(hits) AS relevance
    ORDER BY direct_relevance DESC, relevance DESC, seg.start{", segment_id, scene_id" if stable else ""} LIMIT {SEG_POOL_LIM}
    """
    q_graphrag_entity = f"""
    MATCH (ge:GraphRAGEntity {{stem: $stem}})
    WITH ge, toLower(
        coalesce(ge.title, '') + ' ' +
        coalesce(ge.description, '') + ' ' +
        coalesce(ge.type, '') + ' ' +
        reduce(s = '', x IN coalesce(ge.emphasis_matched_keywords, []) | s + ' ' + x) + ' ' +
        reduce(s = '', x IN coalesce(ge.emphasis_visual_keywords, []) | s + ' ' + x) + ' ' +
        reduce(s = '', x IN coalesce(ge.emphasis_sources, []) | s + ' ' + x) + ' ' +
        (CASE WHEN coalesce(ge.emphasis_boost_local, 0) > 0
              THEN '강조 emphasized highlight 핵심 중요' ELSE '' END)
    ) AS haystack
    WITH ge, haystack, replace(haystack, ' ', '') AS compact_haystack
    WITH ge, haystack,
         [k IN $keywords
          WHERE haystack CONTAINS toLower(k)
             OR compact_haystack CONTAINS replace(toLower(k), ' ', '')] AS hits,
         compact_haystack
    WHERE haystack CONTAINS toLower($kw)
       OR compact_haystack CONTAINS replace(toLower($kw), ' ', '')
    {_ENTITY_DETAILS}
    ORDER BY relevance DESC, coalesce(ge.final_weight, ge.degree, 0) DESC, coalesce(ge.frequency, 0) DESC
             {", graphrag_entity_id" if stable else ""}
    LIMIT {GR_ENTITY_LIM}
    """
    q_graphrag_rel = f"""
    MATCH (src:GraphRAGEntity {{stem: $stem}})-[r:GRAPHRAG_RELATES_TO]->(tgt:GraphRAGEntity {{stem: $stem}})
    WITH src, r, tgt, toLower(
        coalesce(src.title, '') + ' ' +
        coalesce(tgt.title, '') + ' ' +
        coalesce(r.description, '') + ' ' +
        reduce(s = '', x IN coalesce(src.emphasis_matched_keywords, []) | s + ' ' + x) + ' ' +
        reduce(s = '', x IN coalesce(tgt.emphasis_matched_keywords, []) | s + ' ' + x) + ' ' +
        reduce(s = '', x IN coalesce(src.emphasis_visual_keywords, []) | s + ' ' + x) + ' ' +
        reduce(s = '', x IN coalesce(tgt.emphasis_visual_keywords, []) | s + ' ' + x) + ' ' +
        (CASE WHEN coalesce(r.emphasis_edge_weight, 0) > coalesce(r.weight, 0)
              THEN '강조 emphasized highlight 핵심 중요' ELSE '' END)
    ) AS haystack
    WITH src, r, tgt, haystack, replace(haystack, ' ', '') AS compact_haystack
    WITH src, r, tgt, haystack,
         [k IN $keywords
          WHERE haystack CONTAINS toLower(k)
             OR compact_haystack CONTAINS replace(toLower(k), ' ', '')] AS hits,
         compact_haystack
    WHERE haystack CONTAINS toLower($kw)
       OR compact_haystack CONTAINS replace(toLower($kw), ' ', '')
    RETURN coalesce(src.id, '') AS src_id,
           src.title AS src_title,
           coalesce(tgt.id, '') AS tgt_id,
           tgt.title AS tgt_title,
           r.description AS rel_description,
           r.weight AS weight,
           r.emphasis_edge_weight AS emphasis_edge_weight,
           r.combined_degree AS combined_degree,
           [] AS src_concept_ids,
           [] AS tgt_concept_ids,
           size(hits) AS relevance
    ORDER BY relevance DESC, coalesce(r.emphasis_edge_weight, r.weight, 0) DESC, coalesce(r.combined_degree, 0) DESC
             {", src_id, tgt_id, rel_description" if stable else ""}
    LIMIT {GR_REL_LIM}
    """

    q_annotation = """
    MATCH (scene:Scene {stem: $stem})-[:HAS_ANNOTATION]->(ann:AnnotationEmphasis {stem: $stem})
    WITH scene, ann, toLower(coalesce(ann.target_content, '') + ' ' +
         coalesce(ann.handwritten_content, '') + ' ' + coalesce(ann.speech_interpretation, '') + ' ' +
         coalesce(ann.type, '')) AS haystack
    WHERE haystack CONTAINS toLower($kw)
       OR replace(haystack, ' ', '') CONTAINS replace(toLower($kw), ' ', '')
    CALL {
        WITH scene, ann
        OPTIONAL MATCH (scene)-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})-[:HAS_SEGMENT]->
            (seg:Segment {stem:$stem})-[:TEMPORALLY_OVERLAPS]->(ann)
        WITH ctx, seg ORDER BY seg.start LIMIT 2
        OPTIONAL MATCH (ctx)-[:HAS_SEGMENT]->(near:Segment {stem:$stem})
        WHERE near.start <= seg.end + 15 AND near.end >= seg.start - 15
        WITH seg, near ORDER BY abs(near.start - seg.start), near.id LIMIT 6
        RETURN collect(DISTINCT seg.text) AS linked_speech, collect(DISTINCT near.text) AS nearby_speech
    }
    RETURN linked_speech, nearby_speech, """ + _ANNOTATION_RETURN_FIELDS + """
    ORDER BY coalesce(ann.score, 0) DESC, ann.id LIMIT 30
    """
    for kw in keywords:
        for key, q, needs_rel in (
            ("slides", q_slide_text, False),
            ("visual_assets", q_visual_asset, False),
            ("segments", q_seg_text, False),
            ("annotations", q_annotation, False),
            ("graphrag_entities", q_graphrag_entity, False),
            ("graphrag_relationships", q_graphrag_rel, False),
        ):
            params: dict[str, Any] = {"stem": stem, "kw": kw, "keywords": keywords}
            rows = _run_cypher_dicts(session, q, params)
            if key == 'segments':
                for row in rows:
                    # Keep the original speech pool for scoped explanations before
                    # the per-keyword cap. No new lookup or cross-lecture search.
                    if topic_speech_pool is not None and row.get("segment_id") and row.get("direct_relevance"):
                        topic_speech_pool.setdefault(row["segment_id"], row)
                    row['resolved_references'] = resolved_references(row)
                    row['occurrence_emphasis'] = occurrence_signals(row, question)
                preferred, _ = prefer_repeated_indices(list(range(min(SEG_LIM, len(rows)))), rows, question,
                                                       allow_paraphrase=False)
                # A numbered reference may have no literal keyword in the speech.
                # Add a bounded candidate instead of replacing another distinct claim.
                referred = [i for i, row in enumerate(rows) if row.get('resolved_references') and i not in preferred
                            and any(kw.lower() in ref['target'].lower() for ref in row['resolved_references']
                                    for kw in keywords)][:4]
                preferred.extend(referred)
                # Retain later complete definitions before the candidate cap.
                # This expansion is independent of handwriting scores.
                answers = [i for i in definition_candidates(rows, question) if i not in preferred][:4]
                preferred.extend(answers)
                rows = [rows[i] for i in preferred]
            for row in rows:
                raw_all.append(row)
                if key == "segments":
                    k2 = (row.get("slide_number"), row.get("start"))
                    if k2 not in seen_segs:
                        seen_segs.add(k2)
                        results["segments"].append(row)
                elif key == "slides":
                    sn = row.get("slide_number")
                    if sn not in seen_slides:
                        seen_slides.add(sn)
                        results["slides"].append(row)
                elif key == "visual_assets":
                    aid = row.get("visual_asset_id")
                    if aid and aid not in seen_visual_assets:
                        seen_visual_assets.add(aid)
                        results["visual_assets"].append(row)
                elif key == "annotations":
                    aid = row.get("annotation_id")
                    if aid and aid not in seen_annotations:
                        seen_annotations.add(aid)
                        results["annotations"].append(row)
                elif key == "graphrag_entities":
                    eid = row.get("graphrag_entity_id")
                    if eid and eid not in seen_gr_entities:
                        seen_gr_entities.add(eid)
                        results["graphrag_entities"].append(row)
                elif key == "graphrag_relationships":
                    k2 = (row.get("src_id"), row.get("tgt_id"), row.get("rel_description"))
                    if k2 not in seen_gr_rels:
                        seen_gr_rels.add(k2)
                        results["graphrag_relationships"].append(row)
                else:
                    results["sub_concepts"].append(row)

    if results.get("segments"):
        results["segments"].sort(
            key=lambda r: (
                int(r.get("relevance") or 0),
                _relevance_score(str(r.get("segment_text", "")), keywords),
            ),
            reverse=True,
        )
    if results.get("slides"):
        results["slides"].sort(
            key=lambda r: (
                int(r.get("title_relevance") or 0),
                int(r.get("relevance") or 0),
                float(r.get("emphasis_total") or 0.0),
                _relevance_score(
                    str(r.get("slide_text", ""))
                    + str(r.get("title", ""))
                    + str(r.get("t1_structure", ""))
                    + str(r.get("visual_asset_text", "")),
                    keywords,
                ),
            ),
            reverse=True,
        )
    if results.get("visual_assets"):
        if requested_visual_types:
            filtered_assets = [
                r for r in results["visual_assets"]
                if str(r.get("asset_type") or "").lower() in requested_visual_types
            ]
            if filtered_assets:
                results["visual_assets"] = filtered_assets
        lexical_scores = [
            _relevance_score(
                str(r.get("description", ""))
                + str(r.get("raw_text", ""))
                + str(r.get("visual_elements_text", ""))
                + str(r.get("visual_relations_text", ""))
                + str(r.get("layout_text", ""))
                + str(r.get("title", "")),
                keywords,
            )
            for r in results["visual_assets"]
        ]
        max_lexical = max(lexical_scores or [0])
        if max_lexical >= 3:
            results["visual_assets"] = [
                r for r, score in zip(results["visual_assets"], lexical_scores)
                if score >= max_lexical - 1
            ]
        results["visual_assets"].sort(
            key=lambda r: (
                int(r.get("relevance") or 0),
                _relevance_score(
                    str(r.get("description", ""))
                    + str(r.get("raw_text", ""))
                    + str(r.get("visual_elements_text", ""))
                    + str(r.get("visual_relations_text", ""))
                    + str(r.get("layout_text", ""))
                    + str(r.get("title", "")),
                    keywords,
                ),
            ),
            reverse=True,
        )

    return dict(results), raw_all


def run_overview_queries(session, stem: str, *, focus: bool = False) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """강의 전체 요약용: 키워드 매칭 없이 슬라이드 흐름 + 핵심 노드 + 강조 근거를 모은다."""
    results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_all: list[dict[str, Any]] = []

    q_slides = """
    MATCH (slide:Slide {stem: $stem})
    OPTIONAL MATCH (scene:Scene {stem: $stem})-[:USES_SLIDE]->(slide)
    RETURN slide.slide_number AS slide_number,
           coalesce(slide.id,'') AS slide_id,
           slide.title AS title,
           slide.slide_text AS slide_text,
           slide.t1_structure AS t1_structure,
           slide.visual_asset_text AS visual_asset_text,
           slide.slide_type AS slide_type,
           min(scene.start_sec) AS start_sec,
           max(scene.end_sec) AS end_sec,
           coalesce(slide.emphasis_total, 0) AS emphasis_total,
           1 AS relevance,
           0 AS title_relevance
    ORDER BY slide.slide_number
    """ + ("" if focus else "LIMIT 30")
    q_entities = """
    MATCH (ge:GraphRAGEntity {stem: $stem})
    OPTIONAL MATCH (ge)-[:GRAPHRAG_APPEARS_IN]->(slide:Slide {stem: $stem})
    WITH ge, collect(DISTINCT slide.slide_number) AS slide_numbers, collect(DISTINCT slide.id) AS slide_ids
    OPTIONAL MATCH (ge)-[:GRAPHRAG_APPEARS_IN_SCENE]->(scene:Scene {stem: $stem})
    OPTIONAL MATCH (scene)-[:USES_SLIDE]->(observed:Slide {stem: $stem})
    RETURN coalesce(ge.id, '') AS graphrag_entity_id,
           ge.title AS graphrag_title,
           ge.type AS graphrag_type,
           ge.description AS graphrag_description,
           ge.degree AS degree,
           ge.frequency AS frequency,
           ge.emphasis_boost_local AS emphasis_boost_local,
           ge.final_weight AS final_weight,
           ge.emphasis_sources AS emphasis_sources,
           ge.emphasis_matched_keywords AS emphasis_matched_keywords,
           ge.emphasis_visual_keywords AS emphasis_visual_keywords,
           [] AS concept_ids,
           [] AS concept_names,
           slide_numbers, slide_ids,
           collect(DISTINCT coalesce(scene.id, '')) AS scene_ids,
           collect(DISTINCT scene { .id, .start_sec, .end_sec, slide_number: observed.slide_number }) AS slide_occurrences,
           1 AS relevance
    ORDER BY coalesce(ge.final_weight, 0) DESC,
             coalesce(ge.emphasis_boost_local, 0) DESC,
             coalesce(ge.frequency, 0) DESC,
             coalesce(ge.degree, 0) DESC
    """ + (", graphrag_entity_id" if focus else "") + " LIMIT 12"
    q_relationships = """
    MATCH (src:GraphRAGEntity {stem: $stem})-[r:GRAPHRAG_RELATES_TO]->(tgt:GraphRAGEntity {stem: $stem})
    RETURN coalesce(src.id, '') AS src_id,
           src.title AS src_title,
           coalesce(tgt.id, '') AS tgt_id,
           tgt.title AS tgt_title,
           r.description AS rel_description,
           r.weight AS weight,
           r.emphasis_edge_weight AS emphasis_edge_weight,
           r.combined_degree AS combined_degree,
           [] AS src_concept_ids,
           [] AS tgt_concept_ids,
           1 AS relevance
    ORDER BY coalesce(r.emphasis_edge_weight, r.weight, 0) DESC,
             coalesce(r.combined_degree, 0) DESC
    LIMIT 10
    """
    q_visual_assets = """
    MATCH (slide:Slide {stem: $stem})-[:HAS_VISUAL_ASSET]->(asset:VisualAsset)
    WHERE coalesce(asset.asset_type, '') IN ['diagram', 'table', 'chart', 'figure', 'image']
    OPTIONAL MATCH (scene:Scene {stem: $stem})-[:USES_SLIDE]->(slide)
    RETURN coalesce(asset.id, '') AS visual_asset_id,
           asset.asset_type AS asset_type,
           asset.description AS description,
           properties(asset).raw_text AS raw_text,
           properties(asset).visual_elements_text AS visual_elements_text,
           properties(asset).visual_relations_text AS visual_relations_text,
           properties(asset).layout_text AS layout_text,
           asset.title AS title,
           slide.slide_number AS slide_number,
           coalesce(slide.id,'') AS slide_id,
           min(scene.start_sec) AS start_sec,
           max(scene.end_sec) AS end_sec,
           1 AS relevance
    ORDER BY slide.slide_number
    LIMIT 8
    """
    q_segments = """
    MATCH (scene:Scene {stem: $stem})-[:USES_SLIDE]->(slide:Slide {stem: $stem})
    MATCH (scene)-[:HAS_CONTEXT]->(ctx:Context {stem: $stem})-[:HAS_SEGMENT]->(seg:Segment {stem: $stem})
    WHERE coalesce(scene.emphasis_total, 0) > 0 OR coalesce(slide.emphasis_total, 0) > 0
    RETURN coalesce(seg.text,'') AS segment_text,
           seg.deictic_target AS deictic_target, seg.deictic_screen AS deictic_screen,
           seg.start AS start,
           seg.end AS end,
           slide.slide_number AS slide_number,
           coalesce(slide.id,'') AS slide_id,
           coalesce(seg.id,'') AS segment_id,
           coalesce(scene.id,'') AS scene_id,
           coalesce(ctx.id,'') AS context_id,
           scene.start_sec AS scene_start_sec,
           scene.end_sec AS scene_end_sec,
           coalesce(slide.emphasis_total, 0) AS slide_emphasis_total,
           coalesce(scene.emphasis_total, 0) AS scene_emphasis_total,
           1 AS relevance
    ORDER BY coalesce(scene.emphasis_total, 0) DESC,
             coalesce(slide.emphasis_total, 0) DESC,
             seg.start ASC
    LIMIT 12
    """

    q_annotations = """
    MATCH (scene:Scene {stem: $stem})-[:HAS_ANNOTATION]->(ann:AnnotationEmphasis {stem: $stem})
    RETURN """ + _ANNOTATION_RETURN_FIELDS + """, 1 AS relevance
    ORDER BY coalesce(ann.score, 0) DESC, ann.timestamp_sec, ann.id
    LIMIT 12
    """

    if focus:
        # No slide or emphasis prerequisite: speech-only graphs must compete
        # over the same span of the lecture. Bound the prompt after ranking.
        q_segments = """
        MATCH (scene:Scene {stem:$stem})-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})
              -[:HAS_SEGMENT]->(seg:Segment {stem:$stem})
        OPTIONAL MATCH (scene)-[:USES_SLIDE]->(slide:Slide {stem:$stem})
        """ + SEGMENT_INK_QUERY + """
        RETURN seg.id AS segment_id, seg.text AS segment_text, seg.start AS start, seg.end AS end,
               ctx.id AS context_id, scene.id AS scene_id, slide.id AS slide_id,
               slide.slide_number AS slide_number, seg.audio_emphasis AS audio_emphasis,
               seg.deictic_target AS deictic_target, seg.deictic_screen AS deictic_screen,
               ink_annotations, 1 AS relevance
        ORDER BY seg.start, seg.id
        """

    for key, query in (
        ("slides", q_slides),
        ("graphrag_entities", q_entities),
        ("graphrag_relationships", q_relationships),
        ("visual_assets", q_visual_assets),
        ("segments", q_segments),
        ("annotations", q_annotations),
    ):
        if focus and key not in ("slides", "graphrag_entities", "segments"):
            continue
        rows = _run_cypher_dicts(session, query, {"stem": stem})
        results[key].extend(rows)
        raw_all.extend(rows)

    return dict(results), raw_all
