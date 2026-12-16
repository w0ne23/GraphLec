"""Bounded, read-only expansion of selected physical graph nodes.

Temporal edges are observations, never proof that speech explains a marking.
Questions rank annotations on an already selected slide; they do not create
time windows. No embedding, model, APOC, or graph write is needed here.
"""

from __future__ import annotations

import json
import re
import string
from typing import Any

from .occurrence_ranking import (SEGMENT_INK_QUERY, SEGMENT_NEIGHBOR_QUERY, anchor_terms,
                                 compact, resolved_references, select_entity_anchor)
from .utterance_ink import CONTEXTUAL_BASIS


MAX_BUNDLE_ITEMS = 6
MAX_SEEDS = 16
MAX_BUNDLES = 4
MAX_OVERLAPS = 2

_REAL_SLIDE = """
    NOT coalesce(slide.is_synthetic, false)
    AND NOT coalesce(slide.synthetic, false)
    AND trim(coalesce(slide.title, '') + coalesce(slide.slide_text, '') +
             coalesce(slide.t1_structure, '') + coalesce(slide.visual_asset_text, '')) <> ''
"""

_ANNOTATION_ANCHOR = """
    MATCH (scene:Scene {stem: $stem})-[:HAS_ANNOTATION]->
          (ann:AnnotationEmphasis {stem: $stem, id: $anchor_id})
    RETURN properties(ann) AS annotation, properties(scene) AS scene
    ORDER BY scene.start_sec, scene.id LIMIT 1
"""

_SEGMENT_ANCHOR = """
    MATCH (scene:Scene {stem: $stem})-[:HAS_CONTEXT]->(ctx:Context {stem: $stem})
          -[:HAS_SEGMENT]->(seg:Segment {stem: $stem, id: $anchor_id})
    WHERE trim(coalesce(seg.text, '')) <> ''
    RETURN properties(seg) AS segment, properties(ctx) AS context, properties(scene) AS scene
    ORDER BY scene.start_sec, ctx.id LIMIT 1
"""

_ENTITY_ANCHOR = """
    MATCH (entity:GraphRAGEntity {stem: $stem, id: $anchor_id})
          -[:GRAPHRAG_MENTIONED_IN_SEGMENT]->(seg:Segment {stem: $stem})
    MATCH (scene:Scene {stem: $stem})-[:HAS_CONTEXT]->(ctx:Context {stem: $stem})-[:HAS_SEGMENT]->(seg)
    WITH entity, seg, scene, ctx,
         reduce(value = toLower(coalesce(entity.title, '')), character IN $normalization_chars |
                replace(value, character, '')) AS normalized_title,
         reduce(value = toLower(coalesce(seg.text, '')), character IN $normalization_chars |
                replace(value, character, '')) AS normalized_speech
    WHERE normalized_title <> '' AND normalized_speech CONTAINS normalized_title
    WITH entity, seg, scene, ctx,
         size([term IN $anchor_terms WHERE normalized_speech CONTAINS term]) AS query_hits
""" + SEGMENT_INK_QUERY + SEGMENT_NEIGHBOR_QUERY + """
    RETURN properties(entity) AS entity, properties(seg) AS segment,
           properties(ctx) AS context, properties(scene) AS scene, ink_annotations, neighbor_segments, query_hits
    ORDER BY query_hits DESC, seg.start, scene.id, ctx.id, seg.id LIMIT 256
"""

_SLIDE_ANCHOR = """
    MATCH (slide:Slide {stem: $stem, id: $anchor_id})
    WHERE """ + _REAL_SLIDE + """
    RETURN properties(slide) AS slide LIMIT 1
"""

_SCENE_SLIDE = """
    MATCH (scene:Scene {stem: $stem, id: $scene_id})-[:USES_SLIDE]->(slide:Slide {stem: $stem})
    WHERE """ + _REAL_SLIDE + """
    RETURN properties(slide) AS slide
    ORDER BY slide.id LIMIT 1
"""

_ANNOTATION_RELEVANCE = """
    WITH ann, scene, toLower(coalesce(ann.target_content, '') + ' ' +
         coalesce(ann.handwritten_content, '') + ' ' + coalesce(ann.type, '') + ' ' +
         coalesce(ann.speech_interpretation, '')) AS haystack
    WITH ann, scene, size([term IN $terms WHERE haystack CONTAINS term]) AS relevance
"""

_SLIDE_ANNOTATION = """
    MATCH (scene:Scene {stem: $stem})-[:USES_SLIDE]->(slide:Slide {stem: $stem, id: $anchor_id})
    MATCH (scene)-[:HAS_ANNOTATION]->(ann:AnnotationEmphasis {stem: $stem})
""" + _ANNOTATION_RELEVANCE + """
    RETURN properties(ann) AS annotation, properties(scene) AS scene
    ORDER BY relevance DESC, coalesce(ann.score, 0) DESC, ann.timestamp_sec, ann.id
    LIMIT 1
"""

# Snapshot proximity is still a temporal relation but is not a pointing cue.
_SUPPORTED_LINK = """(type(r) = 'TEMPORALLY_OVERLAPS' OR r.resolution_status = 'inferred'
        OR (r.resolution_status = 'candidate' AND r.match_method IN
            ['onset_during_utterance','growth_during_utterance','previous_mark_explicitly_named','named_observation_only']))"""
_LINK_PRIORITY = """CASE WHEN type(r) IN ['REFERS_TO_REVIEWED_MARK','REFERS_TO_OBSERVED_MARK'] THEN -1
    WHEN r.resolution_status = 'inferred' THEN 0
    WHEN type(r) = 'DEICTIC_CANDIDATE' AND r.lexical_support IN ['explicit_name','referent_type'] THEN 1
    WHEN type(r) = 'DEICTIC_CANDIDATE' AND r.match_method IN ['onset_during_utterance','growth_during_utterance'] THEN 2
    ELSE 3 END"""

_ANNOTATION_LINKED_SEGMENTS = """
    MATCH (scene:Scene {stem: $stem, id: $scene_id})-[:HAS_ANNOTATION]->
          (ann:AnnotationEmphasis {stem: $stem, id: $annotation_id})
    MATCH (scene)-[:HAS_CONTEXT]->(ctx:Context {stem: $stem})-[:HAS_SEGMENT]->
          (seg:Segment {stem: $stem})-[r:TEMPORALLY_OVERLAPS|DEICTIC_CANDIDATE|REFERS_TO_REVIEWED_MARK|REFERS_TO_OBSERVED_MARK]->(ann)
    WHERE trim(coalesce(seg.text, '')) <> ''
      AND """ + _SUPPORTED_LINK + """
    RETURN properties(seg) AS segment, properties(ctx) AS context, properties(scene) AS scene,
           ann.id AS annotation_id, properties(r) AS relationship, type(r) AS relationship_type
    ORDER BY """ + _LINK_PRIORITY + """,
             CASE WHEN type(r) = 'DEICTIC_CANDIDATE' THEN 0 ELSE 1 END,
             coalesce(r.candidate_rank, 0), seg.start, seg.id LIMIT $overlap_limit
"""

_SEGMENT_LINKED_ANNOTATIONS = """
    MATCH (scene:Scene {stem: $stem, id: $scene_id})-[:HAS_CONTEXT]->(ctx:Context {stem: $stem})
          -[:HAS_SEGMENT]->(seg:Segment {stem: $stem, id: $anchor_id})
          -[r:TEMPORALLY_OVERLAPS|DEICTIC_CANDIDATE|REFERS_TO_REVIEWED_MARK|REFERS_TO_OBSERVED_MARK]->(ann:AnnotationEmphasis {stem: $stem})
    MATCH (scene)-[:HAS_ANNOTATION]->(ann)
    WHERE """ + _SUPPORTED_LINK + """
    WITH ann, scene, seg, r, toLower(coalesce(ann.target_content, '') + ' ' +
         coalesce(ann.handwritten_content, '') + ' ' + coalesce(ann.type, '')) AS haystack
    WITH ann, scene, seg, r, size([term IN $terms WHERE haystack CONTAINS term]) AS relevance
    RETURN properties(ann) AS annotation, properties(scene) AS scene,
           seg.id AS segment_id, properties(r) AS relationship, type(r) AS relationship_type
    ORDER BY """ + _LINK_PRIORITY + """,
             CASE WHEN replace(toLower(seg.text), ' ', '') CONTAINS
                       replace(toLower(coalesce(ann.target_content, '')), ' ', '')
                       AND trim(coalesce(ann.target_content, '')) <> '' THEN 1 ELSE 0 END DESC,
             relevance DESC, CASE WHEN type(r) = 'DEICTIC_CANDIDATE' THEN 0 ELSE 1 END,
             coalesce(r.candidate_rank, 0),
             coalesce(ann.score, 0) DESC, ann.timestamp_sec, ann.id LIMIT 1
"""

_NEIGHBOR_MATCH = """
    MATCH (scene:Scene {stem: $stem, id: $scene_id})-[:HAS_CONTEXT]->
          (ctx:Context {stem: $stem, id: $context_id})-[:HAS_SEGMENT]->
          (anchor:Segment {stem: $stem, id: $segment_id})
    MATCH (ctx)-[:HAS_SEGMENT]->(seg:Segment {stem: $stem})
    WHERE NOT seg.id IN $excluded_ids AND trim(coalesce(seg.text, '')) <> ''
"""

_SAME_SPEECH_ANNOTATIONS = """
    MATCH (scene:Scene {stem:$stem, id:$scene_id})-[:HAS_ANNOTATION]->
          (anchor:AnnotationEmphasis {stem:$stem, id:$annotation_id})
    MATCH (scene)-[:HAS_ANNOTATION]->(ann:AnnotationEmphasis {stem:$stem})
    MATCH (scene)-[:HAS_CONTEXT]->(:Context {stem:$stem})-[:HAS_SEGMENT]->
          (seg:Segment {stem:$stem})-[r:TEMPORALLY_OVERLAPS]->(ann)
    WHERE seg.id IN $segment_ids AND ann.id <> anchor.id
      AND size(replace(coalesce(ann.target_content,''), ' ', '')) >= 2
      AND replace(toLower(seg.text), ' ', '') CONTAINS replace(toLower(ann.target_content), ' ', '')
    RETURN properties(ann) AS annotation, properties(scene) AS scene,
           seg.id AS segment_id, properties(r) AS relationship,
           'TEMPORALLY_OVERLAPS' AS relationship_type
    ORDER BY coalesce(ann.score,0) DESC, ann.id LIMIT 2
"""
_PREVIOUS_SEGMENT = _NEIGHBOR_MATCH + """
      AND (seg.start < anchor.start OR (seg.start = anchor.start AND seg.id < anchor.id))
    RETURN properties(seg) AS segment, properties(ctx) AS context, properties(scene) AS scene
    ORDER BY seg.start DESC, seg.id DESC LIMIT 1
"""
_NEXT_SEGMENT = _NEIGHBOR_MATCH + """
      AND (seg.start > anchor.start OR (seg.start = anchor.start AND seg.id > anchor.id))
    RETURN properties(seg) AS segment, properties(ctx) AS context, properties(scene) AS scene
    ORDER BY seg.start, seg.id LIMIT 1
"""

_KINDS = {
    "annotation": "annotation", "annotationemphasis": "annotation", "lance_annotation": "annotation",
    "segment": "segment", "lance_segment": "segment",
    "slide": "slide", "slide_text": "slide", "slide_concept": "slide", "lance_slide": "slide",
    "graphrag_entity": "entity",
}
_NORMALIZATION_CHARS = list(dict.fromkeys(
    string.whitespace + string.punctuation + "\u00a0\u2000\u2001\u2002\u2003\u2009\u200b\u2010\u2011\u2012\u2013\u2014"
    "\u2018\u2019\u201c\u201d\u2026\u3000\u3001\u3002\u3008\u3009\u300a\u300b\u300c\u300d\uff08\uff09"
))
_MARKING_QUERY = re.compile(
    r"\b(?:annotat\w*|mark\w*|underlin\w*|circl\w*|highlight\w*|handwrit\w*|emphasi\w*)\b"
    r"|\ud544\uae30|\ud310\uc11c|\ud45c\uc2dc|\ubc11\uc904|\ub3d9\uadf8\ub77c\ubbf8|\uac15\uc870|\uc8fc\uc11d|\uccb4\ud06c|\ud615\uad11\ud39c",
    re.IGNORECASE,
)


def _rows(session, query: str, **params: Any) -> list[dict]:
    return [dict(record) for record in session.run(query, **params)]


def _annotation_row(record: dict) -> dict:
    node, scene = record["annotation"], record["scene"]
    row = {key: value for key, value in node.items() if key not in ("id", "stem", "type", "annotation_id")}
    if node.get("annotation_id") is not None:
        row["source_annotation_id"] = node["annotation_id"]
    row.update(annotation_id=node["id"], annotation_type=node.get("type"),
               scene_id=scene["id"], slide_number=scene.get("slide_number"),
               slide_id=scene.get("source_slide_id"), source_slide_id=scene.get("source_slide_id"))
    return row


def ink_sources_for_referents(session, stem, pairs):
    """Dereference the mark cited by a segment's candidate, never a nearby substitute."""
    if not pairs:
        return []
    records = _rows(session, """
        UNWIND $pairs AS pair
        MATCH (scene:Scene {stem:$stem})-[:HAS_CONTEXT]->(:Context {stem:$stem})-[:HAS_SEGMENT]->
              (seg:Segment {stem:$stem,id:pair.seg})-[r:DEICTIC_CANDIDATE]->(ann:AnnotationEmphasis {stem:$stem})
        WHERE ann.annotation_id=pair.source AND r.annotation_id=pair.source
          AND r.match_method IN ['onset_during_utterance','growth_during_utterance']
          AND EXISTS { (scene)-[:HAS_ANNOTATION]->(ann) }
          AND EXISTS { (seg)-[:NEW_INK_DURING|INK_GROWS_DURING]->(ann) }
        CALL {
            WITH pair, scene, seg, r
            UNWIND coalesce(pair.support_ids, []) AS wid
            MATCH (scene)-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})-[:HAS_SEGMENT]->(w:Segment {stem:$stem,id:wid})
            WHERE r.inference_basis=$basis AND w.id<>seg.id
            RETURN collect({segment_id:w.id,segment_text:w.text,start:w.start,end:w.end,scene_id:scene.id,
                            slide_id:scene.source_slide_id,slide_number:scene.slide_number,context_id:ctx.id}) AS witnesses
        }
        RETURN properties(scene) AS scene, properties(ann) AS annotation, seg.id AS segment_id,
               properties(r) AS relationship,'DEICTIC_CANDIDATE' AS relationship_type,witnesses
        """,stem=stem,pairs=pairs,basis=CONTEXTUAL_BASIS)
    results = []
    for r in records:
        sid = r["segment_id"]
        link = _evidence_link(r,r["annotation"]["id"],sid)
        if r.get("witnesses"):
            ids = link.get("support_segment_ids") or []
            if isinstance(ids,str):
                ids = json.loads(ids)
            link["_witnesses"] = {w["segment_id"]:w for w in r["witnesses"] if w["segment_id"] in ids}
        results.append((sid,_annotation_row(r),link))
    return results


def _segment_row(record: dict) -> dict:
    node, scene, context = record["segment"], record["scene"], record["context"]
    row = {
        "segment_id": node["id"], "segment_text": node.get("text", ""),
        "start": node.get("start"), "end": node.get("end"),
        "deictic_target": node.get("deictic_target"),
        "deictic_screen": node.get("deictic_screen"),
        "scene_id": scene["id"], "context_id": context["id"],
        "slide_number": scene.get("slide_number"), "slide_id": scene.get("source_slide_id"),
        "source_slide_id": scene.get("source_slide_id"),
        "scene_start_sec": scene.get("start_sec"), "scene_end_sec": scene.get("end_sec"),
        "scene_emphasis_total": scene.get("emphasis_total", 0), "relevance": 1,
        "audio_emphasis": node.get("audio_emphasis"),
    }
    for key in ('ink_annotations', 'neighbor_segments'):
        if key in record:
            row[key] = record[key]
    return row


def _slide_row(node: dict, scene: dict) -> dict:
    row = {key: value for key, value in node.items() if key not in ("id", "stem")}
    row.update(slide_id=node["id"], start_sec=scene.get("start_sec"),
               end_sec=scene.get("end_sec"), relevance=1, title_relevance=0)
    return row


def _evidence_link(record: dict, annotation_id: str, segment_id: str) -> dict:
    edge = dict(record.get("relationship") or {})
    relation = record["relationship_type"]
    if edge.get("annotation_id") is not None:
        edge["source_annotation_id"] = edge["annotation_id"]
    edge.update(annotation_id=annotation_id, segment_id=segment_id,
                relationship_type=relation,
                method=edge.get("match_method") or ("saved_temporal_overlap" if relation == "TEMPORALLY_OVERLAPS"
                                                   else "saved_deictic_candidate"),
                confidence=edge.get("confidence"), semantic_alignment=(
                    "original_frame_and_speech_review" if relation == "REFERS_TO_REVIEWED_MARK" else
                    "automatic_motion_and_speech" if relation == "REFERS_TO_OBSERVED_MARK" else "unverified"))
    if relation == "DEICTIC_CANDIDATE":
        edge.setdefault("resolution_status", "candidate")
    return edge


def _seed_kind(seed: dict) -> str | None:
    kind = str(seed.get("kind") or "").lower()
    if kind in _KINDS:
        return _KINDS[kind]
    if kind in ("lance_strict", "lance_soft"):
        identifier = str(seed.get("id") or "")
        if re.fullmatch(r"(?:segment|annotation)/[0-9]+", identifier):
            return identifier.split("/", 1)[0]
        if re.fullmatch(r"slide_[0-9]+", identifier):
            return "slide"
    return None


def retrieve_linked_bundles(
    session, stem: str, seeds: list[dict], question: str, max_bundles: int = 4,
) -> list[dict]:
    """Expand physical annotation/segment/slide/entity IDs in the supplied order.

    Each bundle contains at most six rows compatible with ``_structured_to_items``.
    A maximum of two saved temporal/candidate links and one neighbor on either side are read;
    neighbors cannot leave their anchor's Context/Scene. Real slides take priority
    over neighbors. Unknown kinds/IDs and unmarked slide queries are skipped.
    Entity edges additionally require lowercase title containment in speech after
    whitespace/punctuation removal; up to 256 occurrences compete for one
    query-relevant physical anchor using local signals rather than first mention.
    The caller may request fewer than four bundles; at most sixteen seeds are tried.
    """
    if not stem or max_bundles <= 0:
        return []
    limit = min(max_bundles, MAX_BUNDLES)
    terms = list(dict.fromkeys(re.findall(r"[^\W_]{2,}", question.lower())))[:24]
    bundles: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for seed in seeds[:MAX_SEEDS]:
        kind = _seed_kind(seed)
        anchor_id = seed.get("id")
        if not kind or not isinstance(anchor_id, str) or not anchor_id or (kind, anchor_id) in seen:
            continue
        seen.add((kind, anchor_id))
        if kind == "slide" and not _MARKING_QUERY.search(question):
            continue
        query = {"annotation": _ANNOTATION_ANCHOR, "segment": _SEGMENT_ANCHOR,
                 "slide": _SLIDE_ANCHOR, "entity": _ENTITY_ANCHOR}[kind]
        params = {"stem": stem, "anchor_id": anchor_id}
        if kind == "entity":
            params["normalization_chars"] = _NORMALIZATION_CHARS
            params["anchor_terms"] = [compact(t) for t in anchor_terms(question)]
        anchors = _rows(session, query, **params)
        if not anchors:
            continue
        anchor_selection = None
        if kind == "entity":
            anchor, anchor_selection = select_entity_anchor(anchors, question)
        else:
            anchor = anchors[0]
        structured = {"annotations": [], "segments": [], "slides": [], "visual_assets": []}
        links: list[dict] = []
        segment_records: list[dict] = []
        annotation_record = None
        slide = anchor.get("slide")
        if kind == "slide":
            annotations = _rows(session, _SLIDE_ANNOTATION, stem=stem, anchor_id=anchor_id, terms=terms)
            if not annotations:
                continue
            annotation_record = annotations[0]
        elif kind == "annotation":
            annotation_record = anchor
        else:
            segment_records.append(anchor)
            segment_id = anchor["segment"]["id"]
            if kind == "entity":
                links.append({"relationship_type": "GRAPHRAG_MENTIONED_IN_SEGMENT",
                              "source_id": anchor_id, "target_id": segment_id,
                              "graphrag_entity_id": anchor_id, "segment_id": segment_id,
                              "method": "lexical_title_in_speech", "confidence": None,
                              "semantic_alignment": "unverified"})
            annotations = _rows(session, _SEGMENT_LINKED_ANNOTATIONS, stem=stem, anchor_id=segment_id,
                                scene_id=anchor["scene"]["id"], terms=terms)
            if annotations:
                annotation_record = annotations[0]
                links.append(_evidence_link(annotation_record, annotation_record["annotation"]["id"], segment_id))

        scene = (annotation_record or anchor)["scene"]
        if annotation_record:
            annotation = _annotation_row(annotation_record)
            structured["annotations"].append(annotation)
            if kind not in ("segment", "entity"):
                overlaps = _rows(session, _ANNOTATION_LINKED_SEGMENTS, stem=stem, scene_id=scene["id"],
                                 annotation_id=annotation["annotation_id"], overlap_limit=MAX_OVERLAPS)
                for record in overlaps[:MAX_OVERLAPS]:
                    links.append(_evidence_link(record, annotation["annotation_id"], record["segment"]["id"]))
                    if record["segment"]["id"] in {r["segment"]["id"] for r in segment_records}:
                        continue
                    segment_records.append(record)

        if slide is None:
            slides = _rows(session, _SCENE_SLIDE, stem=stem, scene_id=scene["id"])
            slide = slides[0]["slide"] if slides else None
        if slide:
            structured["slides"].append(_slide_row(slide, scene))
            links.append({"relationship_type": "USES_SLIDE", "source_id": scene["id"],
                          "target_id": slide["id"], "slide_id": slide["id"],
                          "method": "saved_scene_slide", "confidence": None,
                          "semantic_alignment": "unverified"})

        # Use the overlap boundaries, not a scene transcript or a guessed time window.
        if annotation_record and segment_records and len(segment_records) <= 2:
            siblings = _rows(session, _SAME_SPEECH_ANNOTATIONS, stem=stem, scene_id=scene['id'],
                annotation_id=annotation_record['annotation']['id'],
                segment_ids=[record['segment']['id'] for record in segment_records])
            for sibling in siblings[:2]:
                if len(structured['annotations']) + len(structured['slides']) + len(segment_records) >= MAX_BUNDLE_ITEMS:
                    break
                if sibling['annotation']['id'] in {row['annotation_id'] for row in structured['annotations']}:
                    continue
                structured['annotations'].append(_annotation_row(sibling))
                links.append(_evidence_link(sibling, sibling['annotation']['id'], sibling['segment_id']))
        boundaries = sorted(segment_records, key=lambda record: (record["segment"].get("start") or 0,
                                                                 record["segment"]["id"]))
        remaining = MAX_BUNDLE_ITEMS - len(structured["annotations"]) - len(structured["slides"]) - len(segment_records)
        if boundaries:
            neighbors_to_read = [
                (_PREVIOUS_SEGMENT, boundaries[0], "previous"),
                (_NEXT_SEGMENT, boundaries[-1], "next"),
            ]
            if len(structured['annotations']) == 2:
                neighbors_to_read.reverse()
            for query, boundary, direction in neighbors_to_read:
                if remaining <= 0:
                    break
                neighbors = _rows(session, query, stem=stem, scene_id=boundary["scene"]["id"],
                                  context_id=boundary["context"]["id"], segment_id=boundary["segment"]["id"],
                                  excluded_ids=[r["segment"]["id"] for r in segment_records])
                if neighbors:
                    neighbor = neighbors[0]
                    segment_records.append(neighbor)
                    remaining -= 1
                    links.append({"relationship_type": "HAS_SEGMENT", "source_id": neighbor["context"]["id"],
                                  "target_id": neighbor["segment"]["id"], "segment_id": neighbor["segment"]["id"],
                                  "anchor_segment_id": boundary["segment"]["id"],
                                  "method": f"same_context_{direction}_utterance", "confidence": None,
                                  "semantic_alignment": "unverified"})

        structured["segments"] = [_segment_row(record) for record in segment_records]
        for row in structured["annotations"] + structured["segments"]:
            if slide:
                row["slide_id"] = slide["id"]
                row["slide_number"] = slide.get("slide_number")
            if "segment_id" in row:
                row["slide_emphasis_total"] = slide.get("emphasis_total", 0) if slide else 0
        bundle = {
            "anchor_id": anchor_id,
            "reason": "lexical_title_in_speech" if kind == "entity"
                      else "observed_temporal_overlap" if any(link["relationship_type"] == "TEMPORALLY_OVERLAPS" for link in links)
                      else "deictic_candidate" if any(link["relationship_type"] == "DEICTIC_CANDIDATE" for link in links)
                      else "same_context_speech" if kind == "segment"
                      else "selected_slide_marking" if kind == "slide" else "annotation_scene_slide",
            "semantic_alignment": "unverified", "structured": structured, "links": links,
        }
        if anchor_selection:
            bundle['anchor_selection'] = anchor_selection
        bundles.append(bundle)
        if len(bundles) >= limit:
            break
    return bundles
