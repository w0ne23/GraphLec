"""Relative position between distinct marks observed in a common coordinate frame."""
import json
import math
import re
import unicodedata
from difflib import SequenceMatcher

from .neo4j_content_queries import _ANNOTATION_RETURN_FIELDS


def comparison_axis(question):
    opposed = re.search(r"둘|두\s*(?:식|줄|그림|필기|표시|단어|그래프)|어느\s*(?:게|쪽)|뭐가\s*더", question)
    vertical = ((re.search(r"위[·ㆍ/\s]*아래|위(?:쪽|에|랑|하고|와)|위\s*(?:식|줄|그림|필기|단어|그래프)", question)
                 and re.search(r"아래|밑쪽", question)) or
                (opposed and re.search(r"(?:더\s*위|더\s*아래|위쪽|아래쪽)", question)))
    horizontal = ((re.search(r"왼쪽", question) and re.search(r"오른쪽", question)) or
                  (opposed and re.search(r"좌우(?!극한)|더\s*(?:왼쪽|오른쪽)", question)))
    if bool(vertical) != bool(horizontal):
        return "y" if vertical else "x"
    return None


QUERY = """
MATCH (scene:Scene {stem:$stem})-[:HAS_ANNOTATION]->(anchor:AnnotationEmphasis {stem:$stem})
WHERE anchor.id IN $anchors AND (size($slides)=0 OR scene.slide_number IN $slides)
WITH DISTINCT scene
MATCH (scene)-[:HAS_ANNOTATION]->(ann:AnnotationEmphasis {stem:$stem})
WHERE ann.annotation_bbox IS NOT NULL AND ann.source_snapshot_path IS NOT NULL
RETURN """ + _ANNOTATION_RETURN_FIELDS

SCOPED_QUERY = """
MATCH (scene:Scene {stem:$stem})-[:HAS_ANNOTATION]->(ann:AnnotationEmphasis {stem:$stem})
WHERE (size($slides)=0 OR scene.slide_number IN $slides)
  AND ($at IS NULL OR (scene.start_sec <= $at AND $at <= scene.end_sec))
  AND ann.annotation_bbox IS NOT NULL AND ann.source_snapshot_path IS NOT NULL
RETURN """ + _ANNOTATION_RETURN_FIELDS


def _decoded(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return None


def _label(row):
    return (row.get("handwritten_content") or row.get("target_content") or "").strip()


def _key(text):
    return "".join(unicodedata.normalize("NFKC", text).replace("−", "-").split())


def _box(row):
    box = _decoded(row.get("annotation_bbox"))
    try:
        x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(map(math.isfinite, (x, y, w, h))) or min(x, y) < 0 or min(w, h) <= 0 or max(x+w,y+h)>1.002:
        return None
    return ((x,x+w),(y,y+h))


def _observed(row, at):
    if at is None:
        return True
    span = _decoded(row.get("writing_observation_range_sec"))
    return (isinstance(span, (tuple, list)) and len(span)==2 and
            all(isinstance(x, (int,float)) for x in span) and span[0] <= at <= span[1])


def select_pair(rows, anchors, axis, at=None):
    """Anchor at least one member in ordinary retrieval. Never order by timestamps or target boxes."""
    dim = {"x": 0, "y": 1}[axis]
    candidates = {}
    valid = []
    for r in rows:
        b, name = _box(r), _key(_label(r))
        if b and name and r.get("scene_id") and r.get("source_snapshot_path") and r.get("confidence") != "low" and _observed(r, at):
            valid.append((r,b,name))
    # A seed can describe a partially written row. Find later/earlier observations
    # of the same text in the same footprint, not a different occurrence elsewhere.
    seeds = [(r,box,name) for r,box,name in valid if r["annotation_id"] in anchors]
    def matches_seed(r, box, name):
        return any(name==k and r["scene_id"]==s["scene_id"] and all(
            min(v,z)-max(u,w) >= .7*min(v-u,z-w) for (u,v),(w,z) in zip(box,sbox))
            for s,sbox,k in seeds)
    for a,box_a,ka in valid:
        if not matches_seed(a,box_a,ka):
            continue
        for b,box_b,kb in valid:
            if (ka == kb or a["scene_id"] != b["scene_id"] or a["source_snapshot_path"] != b["source_snapshot_path"]
                    or (a.get("annotation_type") != b.get("annotation_type") and
                        not (a.get("handwritten_content") and b.get("handwritten_content")))
                    or (a.get("evidence_event_id") and a["evidence_event_id"] == b.get("evidence_event_id"))):
                continue
            # The boxes must share a row/column and be separate on the comparison axis.
            (u,v),(w,z) = box_a[1-dim],box_b[1-dim]
            overlap = (min(v,z)-max(u,w))/min(v-u,z-w)
            if overlap < .55:
                continue
            (u,v),(w,z) = box_a[dim],box_b[dim]
            gap = max(w-v,u-z)
            if not 0 <= gap <= .18:
                continue
            pair, keys = ((a,b),(ka,kb)) if u<w else ((b,a),(kb,ka))
            similarity = SequenceMatcher(None, ka, kb, autojunk=False).ratio()
            score = similarity + .25*overlap - 2*gap + .15*(b["annotation_id"] in anchors)
            key = (a["scene_id"], *keys)
            if key not in candidates or score > candidates[key][0]:
                candidates[key] = (score,pair)
    choices = sorted(candidates.values(),key=lambda c:-c[0])
    if not choices or (len(choices)>1 and choices[0][0]-choices[1][0]<.06):
        return ()
    return choices[0][1]


def lookup_pair(session, stem, axis, items, slides, at):
    ids = {i.linked_node_id for i in items if i.kind == "annotation" and i.linked_node_id}
    if not ids:
        if not slides and at is None:
            return ()
        rows = [dict(r) for r in session.run(SCOPED_QUERY, stem=stem, slides=slides, at=at)]
        rows = [r for r in rows if _box(r) and _label(r) and _observed(r, at)]
        # Without a topical anchor only two distinct labels in the requested scope are unambiguous.
        if len({_key(_label(r)) for r in rows}) != 2:
            return ()
        return select_pair(rows, {r["annotation_id"] for r in rows}, axis, at)
    rows = session.run(QUERY, stem=stem, anchors=sorted(ids), slides=slides)
    return select_pair(rows, ids, axis, at)


def pair_context(pair, axis):
    labels = ("위","아래") if axis=="y" else ("왼쪽","오른쪽")
    lines = ["같은 화면에서 서로 다른 두 필기의 실제 획 좌표로 확인한 상대 위치:"]
    for side, r in zip(labels,pair):
        loc = _box(r)
        lines.append(f"{side}: {_label(r)} [{r['annotation_id']}] (x={loc[0]}, y={loc[1]})")
    lines.append("질문의 위치를 이 두 필기로 설명할 때에는 각 필기를 가리키는 출처 ID를 각각 인용하세요.")
    return "\n".join(lines)


def has_pair_citations(answer, pair):
    return all(re.search(r"(?<![a-zA-Z0-9_/])" + re.escape(r["annotation_id"]) + r"(?![a-zA-Z0-9_/])", answer)
               for r in pair)
