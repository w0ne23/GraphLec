"""Retrieve source-reviewed referents in the same lecture, without answer-key or timing guesses."""

import hashlib
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

from . import query_paths
from .reviewed_context import AUTO_METHOD, REVIEW_METHOD, screen_refs, motion_meaning


METHOD = REVIEW_METHOD
DIGEST = re.compile(r"[0-9a-f]{64}")
KINDS = {
    "stroke_change": "새 획 또는 획의 진행",
    "pointer": "펜 끝으로 가리킴(새 획 아님)",
    "existing_mark": "이미 있던 표시",
}


def enabled(stem):
    return bool(stem) and not re.search(r"(?:^|[-_])L[123]$", stem, re.I)


def valid_refs(row):
    if not isinstance(row, dict):
        return []
    text = row.get("segment_text") or row.get("text") or ""
    refs = []
    for r in screen_refs(row):
        if r.get("kind") not in KINDS:
            continue
        at, box = r.get("observed_sec"), r.get("bbox")
        start, end = row.get("start"), row.get("end")
        if (
            not all(type(n) in (float, int) for n in (at, start, end))
            or not start <= at < end
            or not r.get("phrase")
            or r["phrase"] not in text
            or not r.get("target")
            or not r.get("cue")
            or not all(
                isinstance(r.get(k), str) and DIGEST.fullmatch(r[k])
                for k in ("video_sha256", "source_frame_sha256")
            )
            or not isinstance(box, (list, tuple))
            or len(box) != 4
            or not all(type(v) in (int, float) for v in box)
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        ):
            continue
        frames = r.get("frames") or []
        if not any(
            isinstance(f, dict)
            and f.get("sha256") == r["source_frame_sha256"]
            and f.get("sec") == at
            and type(f.get("index")) is int
            and f["index"] >= 0
            for f in frames
        ):
            continue
        refs.append(r)
    return sorted(refs, key=lambda r: (r["observed_sec"], r.get("occurrence", 0)))


def target_text(row):
    refs = valid_refs(row)
    values = [r["target"] for r in refs]
    if meaning := motion_meaning(row,refs):
        values.extend(b["name"] for b in meaning["bindings"])
    return " ; ".join(dict.fromkeys(values))


def _terms(value):
    words = re.findall(
        r"[a-z][a-z0-9_]*|\d+(?:\.\d+)?|[가-힣]+", unicodedata.normalize("NFKC", value).casefold()
    )
    result = set()
    for w in words:
        if re.fullmatch(r"[가-힣]+", w):
            base = re.sub(
                r"(?:에서는|으로는|에서|으로|까지|이랑|처럼|에도|은|는|이|가|을|를|의|에|도|로)$", "", w
            )
            if len(base) >= 2:
                result.add(base)
            if len(w) < 2:
                continue
        result.add(w)
    return result


_MATCH = """
    MATCH (sc:Scene {stem:$stem})-[:HAS_CONTEXT]->(ctx:Context {stem:$stem})-[:HAS_SEGMENT]->(s:Segment {stem:$stem})
    WHERE (s.deictic_screen CONTAINS $method OR s.deictic_screen CONTAINS $automatic)
"""
_FIELDS = """s.id AS segment_id, s.text AS segment_text, s.start AS start, s.end AS end,
    s.deictic_screen AS deictic_screen, s.deictic_target AS deictic_target, ctx.id AS context_id,
    sc.id AS scene_id, sc.slide_number AS slide_number, sc.source_slide_id AS slide_id"""


def search_anchors(session, stem, question, keywords=(), limit=12):
    if not enabled(stem) or not question or limit <= 0:
        return []
    q = _terms(question)
    hints = set().union(*(_terms(k) for k in keywords if isinstance(k, str))) - q
    documents = []
    for raw in session.run(_MATCH + " RETURN " + _FIELDS, stem=stem, method=METHOD, automatic=AUTO_METHOD):
        row = dict(raw)
        targets = _terms(target_text(row))
        if targets:
            documents.append((row, targets))
    df = Counter(w for _, terms in documents for w in terms)
    scored = []
    for row, terms in documents:
        hits = terms & (q | hints)
        if not hits or all(w.isnumeric() for w in hits):
            continue
        score = sum((1 if w in q else 0.35) * math.log1p((len(documents) + 1) / (df[w] + 0.5)) for w in hits)
        row["reviewed_term_hits"] = sorted(hits)
        scored.append((score, row))
    return [
        r
        for _, r in sorted(scored, key=lambda pair: (-pair[0], pair[1]["start"], pair[1]["segment_id"]))[
            :limit
        ]
    ]


def source_rows(session, stem, ids):
    ids = sorted({i for i in ids if isinstance(i, str) and i.startswith("segment/")})
    if not ids or not enabled(stem):
        return {}
    rows = session.run(
        _MATCH
        + """
        AND s.id IN $ids
        OPTIONAL MATCH (s)-[edge:REFERS_TO_REVIEWED_MARK|REFERS_TO_OBSERVED_MARK]->(a:AnnotationEmphasis {stem:$stem})
        WHERE ((type(edge)='REFERS_TO_REVIEWED_MARK' AND edge.match_method=$method)
           OR (type(edge)='REFERS_TO_OBSERVED_MARK' AND edge.match_method=$automatic))
          AND edge.annotation_id = a.annotation_id
          AND a.scene_id = sc.id AND EXISTS { (sc)-[:HAS_ANNOTATION]->(a) }
        RETURN """
        + _FIELDS
        + """, collect(a{.id,.annotation_id,.type,.target_content,.handwritten_content, method:edge.match_method}) AS marks
        """,
        stem=stem,
        method=METHOD,
        automatic=AUTO_METHOD,
        ids=ids,
    )
    return {r["segment_id"]: dict(r) for r in rows}


def asset_path(video, sha):
    if not DIGEST.fullmatch(video) or not DIGEST.fullmatch(sha):
        raise ValueError("Invalid frame fingerprint")
    root = (
        query_paths.lecture("frames") or os.getenv("GRAPHLEC_REVIEWED_FRAME_ROOT")
        or Path(__file__).resolve().parents[1] / "outputs" / "reviewed-screen-assets"
    )
    return Path(root) / video / (sha + ".jpg")


def frame_bytes(ref):
    if not (p := asset_path(ref["video_sha256"], ref["source_frame_sha256"])).is_file():
        return None
    if p.stat().st_size > 5_000_000:
        return None
    b = p.read_bytes()
    return (
        b
        if b.startswith(b"\xff\xd8") and hashlib.sha256(b).hexdigest() == ref["source_frame_sha256"]
        else None
    )


def source_group(row, refs):
    marks = {a["id"]: a for a in row.get("marks") or [] if a}
    sources = []
    for r in refs:
        f = next(
            f
            for f in r["frames"]
            if isinstance(f, dict)
            and f.get("sha256") == r["source_frame_sha256"]
            and f.get("sec") == r["observed_sec"]
        )
        mark = marks.get(r.get("mark_id"))
        if mark and (mark["annotation_id"] != r.get("observation_id") or mark.get("method",METHOD)!=r["method"]):
            mark = None
        # A frame is an independent physical observation, never a made-up ink node.
        frame = f"frame/{r['video_sha256'][:12]}-{f['index']}-{f['sha256'][:16]}"
        sources.append(
            dict(
                id=mark["id"] if mark else frame,
                kind="annotation" if mark else "frame",
                anchor=row["segment_id"],
                scene=row["scene_id"],
                slide_number=row["slide_number"],
                phrase=r["phrase"],
                occurrence=r.get("occurrence", 1),
                method=r["method"],repoint=r.get("repoint",False),expression_index=r.get("index"),
                target=r["target"],
                cue=r["cue"],
                observation_kind=r["kind"],
                bbox=r["bbox"],
                observed_sec=r["observed_sec"],
                frame_index=f["index"],
                frame_sha256=f["sha256"],
                video_sha256=r["video_sha256"],
                mark=mark,
            )
        )
    return sources


def pack_sources(lookup, anchors, *, max_sources=10, max_images=6):
    """Append atomic ordered companions only to speech actually retained for generation."""
    delivered, images, skipped, seen, size = [], {}, [], set(), 0
    for anchor in anchors:
        sid = anchor["segment_id"]
        if sid in seen or not (row := lookup.get(sid)):
            continue
        seen.add(sid)
        refs = valid_refs(row)
        if "permitted" in anchor:
            refs = [r for r in refs if r["source_frame_sha256"] in anchor["permitted"]]
        if anchor.get("scene_id") and anchor["scene_id"] != row["scene_id"]:
            continue
        refs = [
            r
            for r in refs
            if anchor.get("start", -math.inf) <= r["observed_sec"] < anchor.get("end", math.inf)
        ]
        group = source_group(row, refs)
        if anchor.get("types") or anchor.get("mark_ids"):
            pairs = [
                (s, r)
                for s, r in zip(group, refs)
                if (not anchor.get("types") or (s["mark"] or {}).get("type") in anchor["types"])
                and (not anchor.get("mark_ids") or s["id"] in anchor["mark_ids"])
            ]
            group = [s for s, r in pairs]
            refs = [r for s, r in pairs]
        if not group:
            continue
        # The graph is sufficient to dereference a real ink node. A frame-only
        # source is citable only when its original bytes can actually be attached.
        new = {}
        for s, r in zip(group, refs):
            if s["kind"] == "frame" and s["id"] not in images:
                new[s["id"]] = frame_bytes(r)
        reason = (
            "missing_verified_image"
            if any(v is None for v in new.values())
            else (
                "companion_budget"
                if len(delivered) + len(group) > max_sources
                or len(images) + len(new) > max_images
                or size + sum(map(len, new.values())) > 8_000_000
                else ""
            )
        )
        if reason:
            skipped.append({"anchor": sid, "reason": reason, "ids": [s["id"] for s in group]})
            continue
        if meaning := motion_meaning(row,refs):
            # Add it only after checking that all paired observations will be delivered.
            group[0]["interpretation"]=meaning
        delivered.extend(group)
        images.update(new)
        size += sum(map(len, new.values()))
    return delivered, images, skipped


def interpretation_note(s):
    if not s.get("interpretation"):
        return ""
    return f"\n발화와 화면의 지시어 해석(추정, 직접 인용 아님): {s['interpretation']['resolved_text']}"


def source_note(s):
    mark = s.get("mark") or {}
    auto = s.get("method")==AUTO_METHOD
    title = ("필기" if auto else "검증된 필기") if mark else "원본 프레임"
    scope = "자동 추정 · " if auto else ""
    kind = "기존 표시를 다시 짚음(새 획 아님)" if s.get("repoint") else KINDS[s["observation_kind"]]
    actual = " / ".join(
        str(mark[k]) for k in ("type", "target_content", "handwritten_content") if mark.get(k)
    )
    return (
        f"[{title}] 출처 {s['id']} · 발화 {s['anchor']} · {s['observed_sec']:.2f}초\n"
        f"{scope}‘{s['phrase']}’ → {s['target']}. {kind}: {s['cue']}"
        + (
            f"\n필기 기록 원문: {actual}"
            if actual
            else "\n원본 화면 이미지 첨부. 좌표(좌·상·우·하): " + str(s["bbox"])
        )
        + interpretation_note(s)
    )
