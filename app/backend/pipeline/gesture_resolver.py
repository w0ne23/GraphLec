"""Infer visible referents from independent pen motion; never feed evaluations into indexing."""

import math
from collections import Counter

from .gesture_motion import VERSION


def stroke_overlap(event, box, mark):
    """Can this visible change itself account for the indexed mark? Not an onset estimate."""
    if not event or event["kind"] != "stroke_change" or event["pixels"] < 20:
        return False
    lo, hi = mark.get("ink_onset_lo"), mark.get("ink_onset_hi")
    if not (
        isinstance(lo, (int, float))
        and isinstance(hi, (int, float))
        and lo <= event["sec"] <= hi
        and hi - lo > 0.6
    ):
        return False
    x, y, X, Y = event["box"]
    left, top, w, h = [box[k] for k in ("x", "y", "w", "h")]
    overlap = max(0, min(X, left + w) - max(x, left)) * max(0, min(Y, top + h) - max(y, top))
    return overlap > 0 and overlap >= 0.60 * max(w * h, (X - x) * (Y - y))


def spatial_candidates(point, t, marks, event=None):
    x, y = point
    items = []
    for aid, a in marks.items():
        box = a.get("annotation_bbox") or a.get("bbox")
        if not isinstance(box, dict) or not all(type(box.get(k)) in (float, int) for k in "xywh"):
            continue
        dx = max(box["x"] - x, x - box["x"] - box["w"], 0)
        dy = max(box["y"] - y, y - box["y"] - box["h"], 0)
        if dx > 0.018 or dy > 0.023:
            continue
        onset = a.get("ink_onset_hi")
        when = onset if onset is not None else a.get("timestamp_sec")
        matched = stroke_overlap(event, box, a)
        if when is None or (when > t + 0.2 and not matched):
            continue
        label = a.get("target_content") or a.get("handwritten_content")
        if not label:
            continue
        items.append(
            (
                dx + dy + box["w"] * box["h"],
                aid,
                dict(type=a.get("type"), label=label, earlier=when < t - 0.6, shape_match=matched),
            )
        )
    return {aid: v for _, aid, v in sorted(items)[:4]}


def proposal(s, marks, context):
    rows = []
    for i, e in enumerate(s["selected"]):
        rows.append(
            dict(
                row=i,
                t=round(e["sec"], 3),
                point=e["point"],
                kind=e["kind"],
                marks=spatial_candidates(e["point"], e["sec"], marks, e),
            )
        )
    expressions = []
    for m in s["expressions"]:
        choices = []
        for j, e in enumerate(s["selected"]):
            if "word_start" in m:
                if not m["word_start"] - 1.25 <= e["sec"] <= m["word_end"] + 1.25:
                    continue
            elif len(s["expressions"]) > 1:
                continue
            choices.append(j)
        expressions.append(dict(m, allowed_rows=choices))
    return dict(
        utterance=s["text"],
        speech=[s["start"], s["end"]],
        context=context,
        expressions=expressions,
        rows=rows,
    )


def validate(prediction, job, seg, marks, video_sha, model):
    rows = prediction.get("references", []) if isinstance(prediction, dict) else []
    if not isinstance(rows, list):
        return []
    indices = Counter(r["index"] for r in rows if isinstance(r, dict) and type(r.get("index")) is int)
    refs = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        i, j = row.get("index"), row.get("row")
        if type(i) is not int or not 0 <= i < len(job["expressions"]) or indices[i] != 1:
            continue
        m = job["expressions"][i]
        if type(j) is not int or j not in m["allowed_rows"]:
            continue
        if not all(
            isinstance(row.get(k), str) and 0 < len(row[k].strip()) <= 240 for k in ("target", "cue")
        ):
            continue
        e = seg["selected"][j]
        if not seg["start"] <= e["sec"] < seg["end"] or seg["text"][slice(*m["span"])] != m["phrase"]:
            continue
        aid = row.get("mark")
        option = job["rows"][j]["marks"].get(aid) if isinstance(aid, str) else None
        repeated = e["kind"] == "pointer" and row.get("repoint") is True
        if not option or (e["kind"] == "pointer" and not (repeated and option["earlier"])):
            aid = None
        obs = marks[aid]["annotation_id"] if aid else None
        occurrence = 1 + sum(a["phrase"] == m["phrase"] for a in job["expressions"][:i])
        refs.append(
            dict(
                method=VERSION,
                status="inferred",
                model=model,
                phrase=m["phrase"],
                span=m["span"],
                occurrence=occurrence,
                index=i,
                word_start=m.get("word_start"),
                word_end=m.get("word_end"),
                time_basis=m.get("time_basis", "utterance_only"),
                target=row["target"].strip(),
                cue=row["cue"].strip(),
                bbox=e["box"],
                point=e["point"],
                kind=e["kind"],
                repoint=bool(repeated and aid),
                scope=row.get("scope", "mark" if aid else "screen_region"),
                mark_id=aid,
                observation_id=obs,
                observed_sec=e["sec"],
                video_sha256=video_sha,
                source_frame_sha256=e["frames"][1]["sha256"],
                frames=e["frames"],
                witnesses=[],
            )
        )
    refs.sort(key=lambda r: r["index"])
    # Reject both sides of a collision; do not sort the targets to fit the transcript.
    conflict = set()
    for i, a in enumerate(refs):
        for b in refs[i + 1 :]:
            if (
                a["observed_sec"] >= b["observed_sec"]
                or (
                    a["mark_id"]
                    and a["mark_id"] == b["mark_id"]
                    and a["target"] == b["target"]
                    and b["observed_sec"] - a["observed_sec"] < 1.25
                )
                or (
                    math.dist(a["point"], b["point"]) < 0.015
                    and b["observed_sec"] - a["observed_sec"] < 0.55
                )
            ):
                conflict.update((a["index"], b["index"]))
    return [r for r in refs if r["index"] not in conflict]
