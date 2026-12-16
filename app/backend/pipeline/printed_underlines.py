"""Bind separate strokes to printed words and bracketed transcriptions.

The slide OCR supplies spelling, not coordinates. Only accept a whole row
when the clean image independently yields the same ordered bracket pairs.
"""

import re
from pathlib import Path

import cv2
import numpy as np

PAIR = re.compile(r"([A-Za-z][A-Za-z'’-]*)\s*\[([^\[\]\s]{1,40})\]")


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2).tolist()


def _rows(text):
    for line in text.splitlines() if isinstance(text, str) else ():
        pairs = PAIR.findall(line)
        if len(pairs) >= 2 and not PAIR.sub("", line).strip(" \t,;."):
            yield pairs


def _printed_groups(image, hint):
    """Measure the baseline, spaces and tall bracket stems, in image pixels."""
    if not isinstance(hint, dict) or not all(
        isinstance(hint.get(k), (int, float)) and 0 <= hint[k] <= 1 for k in ("y", "h")
    ):
        return []
    h, w = image.shape
    y, height = hint["y"] * h, hint["h"] * h
    if height < 7 or height > 0.1 * h:
        return []
    top = max(0, round(y - 0.45 * height))
    area = image[top : round(y + 1.35 * height)]
    if not area.size:
        return []
    dark = area < min(165, np.percentile(area, 80) - 65)
    # Ignore side panels when estimating the height of the text line.
    middle = dark[:, w // 6 : 5 * w // 6]
    bands = [(a, b) for a, b in _runs(middle.sum(axis=1) >= 5) if b - a >= 0.6 * height]
    if len(bands) != 1:
        return []
    a, b = bands[0]
    size = b - a
    if not 0.65 * height <= size <= 1.4 * height:
        return []
    ink = dark[a:b]
    groups = []
    for left, right in _runs(ink.any(axis=0)):
        if groups and left - groups[-1][1] < 0.55 * size:
            groups[-1][1] = right
        else:
            groups.append([left, right])
    slots = []
    for left, right in groups:
        if right - left < 2 * size:
            continue
        stems = _runs(ink[:, left:right].sum(axis=0) >= 0.85 * size)
        if len(stems) < 2 or any(j - i > 0.25 * size for i, j in stems):
            continue
        split = left + stems[0][0]
        end = left + stems[-1][1]
        if (
            split - left < 0.7 * size
            or end - split < 0.7 * size
            or right - end > 0.45 * size
        ):
            continue
        slots.append((left / w, split / w, end / w, (top + a) / h, (top + b) / h))
    return slots


def _match(box, layout):
    x, right = box["x"], box["x"] + box["w"]
    for index, (word, sound, (left, split, end, top, bottom)) in enumerate(layout):
        height = bottom - top
        if not -0.25 * height <= box["y"] - bottom <= 0.65 * height:
            continue
        if min(right, end) - max(x, left) < 0.74 * box["w"]:
            continue

        def coverage(lo, hi):
            return max(0, min(right, hi) - max(x, lo)) / (hi - lo)

        spelling, transcription = coverage(left, split), coverage(split, end)
        if min(spelling, transcription) >= 0.50:
            part, label = "both", f"{word} [{sound}]"
        elif spelling >= 0.55 and transcription < 0.20:
            part, label, end = "word", word, split
        elif transcription >= 0.55 and spelling < 0.20:
            part, label, left = "transcription", f"{word}의 발음기호 [{sound}]", split
        else:
            return None
        return {
            "index": index,
            "word": word,
            "part": part,
            "label": label,
            "box": {"x": left, "y": top, "w": end - left, "h": height},
        }


def _horizontal(state, region):
    rid = int(region["record_id"].rsplit("/", 1)[1])
    ys, xs = np.where(state["_record_map"] == rid)
    if len(xs) < 30 or np.ptp(xs) < 5 * (np.ptp(ys) + 1):
        return False
    return len(np.unique(xs)) >= 0.8 * (np.ptp(xs) + 1) and np.all(
        state["_births"][ys, xs] == state["annot_index"]
    )


def reconcile(base_path, text, events, states):
    """Reconcile before onset refinement, scoring, speech alignment and indexing."""
    rows = list(_rows(text))
    if not rows or not Path(base_path).is_file():
        return []
    image = cv2.imread(str(base_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return []
    items = [a for event in events.values() for a in event["annotations"]]
    used = {rid for a in items for rid in a.get("record_ids", [])}
    candidates = {}
    for a in items:
        hint = a.get("target_bbox")
        if a.get("type") != "underline" or not hint:
            continue
        slots = _printed_groups(image, hint)
        for pairs in rows:
            if len(pairs) != len(slots):
                continue
            if not any(
                re.search(
                    r"\b" + re.escape(word) + r"\b",
                    str(a.get("target_content") or ""),
                    re.IGNORECASE,
                )
                for word, _ in pairs
            ):
                continue
            # A missing word or spurious bracket must not shift the entire row.
            widths = [(s[1] - s[0]) / len(word) for (word, _), s in zip(pairs, slots)]
            if max(widths) > 1.9 * min(widths):
                continue
            candidates[tuple(pairs), tuple(slots)] = [
                (word, sound, slot) for (word, sound), slot in zip(pairs, slots)
            ]

    def match(box):
        hits = [h for row in candidates.values() if (h := _match(box, row))]
        return hits[0] if len(hits) == 1 else None

    changes = []
    partners = set()
    for a in items:
        if a.get("type") != "underline" or len(a.get("pixel_records", [])) != 1:
            continue
        region = a["pixel_records"][0]
        hit = match(region["bbox"])
        if not hit or match(a["annotation_bbox"]) != hit:
            continue
        old = a.get("target_content")
        a.update(
            target_content=hit["label"], target_bbox=hit["box"], printed_binding=hit
        )
        changes.append({"records": a["record_ids"], "previous": old, "binding": hit})
        partners.add(
            (
                a["snapshot_id"],
                region["color_group"],
                hit["index"],
                hit["word"],
                hit["part"],
            )
        )

    for state in states:
        for r in state["regions"]:
            rid = r["record_id"]
            if rid in used or r["first_seen_annot_index"] != state["annot_index"]:
                continue
            hit = match(r["bbox"])
            if not hit or hit["part"] == "both" or r["color_group"] == "neutral":
                continue
            other = "word" if hit["part"] == "transcription" else "transcription"
            prefix = (state["snapshot_id"], r["color_group"], hit["index"], hit["word"])
            if prefix + (other,) not in partners or prefix + (hit["part"],) in partners:
                continue
            # Only restore a distinct, freshly drawn, same-colour horizontal
            # companion stroke. Never synthesize ink from the text alone.
            if not _horizontal(state, r):
                continue
            ts = state["timestamp_sec"]
            event = events[state["annot_index"]]
            event["annotations"].append(
                {
                    "type": "underline",
                    "snapshot_id": state["snapshot_id"],
                    "record_ids": [rid],
                    "pixel_records": [
                        {k: v for k, v in r.items() if k != "raw_speech"}
                    ],
                    "target_content": hit["label"],
                    "target_bbox": hit["box"],
                    "annotation_bbox": r["bbox"],
                    "printed_binding": hit,
                    "confidence": "medium",
                    "timestamp_sec": ts,
                    "first_seen_timestamp_sec": ts,
                    "writing_observation_range_sec": [ts, ts],
                    "source_snapshot_path": state["path"],
                    "source_snapshot_timestamp_sec": ts,
                    "timing_basis": "sampled_pixels_in_semantic_bbox",
                    "transcript_source": event["transcript_source"],
                }
            )
            changes.append({"records": [rid], "recovered": True, "binding": hit})
            used.add(rid)
            partners.add(prefix + (hit["part"],))
    return changes
