"""Expose source-reviewed screen observations without inventing separate citations."""

import hashlib
import json

AUTO_METHOD = "auto_screen_motion_v1"
REVIEW_METHOD = "source_frame_review_v1"
MEANING_METHOD = "grounded_motion_bindings_v1"


def screen_object(row):
    value = (row or {}).get("deictic_screen")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def screen_refs(row):
    screen = screen_object(row)
    automatic = "automatic_references" in screen
    field, method = (
        ("automatic_references", AUTO_METHOD)
        if automatic
        else ("reviewed_references", REVIEW_METHOD)
    )
    for r in screen.get(field) or ():
        if isinstance(r, dict) and r.get("method") == method:
            yield r


def motion_meaning(row, refs):
    """Never present an inferred relation with half of its original evidence."""
    inference = screen_object(row).get("interpretation")
    if not isinstance(inference, dict) or inference.get("method") != MEANING_METHOD:
        return None
    raw = row.get("segment_text") or row.get("text")
    if not isinstance(raw, str) or hashlib.sha256(
        raw.encode()
    ).hexdigest() != inference.get("source_text_sha256"):
        return None
    items = inference.get("bindings")
    if (
        not refs
        or not isinstance(items, list)
        or len(items) != len(refs)
        or not isinstance(inference.get("resolved_text"), str)
    ):
        return None
    for r, b in zip(refs, items):
        if (
            not isinstance(b, dict)
            or r.get("method") != AUTO_METHOD
            or not isinstance(b.get("name"), str)
            or not b["name"]
            or b["name"] not in r["target"]
            or b["name"] not in inference["resolved_text"]
            or any(
                r.get(k) != b.get(k)
                for k in (
                    "phrase",
                    "index",
                    "span",
                    "mark_id",
                    "observed_sec",
                    "source_frame_sha256",
                )
            )
        ):
            return None
    return inference


def reviewed_screen_note(row, source_ids, own_id):
    kinds = {
        "stroke_change": "새 획 또는 진행 중인 획",
        "existing_mark": "이미 있던 표시",
        "pointer": "펜 끝이 가리킨 위치(새 획 아님)",
    }
    lines = []
    for r in screen_refs(row):
        if r.get("kind") not in kinds:
            continue
        mark = r.get("mark_id")
        suffix = f" [{mark}]" if mark and mark in source_ids else ""
        ordinal = f" ({r['occurrence']}번째)" if r.get("occurrence") else ""
        source = (
            "영상 움직임 기반 자동 추정"
            if r["method"] == AUTO_METHOD
            else "원본 화면 대조"
        )
        kind = (
            "기존 표시를 다시 짚음(새 획 아님)"
            if r.get("repoint")
            else kinds[r["kind"]]
        )
        line = (
            f"\n{source} {r['observed_sec']:.2f}초: ‘{r['phrase']}’{ordinal} → {r['target']}. "
            f"{kind}: {r['cue']}{suffix}"
        )
        for w in r.get("witnesses", ()):
            if w["id"] != own_id and w["id"] in source_ids:
                line += f" · 앞뒤 원문 [{w['id']}] «{w['quote']}»"
        lines.append(line)
    return "".join(lines)
