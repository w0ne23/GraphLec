"""Evidence from visible changes inside speech. No question, slide ID or lecturer vocabulary."""

import hashlib
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .gesture_timing import locate

VERSION = "auto_screen_motion_v1"


def changes(before, now, after):
    """Find pixels added at this point, separating transient ink tips from persistent ink."""
    diff = cv2.absdiff(before, now)
    b, g, r = cv2.split(diff)
    delta = cv2.max(cv2.max(b, g), r)
    if cv2.countNonZero(cv2.threshold(delta, 45, 255, cv2.THRESH_BINARY)[1]) > delta.size * 0.02:
        return []  # slide change, zoom, video cut
    ys, xs = np.where(delta > 44)
    if len(xs) < 4:
        return []
    old = before[ys, xs].astype(np.int16)
    cur = now[ys, xs].astype(np.int16)
    future = after[ys, xs].astype(np.int16)
    # Suppress the *vacated* position of the pen, erased strokes and macroblock noise.
    ink = (np.ptp(cur, axis=1) > np.ptp(old, axis=1) + 32) | (
        np.max(cur, axis=1) < np.max(old, axis=1) - 50
    )
    transient = np.max(abs(future - old), axis=1) < 32
    stable = np.max(abs(future - cur), axis=1) < 34
    h, w = now.shape[:2]
    detections = []
    for kind, active in (("pointer", ink & transient), ("stroke_change", ink & stable)):
        if active.sum() < 4:
            continue
        mask = np.zeros((h, w), np.uint8)
        mask[ys[active], xs[active]] = 1
        contours, _ = cv2.findContours(
            cv2.dilate(mask, np.ones((4, 4), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for c in contours:
            x, y, dx, dy = cv2.boundingRect(c)
            n = cv2.countNonZero(mask[y : y + dy, x : x + dx])
            if n < 4 or max(dx / w, dy / h) > (0.048 if kind == "pointer" else 0.22):
                continue
            if kind == "stroke_change" and (n < 10 or max(dx, dy) < 9):
                continue
            detections.append(
                dict(
                    kind=kind,
                    pixels=n,
                    point=[round((x + dx / 2) / w, 5), round((y + dy / 2) / h, 5)],
                    box=[x / w, y / h, min(1, (x + dx) / w), min(1, (y + dy) / h)],
                )
            )
    return sorted(detections, key=lambda r: -r["pixels"])[:5]


def select(events, expressions, lo, hi):
    # Use temporal proximity only to propose observations, not to assert a referent.
    candidates = []
    for i, m in enumerate(expressions):
        if "word_start" not in m and len(expressions) > 1:
            continue
        start, end = m.get("word_start", lo), m.get("word_end", hi)
        pool = []
        for e in events:
            t = e["sec"]
            lag = max(start - t, t - end, 0)
            if lag > 1.25 or not lo <= t < hi:
                continue
            nearby = sum(
                1
                for other in events
                if 0.01 < abs(t - other["sec"]) < 0.31 and math.dist(e["point"], other["point"]) < 0.028
            )
            strength = math.log1p(min(e["pixels"], 80)) * 0.22 + min(3, nearby) * 0.18
            score = strength - 1.45 * lag - 0.23 * abs((start + end) / 2 - t)
            pool.append((score, e))
        picked = []
        for _, e in sorted(pool, key=lambda z: -z[0]):
            if any(math.dist(e["point"], o["point"]) < 0.024 and e["kind"] == o["kind"] for o in picked):
                continue
            picked.append(e)
            if len(picked) == (5 if len(expressions) <= 2 else 3):
                break
        for e in picked:
            if e not in candidates:
                candidates.append(e)
    return sorted(candidates[:15], key=lambda x: x["index"])


def detect(video, scenes, timing, dest):
    """Decode once at a fixed cadence. Keep only time-eligible frame observations."""
    video = Path(video)
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    with video.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != timing["video_sha256"]:
            raise ValueError("Word times and video do not match")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 240:
        raise ValueError("Invalid frame rate")
    step = max(1, round(fps / 10))
    offset = max(step, round(fps * 0.6))
    plan = defaultdict(list)
    results = {}
    for scene in scenes:
        for c in scene["contexts"]:
            for seg in c["segments"]:
                mentions = locate(seg, timing["words"])
                if not mentions:
                    continue
                sid = seg["segment_id"]
                lo = max(seg["start"], scene["start_sec"])
                hi = min(seg["end"], scene["end_sec"])
                results[sid] = dict(
                    text=seg["text"],
                    start=seg["start"],
                    end=seg["end"],
                    scene=scene["scene_id"],
                    expressions=mentions,
                    events=[],
                )
                for idx in range(math.ceil(lo * fps), math.ceil(hi * fps), step):
                    if not any(
                        m.get("word_start", lo) - 1.4 <= idx / fps <= m.get("word_end", hi) + 1.4
                        for m in mentions
                    ):
                        continue
                    if idx - offset < scene["start_sec"] * fps or idx + offset >= scene["end_sec"] * fps:
                        continue
                    plan[idx + offset].append(sid)
    needed = {i - j for i in plan for j in (0, offset, 2 * offset)}
    frames = {}
    try:
        for i in range(max(needed, default=-1) + 1):
            if not cap.grab():
                raise IOError(f"Unexpected end of video at frame {i}")
            frames.pop(i - 2 * offset - 1, None)
            if i not in needed:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise IOError(f"Cannot retrieve frame {i}")
            w = min(1152, im.shape[1])
            frames[i] = cv2.resize(
                im, (w, round(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA
            )
            if i not in plan:
                continue
            t = (i - offset) / fps
            items = changes(frames[i - 2 * offset], frames[i - offset], frames[i])
            for sid in plan[i]:
                results[sid]["events"].extend(
                    dict(e, sec=t, index=i - offset, before=i - 2 * offset, after=i) for e in items
                )
            if i % 15000 < step:
                print("Frames decoded:", i, flush=True)
    finally:
        cap.release()
    for s in results.values():
        s["selected"] = select(s["events"], s["expressions"], s["start"], s["end"])
    return dict(method=VERSION, video_sha256=timing["video_sha256"], fps=fps, step=step, segments=results)
