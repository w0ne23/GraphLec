"""Capture small, time-ordered before/during/after crops, plus local unaltered evidence."""

from collections import defaultdict
from pathlib import Path
import hashlib

import cv2
import numpy as np


def crop(image, point):
    h, w = image.shape[:2]
    dw, dh = min(w // 2, 265), min(h // 2, 133)
    x, y = round(w * point[0]), round(h * point[1])
    roi = image[max(0, y - dh) : y + dh, max(0, x - dw) : x + dw]
    roi = cv2.copyMakeBorder(
        roi,
        max(0, dh - y),
        max(0, y + dh - h),
        max(0, dw - x),
        max(0, x + dw - w),
        cv2.BORDER_CONSTANT,
        value=(210, 210, 210),
    )
    return cv2.resize(roi, (416, 208), interpolation=cv2.INTER_AREA)


def encode(image):
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("Frame encoding failed")
    return jpg.tobytes()


def panels(record, index, folder, hashes):
    filename = record["sheets"][index // 8]
    raw = (folder / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[filename]:
        raise ValueError("Stale pen observation")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    top = index % 8 * 233 + 19
    return [image[top : top + 208, x : x + 416] for x in (6, 434, 862)]


def sheet(rows):
    strips = []
    for n, cols in enumerate(rows):
        strip = np.full((233, 1284, 3), 245, np.uint8)
        for i, col in enumerate(cols):
            x = 428 * i + 6
            strip[19:227, x : x + 416] = col
            cv2.putText(
                strip,
                f"{n} {('before', 'now', 'after')[i]}",
                (x + 4, 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (25, 25, 25),
                1,
                cv2.LINE_AA,
            )
            # Guide ticks in the margin only, never draw on a source pixel.
            strip[7:19, x + 206 : x + 210] = (155, 55, 100)
            strip[227:, x + 206 : x + 210] = (155, 55, 100)
            strip[121:125, x - 6 : x] = (155, 55, 100)
            strip[121:125, x + 416 : x + 422] = (155, 55, 100)
        strips.append(strip)
    return strips


def capture(video, tracks, dest):
    with Path(video).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != tracks["video_sha256"]:
            raise ValueError("Motion tracks and video do not match")
    dest = Path(dest)
    frames = dest / "evidence"
    frames.mkdir(parents=True, exist_ok=True)
    plan = defaultdict(list)
    crops = {}
    images = {}
    for sid, r in tracks["segments"].items():
        for j, event in enumerate(r["selected"]):
            for k, t in enumerate(("before", "index", "after")):
                plan[event[t]].append((sid, j, k, event))
    cap = cv2.VideoCapture(str(video))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - tracks["fps"]) > 1e-5:
            raise ValueError("Frame rate changed")
        for i in range(max(plan, default=-1) + 1):
            if not cap.grab():
                raise IOError(f"Unreadable frame {i}")
            if i not in plan:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise IOError(f"Missing frame {i}")
            raw = encode(im)
            h = hashlib.sha256(raw).hexdigest()
            if any(k == 1 for _, _, k, _ in plan[i]):
                (frames / f"{i}.jpg").write_bytes(raw)
            for sid, j, k, e in plan[i]:
                crops[sid, j, k] = crop(im, e["point"])
                e.setdefault("frames", []).append({"index": i, "sec": i / tracks["fps"], "sha256": h})
    finally:
        cap.release()
    for sid, r in tracks["segments"].items():
        rows = sheet([[crops.pop((sid, j, k)) for k in range(3)] for j in range(len(r["selected"]))])
        for n in range(0, len(rows), 8):
            img = encode(np.vstack(rows[n : n + 8]))
            filename = sid.replace("/", "-") + f"-{n}.jpg"
            (frames / filename).write_bytes(img)
            images[filename] = hashlib.sha256(img).hexdigest()
            r.setdefault("sheets", []).append(filename)
    return {"sheets": images, **tracks}
