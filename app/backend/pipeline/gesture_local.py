"""Offline spatial alignment against visible ink and the printed words under a moving pen."""

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .gesture_resolver import proposal, validate
from .gesture_frames import panels


def printed_regions(image, cache, engine):
    """Clean slide regions, not isolated OCR syllables from the pen crop."""
    if not image.is_file():
        return []
    path = cache / (hashlib.sha256(image.read_bytes()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_bytes())
    img = cv2.imread(str(image))
    if img is None:
        return []
    h, w = img.shape[:2]
    result = engine(img)
    words = []
    if result.txts:
        for poly, text, prob in zip(result.boxes, result.txts, result.scores):
            x, y = np.min(poly, axis=0)
            X, Y = np.max(poly, axis=0)
            if (
                float(prob) < 0.94
                or not re.search(r"[가-힣A-Za-z]{2,}", text)
                or Y - y > 0.09 * h
                or X - x > 0.4 * w
            ):
                continue
            words.append(
                dict(box=[float(x / w), float(y / h), float(X / w), float(Y / h)], label=text.strip())
            )
    path.write_text(json.dumps(words, ensure_ascii=False))
    return words


def korean_ocr():
    from rapidocr import RapidOCR, LangRec, ModelType, OCRVersion

    return RapidOCR(
        params={
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.lang_type": LangRec.KOREAN,
            "Rec.model_type": ModelType.MOBILE,
            "Cls.ocr_version": OCRVersion.PPOCRV5,
        }
    )


def distance(point, box):
    x, y = point
    a, b, c, d = box
    return math.hypot(max(a - x, x - c, 0), max(b - y, y - d, 0) * 0.78)


def rectangle(box):
    if not box or any(type(box.get(k)) not in (int, float) for k in "xywh"):
        return None
    return (box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"])


def visible_ink(event, panels, box, shape):
    """Verify old ink separately from the transient tip, even on a marked base frame."""
    h, w = shape[:2]
    sx, sy = 416 * w / (2 * min(w // 2, 265)), 208 * h / (2 * min(h // 2, 133))
    x, y = event["point"]
    a, b, c, d = box
    left = max(173, round(208 + (a - x - 0.002) * sx))
    right = min(244, round(208 + (c - x + 0.002) * sx))
    top = max(69, round(104 + (b - y - 0.002) * sy))
    bottom = min(140, round(104 + (d - y + 0.002) * sy))
    if left >= right or top >= bottom:
        return False
    parts = [p[top:bottom, left:right].astype(np.int16) for p in panels]
    old, now, after = parts
    stable = (np.max(abs(old - after), axis=2) < 45) & (np.max(abs(now - after), axis=2) < 60)
    colored = (np.ptp(old, axis=2) > 72) & (np.ptp(after, axis=2) > 72)
    return np.count_nonzero(stable & colored) >= 30


def visible_text(base, current, box):
    if base is None or current is None:
        return False
    h, w = current.shape[:2]
    if base.shape != current.shape:
        base = cv2.resize(base, (w, h))
    a, b, c, d = box
    roi = np.s_[max(0, int(b * h)) : int(d * h), max(0, int(a * w)) : int(c * w)]
    if not base[roi].size:
        return False
    old = cv2.cvtColor(base[roi], cv2.COLOR_BGR2GRAY)
    seen = cv2.cvtColor(current[roi], cv2.COLOR_BGR2GRAY)
    # Include faded labels without interpreting a uniform tinted cell as text.
    threshold = min(211, float(np.percentile(old, 85)) - 28)
    letters = old < threshold
    matched = cv2.erode(seen, np.ones((3, 3), np.uint8)) < threshold + 12
    return letters.sum() >= 16 and (matched & letters).sum() >= 0.8 * letters.sum()


def compatible(phrase, label):
    # A named expression must have lexical support in the observation.
    typed = re.fullmatch(
        r"[이그저요]\s+([a-zA-Z_][a-zA-Z_0-9]*|[가-힣]{2,}?)(?:가|는|은|이|에|에서|를|을|도|의)?", phrase
    )
    if not typed:
        return True
    return typed[1].casefold() in label.casefold()


def ordered_choices(options, record):
    """Best ordered assignment with a free abstention for every mention.

    A path may skip a mention, but may not reuse a stroke or reverse the pen.
    Reject decisions whose runner-up path is nearly as likely.
    """

    def solve(excluded=None):
        states = {-1: (0.0, [])}
        for group in options:
            nxt = states.copy()
            for score, choice in group:
                i = choice["row"]
                event = record["selected"][i]
                if excluded == (choice["index"], choice["target"]):
                    continue
                for prev, (total, path) in states.items():
                    if prev >= 0:
                        last = record["selected"][prev]
                        dt = event["sec"] - last["sec"]
                        if dt <= 0 or (dt < 0.55 and math.dist(last["point"], event["point"]) < 0.015):
                            continue
                        if (
                            choice["target"] == path[-1]["target"]
                            and math.dist(last["point"], event["point"]) < 0.03
                            and not any(
                                last["sec"] < s["sec"] < event["sec"]
                                and math.dist(last["point"], s["point"]) > 0.045
                                for s in record["events"]
                            )
                        ):
                            continue
                    value = total + score - 0.80
                    if value > nxt.get(i, (-math.inf, None))[0]:
                        nxt[i] = (value, path + [choice])
            states = nxt
        return max(states.values(), key=lambda x: x[0])

    best, path = solve()
    return [item for item in path if best - solve((item["index"], item["target"]))[0] >= 0.14]


def word_candidate(word, pt, transient, dwell, gap):
    label = word["label"]
    if len(label) > 50 or re.fullmatch(r"[0-9]+", label):
        return None
    box = word["box"]
    dist = distance(pt, box)
    a, b, c, d = box
    x, y = pt
    height = d - b
    # A stroke in a table cell or next to a diagram label can lie past its right edge.
    if dist > 0.011:
        if not (
            c < x <= c + min(0.064, 2.6 * height)
            and b <= y <= d
            and (not transient or dwell >= 3)
            and gap <= 0.38
        ):
            return None
        return (
            0.87 - min(0.13, dist * 2.1),
            label + " 오른쪽",
            "같은 줄의 글자 오른쪽을 짚음. 해당 칸의 값은 원본 참조",
        )
    if gap > 0.38 or (transient and dwell < 3):
        return None
    return 0.87 - 22 * dist, label, "글자 부근의 펜 움직임과 해당 시각 화면의 글자 위치가 겹침"


def old_shape(cols):
    """Is the tip over a small, persistent colored contour rather than blank space?"""
    before, _, after = cols
    ink = ((np.ptp(before, axis=2) > 95) & (np.ptp(after, axis=2) > 80)).astype(np.uint8)
    contours, _ = cv2.findContours(
        cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)),
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if (
            min(w, h) >= 12
            and max(w, h) < 86
            and cv2.contourArea(contour) > 110
            and cv2.pointPolygonTest(contour, (208, 104), True) >= -5
        ):
            return True
    return False


def shape_pair(job, record, folder, hashes):
    """Only locate the pair. A spatial observation is not a semantic name or an ink ID."""
    mentions = job["expressions"]
    if len(mentions) != 2 or not all("word_start" in m for m in mentions):
        return []
    if mentions[1]["word_start"] - mentions[0]["word_end"] > 2:
        return []
    hits = []
    for m in mentions:
        candidates = []
        for i in m["allowed_rows"]:
            e = record["selected"][i]
            if not m["word_start"] <= e["sec"] <= m["word_end"]:
                continue
            existing = old_shape(panels(record, i, folder, hashes))
            if existing or (hits and e["kind"] == "stroke_change" and e["pixels"] >= 25):
                candidates.append((i, e, existing))
        if not candidates:
            return []
        if hits:
            candidates = [p for p in candidates if math.dist(hits[0][1]["point"], p[1]["point"]) > 0.022]
        if not candidates or any(
            math.dist(candidates[0][1]["point"], p[1]["point"]) > 0.021 for p in candidates
        ):
            return []
        hits.append(max(candidates, key=lambda p: (p[1]["kind"] == "stroke_change", p[1]["pixels"])))
    start, end = [p[1] for p in hits]
    if math.dist(start["point"], end["point"]) > 0.20:
        return []
    dx, dy = np.subtract(end["point"], start["point"])
    if min(abs(dx), abs(dy)) > 0.5 * max(abs(dx), abs(dy)):
        return []
    names = ("왼쪽", "오른쪽") if abs(dx) > abs(dy) else ("위쪽", "아래쪽")
    if (dx if abs(dx) > abs(dy) else dy) < 0:
        names = names[::-1]
    return [
        dict(
            index=m["index"],
            row=i,
            target=name + ("의 기존 도형" if old else "의 새 획"),
            scope="geometry_only",
            cue="두 지점의 상대 위치만 관측됨. 대상의 의미는 미확정",
            mark=None,
            repoint=False,
        )
        for m, (i, e, old), name in zip(mentions, hits, names)
    ]


def infer(job, record, marks, words, base, folder, hashes):
    options = []
    frames = {}

    def frame(event):
        index = event["index"]
        if index not in frames:
            raw = (folder / f"{index}.jpg").read_bytes()
            if hashlib.sha256(raw).hexdigest() != event["frames"][1]["sha256"]:
                raise ValueError("Stale source frame")
            frames[index] = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        return frames[index]

    for m in job["expressions"]:
        if "word_start" not in m or re.fullmatch(
            r"(?:[이그저요]런|그렇게|in this case)", m["phrase"], re.I
        ):
            continue
        scores = defaultdict(list)
        mid = (m["word_start"] + m["word_end"]) / 2
        for i in m["allowed_rows"]:
            event = record["selected"][i]
            pt = event["point"]
            t = event["sec"]
            gap = max(t - m["word_end"], m["word_start"] - t, 0)
            if gap > 0.72:
                continue
            if any(
                "word_start" in other
                and abs((other["word_start"] + other["word_end"]) / 2 - t) + 0.08 < abs(mid - t)
                for other in job["expressions"]
                if other is not m
            ):
                continue
            dwell = len(
                {
                    a["index"]
                    for a in record["events"]
                    if abs(t - a["sec"]) <= 0.41 and math.dist(pt, a["point"]) < 0.025
                }
            )
            transient = event["kind"] == "pointer"
            # An actual new mark may be completed just after a short word.
            # Do not enlarge the time window for a passing cursor.
            timing = min(dwell, 4) * 0.07 - gap * (0.95 if transient else 0.56) - 0.15 * abs(mid - t)
            for aid, opt in job["rows"][i]["marks"].items():
                ann = marks[aid]
                box = rectangle(ann.get("annotation_bbox") or ann.get("bbox"))
                if not box or ann.get("confidence") == "low":
                    continue
                dist = distance(pt, box)
                if dist > 0.012:
                    continue
                if transient:
                    if dwell < 2:
                        continue
                    if not opt["earlier"] or not visible_ink(
                        event, panels(record, i, folder, hashes), box, frame(event).shape
                    ):
                        continue
                else:
                    onset = ann.get("ink_onset_hi")
                    if not opt["shape_match"] and (
                        not isinstance(onset, (float, int)) or not -0.21 <= t - onset <= 1.20
                    ):
                        continue
                if (box[2] - box[0]) * (box[3] - box[1]) > 0.03:
                    continue
                label = opt["label"]
                if (
                    not label.strip()
                    or len(label) > 105
                    or ann.get("speech_alignment") == "conflict"
                    or not compatible(m["phrase"], label)
                ):
                    continue
                score = 1.12 + timing - 18 * dist
                if not transient and (opt["shape_match"] or abs(t - onset) <= 0.12):
                    score += 0.17
                cue = (
                    "기존 표시 위치에서 펜 끝이 움직인 뒤 사라짐"
                    if transient
                    else "발화 중 생긴 획과 필기 영역이 겹침"
                )
                if opt["shape_match"]:
                    cue = "새 획과 기존 기록의 두 경계 상자를 대조함. 첫 획 시각은 미확정"
                scores[label].append(
                    (
                        score,
                        dict(index=m["index"], row=i, mark=aid, repoint=transient, target=label, cue=cue),
                    )
                )
            for word in words:
                choice = word_candidate(word, pt, transient, dwell, gap)
                if not choice or not visible_text(base, frame(event), word["box"]):
                    continue
                score, label, cue = choice
                if not compatible(m["phrase"], label):
                    continue
                scores[label].append(
                    (
                        score + timing,
                        dict(index=m["index"], row=i, mark=None, repoint=False, target=label, cue=cue),
                    )
                )
        options.append([(score, row) for group in scores.values() for score, row in group if score >= 0.94])
    result = ordered_choices(options, record)
    if not result:
        result = shape_pair(job, record, folder, hashes)
    return {"references": result}


def resolve_local(data, tracks, folder, slides):
    from .json_to_graph_triples import GraphPipeline, Preprocessor
    from .gesture_timing import expressions

    pre = Preprocessor(GraphPipeline._merge_slide_level_fields(data))
    byscene = defaultdict(dict)
    for aid, a in pre.annot_data.items():
        byscene[a["scene_id"]][aid] = a
    cache = Path(folder) / "printed-rapid"
    cache.mkdir(exist_ok=True)
    paths = {
        sc["scene_id"]: Path(slides) / ("scene_%03d_base.jpg" % int(sc["scene_number"]))
        for sc in data["scenes"]
    }
    engine = korean_ocr()
    ocr = {k: printed_regions(p, cache, engine) for k, p in paths.items()}
    for scene in data["scenes"]:
        sc = scene["scene_id"]
        base = cv2.imread(str(paths[sc])) if paths[sc].is_file() else None
        marks = byscene[sc]
        for c in scene["contexts"]:
            for s in c["segments"]:
                s.pop("deictic_screen", None)
                s["deictic_mentions"] = [m.group() for m in expressions(s["text"])]
                record = tracks["segments"].get(s["segment_id"])
                if s["deictic_mentions"] != [m["phrase"] for m in (record or {}).get("expressions", [])]:
                    raise ValueError("Stale expression timing")
                if (s.get("deictic_target") or {}).get("grounded_referent"):
                    continue
                if not record or not record["selected"]:
                    continue
                if record["scene"] != sc or any(s[k] != record[k] for k in ("text", "start", "end")):
                    raise ValueError("Mismatched segment")
                job = proposal(record, marks, {})
                prediction = infer(
                    job, record, marks, ocr[sc], base, Path(folder) / "evidence", tracks["sheets"]
                )
                refs = validate(
                    prediction, job, record, marks, tracks["video_sha256"], "local-motion-ocr-v1"
                )
                if refs:
                    s["deictic_screen"] = dict(
                        automatic_references=refs, status="inferred", method=tracks["method"]
                    )
