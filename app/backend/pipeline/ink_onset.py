"""Conservative frame-level evidence of the emergence of a localized colored stroke."""
import math
import json
from pathlib import Path

import cv2
import numpy as np
from . import stroke_origin, reverse_ink
from .ink_before_speech import PRECISE


def color_masks(img):
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    chroma = (s >= 70) & (v >= 65)
    return [(chroma & zone) for zone in ((h < 15) | (h >= 165), (h >= 90) & (h < 150),
                                         (h >= 30) & (h < 90))]


def shape_footprint(mask, kind):
    if kind == "underline":
        # An older vertical stroke may cross the same box. It isn't an earlier underline.
        kernel = np.ones((1, max(5, min(11, mask.shape[1]//12))), np.uint8)
        return cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_OPEN, kernel).astype(bool)
    return mask


def ring_in_box(mask):
    # Letters and entries inside the ring can predate the actual drawn outline.
    contours, hierarchy = cv2.findContours(mask.astype('uint8'), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    h,w = mask.shape
    for i, contour in enumerate(contours):
        if hierarchy[0,i,3] < 0 or cv2.contourArea(contour) < .30*w*h:
            continue
        _,_,cw,ch = cv2.boundingRect(contour)
        if cw >= .55*w and ch >= .55*h:
            outline = np.zeros_like(mask, dtype='uint8')
            cv2.drawContours(outline, [contour], 0, 1, 5)
            return mask & outline.astype(bool)
    return None


def onset_interval(times, counts, size):
    # Track a persistent growing footprint, not a moving cursor or a single changed pixel.
    values = np.asarray(counts)
    empty = values <= max(2, size * .01)
    present = values >= max(8, size * .07)
    if size < 32 or len(times) < 5 or not all(empty[:2]):
        return None
    hits = np.flatnonzero(present)
    if not len(hits):
        return None
    i = int(hits[0])
    if i + 2 >= len(times) or not all(present[i:]) or not all(values[-2:] >= size * .65):
        return None
    j = int(np.flatnonzero(empty[:i])[-1])
    if any(b <= a or b - a > .35 for a, b in zip(times[j:i], times[j+1:i+1])):
        return None
    return float(times[j]), float(times[i])


def _color_candidate(frames, times, box, kind, clean, target):
    if kind not in ("circle", "underline") or not box:
        return None
    h, w = clean.shape[:2]
    x, y = int(w * box['x']), int(h * box['y'])
    right, bottom = math.ceil(w*(box['x']+box['w'])), math.ceil(h*(box['y']+box['h']))
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        return None
    roi = np.s_[y:bottom, x:right]
    base = color_masks(clean[roi])
    ref = color_masks(target[roi])
    masks = [color_masks(f[roi]) for f in frames]
    candidates = []
    for k in range(len(base)):
        # Exclude printed color as well as ink already occupying most of this shape.
        unprinted = cv2.dilate(base[k].astype('uint8'), np.ones((3,3), np.uint8)) == 0
        stable = shape_footprint(ref[k] & masks[-1][k] & masks[-2][k] & unprinted, kind)
        if kind == "circle":
            stable = ring_in_box(stable)
            if stable is None:
                continue
        n = np.count_nonzero(stable)
        if n < 32 or np.count_nonzero(stable & masks[0][k]) > .12*n:
            continue
        stroke = stable & ~cv2.dilate(masks[0][k].astype('uint8'), np.ones((3,3),np.uint8)).astype(bool)
        ys, xs = np.nonzero(stroke)
        if not len(xs) or np.ptp(xs) < .65*(right-x):
            continue
        if kind == "circle" and np.ptp(ys) < .65*(bottom-y):
            continue
        bounds = onset_interval(times, [np.count_nonzero(stroke & shape_footprint(m[k], kind)) for m in masks], len(xs))
        if bounds:
            candidates.append((bounds, k, stroke, (x, y, right, bottom)))
    return candidates[0] if len(candidates) == 1 else None


def refine(frames, times, box, kind, clean, target):
    candidate = _color_candidate(frames, times, box, kind, clean, target)
    return candidate[0] if candidate else None


def _connected(trace):
    if trace.sum() < 3:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(trace.astype('uint8'), 8)
    return len(stats) > 1 and stats[1:, cv2.CC_STAT_AREA].max() >= 3


def first_stable_frame(samples, color, footprint, coarse):
    """Bracket the first persistent pixels, not the later frame that passes a size threshold."""
    if len(samples) < 5:
        return None
    times = [t for t, _ in samples]
    if any(not 0 < b-a <= .101 for a, b in zip(times, times[1:])):
        return None
    traces = [color_masks(img)[color] & footprint for _, img in samples]
    stable = traces[-1].copy()
    first = None
    # Walk backwards from the completed stroke. Ignore transients and isolated
    # compression specks, but keep short strokes drawn within a single frame.
    for i in range(len(traces)-1, -1, -1):
        stable &= traces[i]
        if not _connected(stable):
            break
        first = i
    if first is None or first < 2 or first + 2 >= len(samples):
        return None
    # A pointer may cross this area and leave before writing. Require two
    # clear frames at the boundary and reject substantial earlier markings.
    if any(_connected(t) for t in traces[first-2:first]) or any(
            t.sum() >= max(6, .08 * footprint.sum()) for t in traces[:first-2]):
        return None
    lo, hi = times[first-1], times[first]
    # The morphology filter can hide the first few pixels in the coarse pass.
    if lo < coarse[0]-.15 or hi > coarse[1]+.001:
        return None
    return lo, hi


def _layer_interval(times, traces, layer):
    """Bound cursor-to-stroke transitions; a moving dot alone is not writing."""
    size = int(layer.sum())
    counts = np.array([np.count_nonzero(t & layer) for t in traces])
    hit = np.flatnonzero(counts >= max(8, min(20, size * .05)))
    if size < 32 or not len(hit) or hit[0] < 2:
        return None
    i = int(hit[0])
    if i + 2 >= len(counts) or min(counts[i:]) < 6 or min(counts[-2:]) < .8*size:
        return None
    # If the first pixel was also covered by the pointer, retain an interval
    # up to sustained growth, not the instant the pointer entered the box.
    empty = np.array([not _connected(t & layer) for t in traces[:i]])
    clear = np.flatnonzero(empty[:-1] & empty[1:])
    if not len(clear):
        return None
    j = int(clear[-1])+1
    if max(counts[:j]) >= 6 or times[i]-times[j] > .25:
        return None
    shared = traces[i] & traces[i+1] & traces[i+2] & layer
    if not _connected(shared) or counts[i] > .75*size:
        return None
    return times[j], times[i]


def nested_ink(samples, split, clean, inner_rect):
    """Separate writing already visible at the shared observation from a later enclosure."""
    times = [t for t, _ in samples]
    if not times or any(not 0 < b-a <= .101 for a,b in zip(times,times[1:])):
        return None
    pivot = int(np.searchsorted(times, split))
    if pivot < 5 or pivot+5 >= len(times):
        return None
    x,y,r,b = inner_rect
    colors = [color_masks(img) for _,img in samples]
    candidates = []
    for k, printed in enumerate(color_masks(clean)):
        unprinted = cv2.dilate(printed.astype('uint8'), np.ones((3,3), np.uint8)) == 0
        traces = [c[k] & unprinted for c in colors]
        mid = traces[pivot] & traces[pivot+4]
        end = traces[-1] & traces[-3]
        if mid.sum() < 32 or (mid & end).sum() < .85*mid.sum():
            continue
        # Only accept a new closed boundary around the earlier inscription.
        contours, _ = cv2.findContours(end.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            _,_,w,h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if area < .60*w*h or w < .55*clean.shape[1] or h < .55*clean.shape[0]:
                continue
            inside = cv2.drawContours(np.zeros_like(end, dtype='uint8'), [contour], 0, 1, -1).astype(bool)
            if inside[y:b,x:r].mean() < .85:
                continue
            text = mid & end & inside
            rim = end & inside & (cv2.dilate(mid.astype('uint8'), np.ones((5,5),np.uint8)) == 0)
            if text[y:b,x:r].sum() < .8*text.sum() or text.sum() < .8*mid.sum():
                continue
            ys,xs = np.nonzero(rim)
            if not len(xs) or np.ptp(xs) < .8*w or np.ptp(ys) < .8*h:
                continue
            first = _layer_interval(times[:pivot+5],traces[:pivot+5],text)
            second = _layer_interval(times[pivot:],traces[pivot:],rim)
            if not first or not second or first[1] >= split or second[0] <= times[pivot+4]:
                continue
            polygon = cv2.approxPolyDP(contour, .04*cv2.arcLength(contour, True), True)
            shape = "box" if len(polygon)==4 and area > .8*w*h else "enclosure"
            candidates.append((first,second,shape))
    return candidates[0] if len(candidates)==1 else None


def _split_nested(cap, rows, base, start, ts, scene_end, slides):
    for border in rows:
        if border.get("position") != "around" or border.get("type") == "handwritten_text":
            continue
        pairs = [a for a in rows if a.get("type") == "handwritten_text"
                 and a.get("annotation_bbox") == border.get("target_bbox")
                 and set(a.get("record_ids") or ()) & set(border.get("record_ids") or ())]
        if len(pairs) != 1:
            continue
        text = pairs[0]
        if any(a.get("ink_origin_review_exclusion") or a.get("ink_onset_method") in PRECISE
               or a.get("timestamp_sec") != ts for a in (text,border)):
            continue
        end = border.get("source_snapshot_timestamp_sec")
        snap = border.get("source_snapshot_path")
        lo = text.get("ink_onset_lo")
        if not snap or end is None or lo is None or not start <= lo < ts < end < scene_end or end-lo > 30:
            continue
        inner = stroke_origin.roi_for(text.get("annotation_bbox"), base.shape)
        outer = stroke_origin.roi_for(border.get("annotation_bbox"), base.shape)
        if not inner or not outer:
            continue
        x,y,r,b = outer
        u,v,right,bottom = inner
        if not (x<=u<right<=r and y<=v<bottom<=b):
            continue
        x,y = max(0,x-6),max(0,y-6)
        r,b = min(base.shape[1],r+6),min(base.shape[0],b+6)
        if (r-x)*(b-y) > .15*base.shape[0]*base.shape[1]:
            continue
        samples = stroke_origin.read_crop_samples(cap,max(start,lo-.35),end,(x,y,r,b),base.shape)
        source = cv2.imread(str(slides/Path(snap).name))
        if source is None or not samples or end-samples[-1][0] > .10:
            continue
        expected = cv2.resize(source,base.shape[1::-1],interpolation=cv2.INTER_AREA)[y:b,x:r]
        if cv2.absdiff(samples[-1][1],expected).mean()>6:
            continue
        hit = nested_ink(samples,ts,base[y:b,x:r],(u-x,v-y,right-x,bottom-y))
        if not hit:
            continue
        first, second, shape = hit
        for mark, (low,high) in ((text,first),(border,second)):
            mark["pre_refinement_onset"] = {k:mark[k] for k in ("ink_onset_lo","ink_onset_hi","ink_onset_method") if k in mark}
            mark.update(ink_onset_method="nested_ink_growth_v1",ink_onset_lo=low,ink_onset_hi=high)
        border["ink_outline_shape"] = shape


def frame_at(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000*t)
    ok, img = cap.read()
    if not ok:
        raise ValueError(f"Missing source frame at {t}")
    return cv2.resize(img, (960, round(img.shape[0]*960/img.shape[1])), interpolation=cv2.INTER_AREA)


def frames_between(cap, low, high):
    cap.set(cv2.CAP_PROP_POS_MSEC, low*1000)
    times, frames = [], []
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if t > high + .45:
            break
        if t < low-.001 or times and t-times[-1] < .19:
            continue
        ok, img = cap.retrieve()
        if not ok:
            raise ValueError("Undecodable frame")
        times.append(t)
        frames.append(cv2.resize(img, (960, round(img.shape[0]*960/img.shape[1])), interpolation=cv2.INTER_AREA))
    return times, frames


def refine_annotation_file(video, slides, annotation_file):
    from .forward_ink import refine_forward
    path=Path(annotation_file);meta=Path(slides)/"metadata.json"
    if not Path(video).is_file() or not meta.is_file() or not path.is_file():
        return
    _refine_previous_methods(video, slides, path)
    stamp=path.with_suffix(".onset-v5.json")
    if stamp.exists():
        sig=json.loads(stamp.read_text())
        refine_forward(video,slides,path)
        sig[-1]=path.stat().st_mtime_ns
        stamp.write_text(json.dumps(sig))


def _refine_previous_methods(video, slides, annotation_file):
    """Enrich lifecycle output locally; a cached VLM analysis need not be regenerated."""
    video, slides, path = Path(video), Path(slides), Path(annotation_file)
    meta = slides / "metadata.json"
    if not video.is_file() or not meta.is_file() or not path.is_file():
        return
    signature = [video.stat().st_size, video.stat().st_mtime_ns, meta.stat().st_mtime_ns, path.stat().st_mtime_ns]
    stamp = path.with_suffix(".onset-v5.json")
    if stamp.exists() and json.loads(stamp.read_text()) == signature:
        return
    records = json.loads(path.read_text())
    for event in records:
        for row in event.get("annotations", []):
            if row.get("ink_onset_method")=="source_reviewed_interval_v1" and row.get("source_interval_review",{}).get("source_signature")!=signature[:3]:
                for k in ("ink_onset_lo","ink_onset_hi","ink_onset_method","source_interval_review"):
                    row.pop(k,None)
                row.update(row.pop("pre_interval_review",{}))
            if row.get("ink_onset_method")=="forward_ink_growth_v1":
                for k in ("ink_onset_lo","ink_onset_hi","ink_onset_method","ink_origin_x","ink_origin_y","forward_track_ids","forward_group_fragments","group_review_basis"):
                    row.pop(k,None)
                row.update(row.pop("pre_forward_onset",{}))
            if row.get("ink_onset_method") in (reverse_ink.METHOD,"nested_ink_growth_v1"):
                for k in ("ink_onset_lo","ink_onset_hi","ink_onset_method","ink_origin_x","ink_origin_y","ink_outline_shape"):
                    row.pop(k,None)
                row.update(row.pop("pre_refinement_onset",{}))
    events = {Path(e["annot_path"]).name:e for e in records if e.get("annot_path")}
    scenes = {}
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return
        metadata=json.loads(meta.read_text())
        ordered = sorted(metadata, key=lambda e: float(e.get("timestamp_sec") or 0))
        starts = [e["timestamp_sec"] for e in ordered if e.get("capture_type")=="base" and e.get("timestamp_sec") is not None]
        for entry in ordered:
            scene, ts, name = entry.get("scene_index"), entry.get("timestamp_sec"), entry.get("filename")
            if ts is None or not name:
                continue
            if entry.get("capture_type") == "base":
                scenes[scene] = (ts,ts)
                continue
            if scene not in scenes or entry.get("capture_type") != "annotation":
                continue
            start, prev = scenes[scene]
            scenes[scene] = (start,ts)
            rows = [r for r in events.get(name,{}).get("annotations",[])
                    if r.get("timing_basis") == "sampled_pixels_in_semantic_bbox"
                    and not r.get("ink_origin_review_exclusion") and r.get("ink_onset_method")!="source_reviewed_interval_v1"
                    and r.get("type") in stroke_origin.KINDS and r.get("timestamp_sec")==ts]
            for r in rows:
                if r.get("ink_onset_method") in ("persistent_color_onset_v1","persistent_color_frame_v1",stroke_origin.METHOD):
                    fallback=r.pop("pre_refinement_onset",{})
                    for key in ("ink_onset_lo","ink_onset_hi","ink_onset_method"):
                        r.pop(key,None)
                    r.update(fallback)
                for key in ("ink_origin_x","ink_origin_y"):
                    r.pop(key,None)
            all_rows = events.get(name,{}).get("annotations",[])
            if not rows and not any(m.get("position")=="around" for m in all_rows):
                continue
            target = frame_at(cap,ts)
            captured = cv2.imread(str(slides/name))
            if captured is None or cv2.absdiff(target,cv2.resize(captured,(target.shape[1],target.shape[0]),
                                                      interpolation=cv2.INTER_AREA)).mean()>6:
                continue
            base = frame_at(cap,start)
            _split_nested(cap,all_rows,base,start,ts,next((t for t in starts if t>start),math.inf),slides)
            rows = [r for r in rows if r.get("ink_onset_method") != "nested_ink_growth_v1"]
            if not rows:
                continue
            times,frames = frames_between(cap,max(start,prev-.5,ts-30),ts)
            if len(times)<5:
                continue
            for r in rows:
                old={k:r[k] for k in ("ink_onset_lo","ink_onset_hi","ink_onset_method") if k in r}
                color_hit = _color_candidate(frames,times,r.get("annotation_bbox"),r["type"],base,target)
                bounds = None
                if color_hit:
                    bounds, color, mask, crop = color_hit
                    samples = stroke_origin.read_crop_samples(
                        cap, max(start, bounds[0]-.35), min(ts, bounds[1]+.22), crop, base.shape)
                    native = first_stable_frame(samples, color, mask, bounds)
                    method = "persistent_color_onset_v1"
                    if native:
                        bounds, method = native, "persistent_color_frame_v1"
                    r.update(ink_onset_lo=bounds[0],ink_onset_hi=bounds[1],ink_onset_method=method)
                rect=stroke_origin.roi_for(r.get("annotation_bbox"),base.shape)
                snap=r.get('source_snapshot_path')
                snapshot=cv2.imread(str(slides/Path(snap).name)) if snap else None
                if snapshot is None or not rect:
                    continue
                snapshot=cv2.resize(snapshot,(base.shape[1],base.shape[0]),interpolation=cv2.INTER_AREA)
                if not stroke_origin.matches_snapshot(base,target,snapshot,rect):
                    continue
                candidate=stroke_origin.plan(frames,times,rect,base,target) if rect else None
                if not candidate:
                    continue
                low,high,visible,size=candidate
                window=[f for f,t in zip(frames,times) if low<=t<=high]
                if any((stroke_origin.distance(f,window[0])>55).mean()>.03 for f in window[1:]):
                    continue
                fine=stroke_origin.read_crop_samples(cap,low,high,rect,base.shape)
                found=stroke_origin.locate(fine,visible,size,rect,base.shape)
                if not found:
                    continue
                # Do not reassign a previously confirmed mark to a different utterance.
                if bounds and not (bounds[0]-.001<=found['ink_onset_hi'] and found['ink_onset_lo']<=bounds[1]+.001):
                    continue
                px,py=found['ink_origin_x'],found['ink_origin_y']
                if r['type']=='arrow':
                    # A shaft entering the box is not necessarily the start of the arrow.
                    x,y,right,bottom=rect
                    u,v=px*base.shape[1],py*base.shape[0]
                    if min(u-x,right-u,v-y,bottom-v)<2 and stroke_origin.enters_from_existing_stroke(
                            frame_at(cap,found['ink_onset_lo']),base,target,u,v):
                        continue
                others=[q.get('annotation_bbox') for q in events[name]['annotations'] if q is not r]
                if any(b and b['x']<=px<=b['x']+b['w'] and b['y']<=py<=b['y']+b['h'] for b in others):
                    continue
                r.update(found,pre_refinement_onset=old)
        reverse_ink.refine_records(cap,slides,metadata,records)
    finally:
        cap.release()
    tmp = path.with_suffix(".onset.tmp")
    tmp.write_text(json.dumps(records,ensure_ascii=False,indent=2))
    tmp.replace(path)
    signature[-1] = path.stat().st_mtime_ns
    stamp.write_text(json.dumps(signature))
