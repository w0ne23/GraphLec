"""Backtrack a finished mark within a single slide visit, then verify its first growth."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import stroke_origin as so

METHOD = "finished_stroke_backtrack_v1"
SUPPORTED = so.KINDS | {"bracket", "cross", "other"}


def axial_arrow(mask):
    """Require a long shaft and ink on both sides of its axis at just one end."""
    yy,xx=np.where(mask)
    shape=mask[yy.min():yy.max()+1,xx.min():xx.max()+1]
    if shape.shape[0]>shape.shape[1]:
        shape=shape.T
    h,w=shape.shape
    if w<24 or h<7 or w<2.5*h:
        return False
    for view in (shape,shape[:,::-1]):
        shaft=view[:,w//5:3*w//5]
        ys,xs=np.where(shaft)
        if not len(ys) or len(np.unique(xs))<.88*shaft.shape[1]:
            continue
        axis=int(np.median(ys))
        if np.percentile(abs(ys-axis),90)>max(2,.14*h):
            continue
        head=np.where(view[:,int(.72*w):])[0]
        if len(head) and axis-head.min()>=max(3,.20*h) and head.max()-axis>=max(3,.20*h):
            return True
    return False


def footprint(blank, final, kind=None):
    hsv = cv2.cvtColor(final, cv2.COLOR_BGR2HSV)
    ink = (so.distance(blank, final) > 55) & ((hsv[:, :, 1] > 65) | (hsv[:, :, 2] < 125))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    if n < 2:
        return None
    if kind=="arrow":
        arrows=[labels==j for j in range(1,n) if stats[j,4]>=20 and axial_arrow(labels==j)]
        if len(arrows)==1:
            return arrows[0]
    k = 1 + int(stats[1:, 4].argmax())
    # Several independent glyphs or marks in a box have no unique visual owner.
    if stats[k, 4] < max(20, .9 * ink.sum()):
        return None
    return labels == k


def transition(counts):
    """Walk back through an uninterrupted growth episode; reject redraws."""
    i = len(counts) - 1
    if i < 1 or counts[i] < 4:
        return None
    while i and counts[i-1] >= 3:
        if counts[i-1] > counts[i] * 1.15 + 3:
            return None
        i -= 1
    if i == 0 or any(c >= 3 for c in counts[:i]):
        return None
    return i


def finishes_without_restart(counts, total):
    """A box and a word drawn later can touch and become one final component."""
    peak = 0
    idle = 0
    for count in counts:
        if count >= .90*total:
            return True
        if count < peak*.85-3:
            return False
        if count >= peak+3:
            peak, idle = count, 0
        else:
            idle += 1
            if idle >= 4:
                return False
    return False


def refine_records(cap, slides, metadata, records):
    from .ink_onset import frame_at
    slides = Path(slides)
    by_scene = defaultdict(list)
    lookup = {}
    for e in metadata:
        if e.get("capture_type") in ("base", "annotation"):
            by_scene[e["scene_index"]].append(e)
            lookup[e["filename"]] = e
    for seq in by_scene.values():
        seq.sort(key=lambda e: e["timestamp_sec"])

    @lru_cache(maxsize=96)
    def image(name):
        im = cv2.imread(str(slides / name))
        if im is not None:
            return cv2.resize(im, (960, round(im.shape[0]*960/im.shape[1])), interpolation=cv2.INTER_AREA)

    @lru_cache(maxsize=48)
    def original(t):
        return frame_at(cap, t)

    proposed, known = [], []
    for event in records:
        src = lookup.get(Path(event.get("annot_path") or "").name)
        if not src:
            continue
        scene = src["scene_index"]
        for row in event.get("annotations", []):
            if row.get("ink_onset_method") in (so.METHOD, "persistent_color_onset_v1", "persistent_color_frame_v1", "nested_ink_growth_v1", METHOD,"source_reviewed_interval_v1"):
                known.append((scene, row, row))
                continue
            if (row.get("type") not in SUPPORTED or row.get("ink_origin_review_exclusion")
                    or row.get("timing_basis") != "sampled_pixels_in_semantic_bbox"):
                continue
            snap = lookup.get(Path(row.get("source_snapshot_path") or "").name)
            if not snap or snap["scene_index"] != scene:
                continue
            seq = [e for e in by_scene[scene] if e["timestamp_sec"] <= snap["timestamp_sec"]]
            if not seq or seq[0]["capture_type"] != "base" or seq[-1]["filename"] != snap["filename"]:
                continue
            blank, final = image(seq[0]["filename"]), image(snap["filename"])
            if blank is None or final is None or blank.shape != final.shape:
                continue
            rect = so.roi_for(row.get("annotation_bbox"), blank.shape)
            if not rect or cv2.absdiff(final, original(snap["timestamp_sec"])).mean() > 6:
                continue
            x,y,r,b = rect
            roi = np.s_[y:b,x:r]
            mask = footprint(blank[roi], final[roi], row["type"])
            if mask is None:
                continue
            def visible(crop):
                return mask & (so.distance(crop, final[roi]) < 45) & (so.distance(crop, blank[roi]) > 45)
            if visible(original(snap["timestamp_sec"])[roi]).sum() < .84*mask.sum():
                continue
            imgs = [image(e["filename"]) for e in seq]
            if any(im is None or im.shape != final.shape for im in imgs):
                continue
            i = transition([int(visible(im[roi]).sum()) for im in imgs])
            if i is None:
                continue
            low = max(seq[0]["timestamp_sec"], seq[i-1]["timestamp_sec"]-.45)
            high = min(snap["timestamp_sec"], seq[i]["timestamp_sec"]+.45)
            # Decode only the candidate interval and retain ROI pixels, not full frames.
            fine = so.read_crop_samples(cap, low, high, rect, blank.shape)
            if len(fine)<5 or len(fine)<(high-low)*cap.get(cv2.CAP_PROP_FPS)*.92:
                continue
            counts = [int(visible(c).sum()) for _,c in fine]
            j = transition(counts)
            if j is None or j<2:
                continue
            found = so.locate(fine[max(0,j-4):], visible, int(mask.sum()), rect, blank.shape)
            if not found:
                continue
            t0,t1 = found["ink_onset_lo"],found["ink_onset_hi"]
            if (so.distance(original(t0),original(t1))>55).mean()>.03:
                continue
            end = min(t1+8, snap["timestamp_sec"])
            probes = list(np.arange(t1,end,.20))+[end]
            if not finishes_without_restart((int(visible(original(float(t))[roi]).sum()) for t in probes), int(mask.sum())):
                continue
            px,py = found["ink_origin_x"],found["ink_origin_y"]
            u,v = px*blank.shape[1],py*blank.shape[0]
            if min(u-x,r-u,v-y,b-v)<2 and so.enters_from_existing_stroke(original(t0),blank,final,u,v):
                continue
            if any(q is not row and box and box["x"]<=px<=box["x"]+box["w"]
                   and box["y"]<=py<=box["y"]+box["h"]
                   for q in event["annotations"] for box in [q.get("annotation_bbox")]):
                continue
            proposed.append((scene,row,dict(found,ink_onset_method=METHOD)))

    # The same physical origin may be described by two different semantic captures.
    for scene,row,f in proposed:
        collisions = False
        for sc,q,g in known + proposed:
            if q is row or sc != scene or abs(g["ink_onset_hi"]-f["ink_onset_hi"])>.51:
                continue
            box=q.get("annotation_bbox")
            if box and box["x"]<=f["ink_origin_x"]<=box["x"]+box["w"] and box["y"]<=f["ink_origin_y"]<=box["y"]+box["h"]:
                collisions=True
                break
        if not collisions:
            prev={k:row[k] for k in ("ink_onset_lo","ink_onset_hi","ink_onset_method") if k in row}
            row.update(f, pre_refinement_onset=prev)
