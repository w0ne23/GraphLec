"""Verify growth of a particular new ink footprint, not the onset of a whole box."""
import math

METHOD = "persistent_transition_pixels_v1"


def growth_during(mark, start, end, competing=()):
    if mark.get("ink_growth_method") != METHOD:
        return None
    for pair in mark.get("ink_growth_intervals_sec") or ():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        lo, hi = pair
        if (all(type(v) in (int, float) and math.isfinite(v) for v in pair)
                and start <= lo < hi < end and hi-lo <= .35
                and not any(a < hi and lo < b for a, b in competing)):
            return [lo, hi]
    return None


def measure(video, state, annotation):
    import cv2
    import numpy as np
    from .annotation_lifecycle import read_image
    from .ink_onset import frames_between

    change = state.get("transition")
    if not change or not set(annotation["record_ids"]).issubset(change["new_record_ids"]):
        return {}
    low, high = change["before_sec"], state["timestamp_sec"]
    if not 0 < high-low <= 12:
        return {}
    ids = [int(i.rsplit("/", 1)[1]) for i in annotation["record_ids"]]
    mask = np.isin(state["_record_map"], ids) & (state["_births"] == state["annot_index"])
    h, w = mask.shape
    b = annotation["annotation_bbox"]
    x, y, right, bottom = int(b["x"]*w), int(b["y"]*h), math.ceil((b["x"]+b["w"])*w), math.ceil((b["y"]+b["h"])*h)
    roi = np.s_[y:bottom, x:right]
    pixels = mask[roi]
    if pixels.sum() < 32:
        return {}
    before = read_image(change["before_path"], w)[roi][pixels].astype(np.int16)
    after = read_image(state["path"], w)[roi][pixels].astype(np.int16)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Unreadable source video: {video}")
        times, frames = frames_between(cap, low, high)
    finally:
        cap.release()
    if len(times) < 5 or any(f.shape[:2] != mask.shape for f in frames):
        return {}
    visible = []
    for frame in frames:
        sample = frame[roi][pixels].astype(np.int16)
        old = np.abs(sample-before).max(axis=1)
        new = np.abs(sample-after).max(axis=1)
        visible.append((old > 35) & (new + 16 < old))
    # Count only pixels that stay ink through the last two source frames. A
    # cursor, jitter, or an instantaneous scene cut is not a growing stroke.
    stable = visible[-1] & visible[-2]
    if stable.sum() < max(32, pixels.sum()*.65):
        return {}
    stable_counts = []
    for observed in reversed(visible):
        stable = stable & observed
        stable_counts.append(int(stable.sum()))
    counts = stable_counts[::-1]
    if counts[1] > max(2, pixels.sum()*.01):
        return {}
    gains = [i for i in range(1, len(times)) if 0 < times[i]-times[i-1] <= .35
             and counts[i]-counts[i-1] >= max(5, pixels.sum()*.025)]
    intervals = [[round(times[i-1], 6), round(times[i], 6)] for i in gains if i-1 in gains or i+1 in gains]
    return {"ink_growth_method": METHOD, "ink_growth_intervals_sec": intervals} if intervals else {}
