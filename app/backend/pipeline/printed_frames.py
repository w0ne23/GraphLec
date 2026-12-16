"""Find an earlier unmodified video frame, without changing playback boundaries."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _thumbnail(frame):
    return cv2.resize(frame, (768, 432), interpolation=cv2.INTER_AREA)


def _same_print(previous, current, *, revisit=False):
    # Keep changes in either direction small. On revisits accept only added
    # coloured strokes, never removed labels or different page numbers.
    diff = cv2.absdiff(previous, current).max(axis=2) > 48
    foreground = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY) < 190
    if foreground.sum() < 300 or (diff & foreground).sum() > foreground.sum() * .027:
        return False
    if not revisit:
        return diff.mean() < .003
    if diff.mean() > .015 or diff.sum() < 30:
        return False
    changed = current[diff].astype(float)
    return (np.ptp(changed, axis=1) > 25).mean() > .96


def _earlier_frame(cap, fps, timestamp, base):
    end = round(timestamp * fps)
    start = max(0, end - round(3 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    candidate = None
    for i in range(start, end):
        if not cap.grab():
            break
        if (i - start) % max(1, round(fps / 6)):
            continue
        ok, frame = cap.retrieve()
        if not ok or not _same_print(_thumbnail(frame), base):
            candidate = None
        elif candidate is not None:
            return candidate
        else:
            candidate = (i, frame)
    return None


def _layout_match(base, candidate):
    # Locate printed line work that stays put, tolerating a moving presenter and added strokes.
    edges = cv2.Canny(cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY), 65, 150)
    common = (edges > 0) & (cv2.dilate(base, np.ones((3, 3), np.uint8)) > 0)
    # Dilation alone can make dense text on different pages look identical.
    return (np.count_nonzero(common) >= 600
            and np.count_nonzero((edges > 0) & (base > 0)) >= .52 * np.count_nonzero(edges)
            and common.sum() >= .63 * np.count_nonzero(edges)
            and (common.sum() >= .46 * np.count_nonzero(base)
                 or np.count_nonzero((edges > 0) & (base > 0)) >= .75 * np.count_nonzero(edges)))


def clean_candidates(video, slide, lower_bound, *, earlier_pages=(), recovered_only=False):
    """Propose earlier *real frames* for a rejected base. Matching is not approval."""
    end = float(slide.get("print_source_sec", slide["timestamp"]))
    base = _thumbnail(cv2.imread(str(slide["image_path"])))
    edges = cv2.Canny(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), 65, 150)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps:
            raise ValueError("Cannot read original video for clean-base verification")
        lo = max(0, round(lower_bound * fps))
        stop = round(end * fps)
        def match(i, *, revisit=False):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - 1 - i) > 1:
                return None
            thumb = _thumbnail(frame)
            if _layout_match(edges, thumb):
                return frame
            if revisit:
                # A dense overlay can cover most of a sparsely printed page.
                # The pair still requires a content check before any reuse.
                page = cv2.Canny(cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY), 65, 150)
                if np.count_nonzero((page > 0) & (edges > 0)) > max(250, .4 * np.count_nonzero(page)):
                    return frame
            return None

        # A marked revisit may have no clean frame within its own time range.
        # Check actual earlier captures; never move the scene boundary.
        for i in sorted({round(t * fps) for t in earlier_pages if 0 <= t < lower_bound}, reverse=True):
            page = match(i, revisit=True)
            if page is not None:
                yield i, i / fps, Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB))
        if recovered_only:
            return
        # First try the earliest matching page. If it is a previous animation
        # step, look for distinct additions matching the final page, not four
        # nearly identical frames with a moving presenter.
        stride = max(1, round(fps * 4))
        first = None
        transitions = []
        previous = None
        def support(frame):
            thumb = _thumbnail(frame)
            return (edges > 0) & (cv2.absdiff(thumb, base).max(axis=2) < 40)

        for pos in range(lo, stop + stride, stride):
            pos = min(pos, stop - 1)
            if pos < lo:
                continue
            frame = match(pos)
            if frame is None:
                continue
            if first is None:
                for i in range(max(lo, pos - stride), pos, max(1, round(fps / 3))):
                    early = match(i)
                    if early is not None:
                        first = i
                        previous = support(early)
                        yield i, i / fps, Image.fromarray(cv2.cvtColor(early, cv2.COLOR_BGR2RGB))
                        break
                else:
                    first = pos
                    previous = support(frame)
                    yield pos, pos / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            current = support(frame)
            gain = int(current.sum()) - int(previous.sum())
            if gain > 0:
                transitions.append((gain, pos))
            previous = current
        # select_frames may already be on the first frame of a new page. A
        # nearby settled view is still subject to both ink and content checks.
        if first is None or stop - first < 2 * fps:
            for delta in (.5, 2.5, 5, 9, 15):
                i = stop + round(fps * delta)
                page = match(i)
                if page is not None:
                    yield i, i / fps, Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB))
        if first is None:
            return
        chosen = [first]
        # A page transition can finish between fine and coarse samples.
        for offset in (1, 2):
            i = first + round(offset * fps)
            if i >= stop:
                break
            page = match(i)
            if page is not None:
                chosen.append(i)
                yield i, i / fps, Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB))
        for gain, pos in sorted(transitions, key=lambda pair: -pair[0]):
            if any(abs(pos - i) < fps for i in chosen):
                continue
            frame = match(pos)
            if frame is not None:
                chosen.append(pos)
                yield pos, pos / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if len(chosen) >= 7:
                    break
    finally:
        cap.release()


def page_transition(video, slide):
    """Return chronological evidence of a page appearing, not model inputs for OCR."""
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps:
            return []
        sec = float(slide.get("print_source_sec", slide["timestamp"]))
        if sec < 2:
            return []
        base = _thumbnail(cv2.imread(str(slide["image_path"])))
        edges = cv2.Canny(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), 65, 150)
        frames = []
        for delta in (-2, -1, -.75, -.5, -.25, 0, .5):
            i = round((sec + delta) * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - 1 - i) > 1:
                return []
            matched = _layout_match(edges, _thumbnail(frame))
            if (not frames and matched) or (delta >= 0 and not matched):
                return []
            frames.append((i, i / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        return frames
    finally:
        cap.release()


def select_frames(slides, video: Path, folder: Path):
    cap = cv2.VideoCapture(str(video))
    folder.mkdir(parents=True, exist_ok=True)
    sources = {}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not fps:
            raise ValueError(f"Cannot read source frames from {video}")
        for slide in slides:
            if slide["scene_type"] == "video":
                continue
            key = slide["representative_scene_number"]
            if key not in sources:
                path, sec = slide["image_path"], slide["timestamp"]
                base = _thumbnail(cv2.imread(str(path)))
                earlier = _earlier_frame(cap, fps, sec, base)
                if earlier:
                    index, frame = earlier
                    sec = index / fps
                    path = str(folder / f"frame_{index:08d}.png")
                    if not cv2.imwrite(path, frame):
                        raise OSError(path)
                    base = _thumbnail(frame)
                matches = [(p, t, img) for p, t, img in sources.values()
                           if _same_print(img, base, revisit=True)]
                if len(matches) == 1:
                    path, sec, base = matches[0]
                sources[key] = (path, sec, base)
            path, sec, _ = sources[key]
            slide["print_source_sec"] = sec
            slide["image_path"] = path
            slide["image"] = slide["base_image"] = Image.open(path).convert("RGB")
    finally:
        cap.release()
