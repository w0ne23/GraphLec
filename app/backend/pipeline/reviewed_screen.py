"""Relations for source-reviewed frames; they do not assert that ink started during speech."""
from collections import defaultdict
from math import isfinite

RELATION = "REFERS_TO_REVIEWED_MARK"
METHOD = "source_frame_review_v1"
AUTO_METHOD = "auto_screen_motion_v1"
AUTO_RELATION = "REFERS_TO_OBSERVED_MARK"


def reviewed_edges(segments, marks):
    grouped = defaultdict(list)
    for sid, seg in segments.items():
        screen = seg.get("deictic_screen") or {}
        automatic = "automatic_references" in screen
        method = AUTO_METHOD if automatic else METHOD
        field = "automatic_references" if automatic else "reviewed_references"
        for ref in screen.get(field, ()):
            if ref.get("method") != method:
                continue
            t = ref.get("observed_sec")
            if (not isinstance(t, (float, int)) or not isfinite(t) or not seg["start"] <= t < seg["end"]
                    or not ref.get("phrase") or ref["phrase"] not in seg["text"]
                    or not ref.get("source_frame_sha256") or not ref.get("video_sha256")):
                raise ValueError(f"Invalid reviewed source: {sid}")
            for w in ref["witnesses"]:
                other = segments.get(w["id"], {})
                if (other.get("scene_id") != seg["scene_id"] or not w["quote"] or
                        w["quote"] not in other["text"]):
                    raise ValueError(f"Stale witness: {sid}")
            aid = ref.get("mark_id")
            if not aid:
                continue  # Frame evidence exists, but no matching indexed ink object.
            m = marks.get(aid, {})
            if m.get("scene_id") != seg["scene_id"] or m.get("annotation_id") != ref["observation_id"]:
                raise ValueError(f"Stale annotation identity: {sid}, {aid}")
            grouped[sid, aid, method].append(ref)
    for (sid, aid, method), refs in grouped.items():
        auto = method == AUTO_METHOD
        yield sid, AUTO_RELATION if auto else RELATION, aid, dict(match_method=method, resolution_status="inferred",
            semantic_alignment="automatic_motion_and_speech" if auto else "original_frame_and_speech_review",
            scene_id=segments[sid]["scene_id"],
            annotation_id=refs[0]["observation_id"], references=[{k:r[k] for k in
                ("phrase","occurrence","target","kind","observed_sec","source_frame_sha256",
                 "index","point","word_start","word_end","repoint") if k in r} for r in refs])
