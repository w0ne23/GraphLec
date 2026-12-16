"""Optional local processing of deictic speech against original lecture frames."""

from importlib.util import find_spec
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def enabled(stem):
    if re.search(r"(?:^|[-_])L[123]$", stem, re.I):
        return False
    config = os.getenv("GRAPHLEC_GESTURE_DEIXIS", "auto").lower()
    if config in {"false", "off", "0"}:
        return False
    deps = [
        name
        for name in ("whisper", "rapidocr", "cv2", "onnxruntime")
        if find_spec(name) is None
    ]
    if deps:
        msg = "화면 지시 위치 분석에 필요한 패키지 없음: " + ", ".join(deps)
        from .motion_meaning import provider
        if config != "auto" or provider() != "off":
            raise RuntimeError(msg)
        print(msg + " (건너뜀)")
        return False
    return True


def publish_frames(refs, folder):
    # Source checkout: app/backend/pipeline. Container: /app/pipeline.
    backend = Path(__file__).resolve().parents[1]
    project = backend.parent.parent if backend.name == "backend" else backend
    root = Path(
        os.getenv("GRAPHLEC_REVIEWED_FRAME_ROOT")
        or project / "outputs" / "reviewed-screen-assets"
    )
    for r in refs:
        frame = r["frames"][1]
        raw = (folder / (str(frame["index"]) + ".jpg")).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != r["source_frame_sha256"] or frame["sec"] != r["observed_sec"]:
            raise ValueError("Stale motion frame")
        dest = root / r["video_sha256"] / (sha + ".jpg")
        dest.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            stream.write(raw)
        os.chmod(stream.name, 0o644)
        os.replace(stream.name, dest)


def run(data, video, slides, folder, language="ko"):
    from .gesture_timing import word_times
    from .gesture_motion import detect
    from .gesture_frames import capture
    from .gesture_local import resolve_local

    folder.mkdir(exist_ok=True, parents=True)
    segments = [
        s for sc in data["scenes"] for c in sc["contexts"] for s in c["segments"]
    ]
    times = word_times(video, folder, segments, language=language)
    screens = [scene for scene in data["scenes"] if scene.get("text_source") != "withheld"]
    tracks = capture(video, detect(video, screens, times, folder), folder)
    (folder / "capture.json").write_text(json.dumps(tracks, ensure_ascii=False))
    resolve_local(data, tracks, folder, slides)
    refs = [
        r
        for s in segments
        for r in s.get("deictic_screen", {}).get("automatic_references", [])
    ]
    publish_frames(refs, folder / "evidence")
    return dict(
        method=tracks["method"],
        video_sha256=tracks["video_sha256"],
        timing=times["model"],
        observations=len(refs),
        repoints=sum(r["repoint"] for r in refs),
    )
