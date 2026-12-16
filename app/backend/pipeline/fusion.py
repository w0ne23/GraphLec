"""
fusion.py — 멀티모달 강의 데이터 통합

입력:
  - by_scene.json       : 오디오 전사 + 강조 감지 (scene occurrence 단위)
  - slide_classified.json : 슬라이드 텍스트 + 시각 강조 + role 분류
  - annotation.json       : 강사 필기 annotation 이벤트

출력:
  - fused.json : scene 단위 통합 텍스트 + 강조 점수

사용법:
  python fusion.py
  python fusion.py --audio by_scene.json --classified slide_classified.json
                   --annotation annotation.json --output fused.json
"""

import json
import hashlib
import math
import re
import argparse
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

if __package__:
    from .ink_before_speech import PRECISE as PRECISE_ONSET_METHODS
    from .ink_growth import growth_during
else:  # Direct CLI invocation.
    from ink_before_speech import PRECISE as PRECISE_ONSET_METHODS
    from ink_growth import growth_during


# ============================================================================
#  설정
# ============================================================================

@dataclass
class Config:
    stem:            str  = "lecture"
    output_dir:      Path = Path("output")
    slides_dir:      Path = Path("output_slides")

    # 경로 — 직접 지정 시 우선, 없으면 __post_init__에서 config.output_paths()로 채움
    audio_path:          Path = field(default=None)
    classified_path:     Path = field(default=None)
    annotation_path:     Path = field(default=None)
    output_path:         Path = field(default=None)
    slide_metadata_path: Path = field(default=None)  # output_slides/metadata.json

    def __post_init__(self):
        try:
            from .config import output_paths
            paths = output_paths(self.stem, self.output_dir, self.slides_dir)
            if self.audio_path is None:
                self.audio_path = paths["by_scene"]
            if self.classified_path is None: self.classified_path = paths["classified"]
            if self.annotation_path is None: self.annotation_path = paths["annotation"]
            if self.output_path     is None: self.output_path     = paths["fused"]
        except ImportError:
            d, s = self.output_dir, self.stem
            if self.audio_path is None:
                self.audio_path = d / f"{s}_by_scene.json"
            if self.classified_path is None: self.classified_path = d / f"{s}_slide_classified.json"
            if self.annotation_path is None: self.annotation_path = d / f"{s}_annotation.json"
            if self.output_path     is None: self.output_path     = d / f"{s}_fused.json"
        if self.slide_metadata_path is None:
            self.slide_metadata_path = self.slides_dir / "metadata.json"

    # 강조 가중치
    W_AUDIO:    float = 0.8
    W_VISUAL:   float = 0.5
    W_ANNOT:    float = 1.0   # annotation 점수는 자체 배율이 크므로 1.0
    BOTH_BONUS: float = 1.3   # 오디오 + annotation 동시 감지 보너스
    AUDIO_SIGNAL_MAX: float = 10.0      # volume_score(5) + pitch_score(5)
    AUDIO_TOPIC_MAX: float = 60.0       # 20 keywords, 4개씩 5~1점
    AUDIO_IMPORTANCE_MAX: float = 9.0   # exam(5) + strong(3) + summary(1)

    # 시간 윈도우
    TIME_WINDOW_SEC:          float = 20.0  # 강조 합산용 annotation ↔ audio 매칭
    DEICTIC_WINDOW_BEFORE_SEC: float = 5.0  # Only explicitly named prior observations.

    # 키워드 필터
    MIN_KEYWORD_LEN: int = 2
    MIN_SLIDE_TEXT_LINE_LEN: int = 4  # 슬라이드 본문 라인 최소 길이 (불릿·번호 제외)
    SLIDE_TEXT_SCORE: float = 0.3     # 슬라이드 본문 등장 1회당 점수
    SLIDE_TEXT_REPEAT_MIN_COUNT: int = 2  # slide 강조 점수에는 2회 이상 반복된 본문 키워드만 반영
    STOPWORDS: frozenset = frozenset({
        # 조사·접속사
        "이", "그", "저", "은", "는", "가", "을", "를", "의", "에", "도",
        "와", "과", "하고", "이고", "이며", "그리고", "그래서", "하지만",
        "또한", "즉", "따라서", "그러나", "또는", "및",
        # 서술어
        "있습니다", "있어요", "합니다", "해요", "됩니다", "돼요",
        "입니다", "이에요", "이다", "한다", "된다",
        # 일반 명사·대명사
        "것", "거", "수", "때", "더", "많이", "같은", "이런", "그런",
        "시절", "이후", "전과", "앎",
        # 추상 메타 단어 (강의 구조어)
        "개념", "정의", "목표", "목적", "기능", "시작", "발전", "차이",
        "종류", "특징", "핵심", "단어", "강의", "내용", "설명", "이해",
        "개요", "소개", "정리", "비교", "분석", "예시", "문제",
        # 일반 동사·행위어
        "실행", "요청", "종료", "생각", "과정", "사용", "제공",
        "처리", "수행", "동작", "발생", "설치", "구현", "관련",
        # 영어 불용어
        "the", "a", "an", "is", "are", "was", "were", "to", "of", "in",
        "and", "or", "for", "with", "that", "this", "be", "by",
        "chapter",
    })


# ============================================================================
#  가중치 테이블
# ============================================================================

# 슬라이드 디자인 강조 타입 → 점수
SLIDE_EMPHASIS_WEIGHTS: dict[str, float] = {
    "color":     3.0,
    "highlight": 3.0,
    "bold":      2.0,
    "underline": 2.0,
    "box":       1.0,
    "callout":   1.0,
    "italic":    0.5,
    "other":     0.5,
}

# annotation 타입 → 점수
ANNOT_TYPE_WEIGHTS: dict[str, float] = {
    "circle":           3.0,
    "underline":        3.0,
    "bracket":          3.0,
    "arrow":            2.0,
    "handwritten_text": 2.0,  # handwritten_content != null 인 경우만
    "cross":            1.0,
    "other":            1.0,
}

# annotation confidence → 배율
ANNOT_CONFIDENCE_MULT: dict[str, float] = {
    "high":   1.0,
    "medium": 0.7,
    "low":    0.4,
}

ANNOTATION_PROVENANCE_FIELDS = (
    "printed_binding",
    "graph_annotation_id", "before_snapshot_path", "before_snapshot_timestamp_sec",
    "ink_growth_method", "ink_growth_intervals_sec", "ink_outline_shape",
    "forward_track_ids", "forward_group_fragments", "group_review_basis", "reviewed_ink_group",
    "screen_link","source_interval_review",
    "ink_onset_lo", "ink_onset_hi", "ink_onset_method", "ink_origin_x", "ink_origin_y",
    "annotation_id", "evidence_event_id", "evidence_identity_basis",
    "annotation_bbox", "target_bbox", "record_ids", "pixel_records", "track_ids",
    "first_seen_timestamp_sec", "source_snapshot_path", "source_snapshot_timestamp_sec",
    "source_annot_index", "source_annotation_index", "source_event_timestamp_sec", "source_annotation_path",
    "timing_basis", "transcript_source", "speech_interpretation", "speech_alignment",
    "writing_observation_range_sec", "score_contribution", "evidence_event_score",
    "evidence_event_observation_count", "evidence_scoring_method",
)

# Mention detection does not imply that the speaker is pointing at ink.
DEIXIS_POLICY = "onset_or_named_observation_v2"
_REFERENT_NOUN = r"행렬|그래프|화살표|그림|도표|수식|부분|내용|개념|코드|키워드|주소|영역|공간|변수|함수|도형|열|행|식|값|선|점|칸|표"
_PARTICLES = r"(?:에서부터|에다가|다가|에서도|에서|으로|부터|까지|에는|서는|처럼|다|만|를|을|에|로|서|는|은|도|와|과|가|이)*"
DEICTIC_PATTERNS = re.compile(
    r"(?<!\w)(?:(?P<manner>[이그저요고조]렇게(?:까지|만|도|요)?|[이그저요]런\s+식으로|"
    r"[이그저]와\s*같이|[이그저]처럼|[이그저요]만큼|like (?:this|that)|in (?:this|that) way)"
    r"|[이그저]\s+중(?:에서|에)|[이그저요]만한"
    r"|[이그저요](?:와|랑|하고)(?=\s+(?:요기|여기|거기|저기|[이그저요]거))"
    rf"|(?:[이그저요]\s+(?:(?P<noun>{_REFERENT_NOUN})|[A-Za-z_][A-Za-z_0-9]*)|[이그저요](?:것들?|거|게|건|걸|쪽)|여기|거기|저기|요기|얘|쟤|걔){_PARTICLES}"
    r"|[이그저]런|in this case|(?:this|that|these|those)\s+(?P<en_noun>rows?|columns?|matri(?:x|ces)|arrows?|graphs?|equations?|lines?|figures?)"
    r"|here|this one|that one)(?!\w)", re.I)

# ============================================================================
#  점수 계산 함수
# ============================================================================

def score_slide_emphasis(slide_emphasis_items: list[dict]) -> float:
    """slide_classified의 slide_emphasis 배열 → 시각 강조 점수."""
    total = 0.0
    for item in slide_emphasis_items:
        raw_type = item.get("type") or "other"
        types = raw_type if isinstance(raw_type, list) else [raw_type]
        seen: set[str] = set()
        for value in types:
            t = str(value or "other").lower()
            if t in seen:
                continue
            seen.add(t)
            total += SLIDE_EMPHASIS_WEIGHTS.get(t, SLIDE_EMPHASIS_WEIGHTS["other"])
    return round(total, 3)


def score_slide_text_repeat(emphasized_keywords: list[dict], cfg: Config) -> float:
    """슬라이드 본문에서 반복 등장한 키워드 점수만 slide-level 강조로 합산한다."""
    threshold = cfg.SLIDE_TEXT_SCORE * max(1, cfg.SLIDE_TEXT_REPEAT_MIN_COUNT)
    total = 0.0
    for item in emphasized_keywords:
        score = float(item.get("slide_text_score", 0.0) or 0.0)
        if score >= threshold:
            total += score
    return round(total, 3)


def _annotation_score(ann: dict) -> float:
    ann_type = (ann.get("type") or "other").lower()
    if ann_type == "handwritten_text" and not ann.get("handwritten_content"):
        return 0.0
    type_w = ANNOT_TYPE_WEIGHTS.get(ann_type, ANNOT_TYPE_WEIGHTS["other"])
    conf = (ann.get("confidence") or "low").lower()
    return round(type_w * ANNOT_CONFIDENCE_MULT.get(conf, ANNOT_CONFIDENCE_MULT["low"]), 3)


def score_annotation_emphasis(annotations: list[dict]) -> float:
    """Count each evidence event once, retaining the strongest observation."""
    return round(sum(a["score_contribution"] for a in annotate_evidence_scores(annotations)), 3)


def score_audio_emphasis(contexts: list[dict], cfg: Config) -> dict:
    """by_scene contexts 배열 → 오디오 강조 점수와 raw breakdown."""
    scored_contexts = []
    for ctx in contexts:
        detail = get_context_emphasis_detail(ctx)
        audio  = detail.get("audio")
        topic = detail.get("topic") or {}
        importance = detail.get("importance_keywords") or {}
        if not audio:
            continue
        signal_score = float(
            audio.get(
                "audio_signal_score",
                audio.get("std_based_score", audio.get("score", 0.0)),
            )
            or 0.0
        )
        topic_score = float(topic.get("topic_keyword_score", 0.0) or 0.0)
        importance_score = float(importance.get("score", 0.0) or 0.0)
        raw_score = signal_score + topic_score + importance_score
        norm = (
            min(signal_score, cfg.AUDIO_SIGNAL_MAX)
            + min(topic_score, cfg.AUDIO_TOPIC_MAX)
            + min(importance_score, cfg.AUDIO_IMPORTANCE_MAX)
        ) / (cfg.AUDIO_SIGNAL_MAX + cfg.AUDIO_TOPIC_MAX + cfg.AUDIO_IMPORTANCE_MAX)
        scored_contexts.append({
            "raw": raw_score,
            "norm": norm,
            "audio_signal_raw": signal_score,
            "topic_keyword_raw": topic_score,
            "importance_keyword_raw": importance_score,
        })
    if not scored_contexts:
        return {
            "raw": 0.0,
            "norm": 0.0,
            "audio_signal_raw": 0.0,
            "topic_keyword_raw": 0.0,
            "importance_keyword_raw": 0.0,
        }
    best = max(scored_contexts, key=lambda item: item["raw"])
    return {
        "raw": round(best["raw"], 3),
        "norm": round(best["norm"], 3),
        "audio_signal_raw": round(best["audio_signal_raw"], 3),
        "topic_keyword_raw": round(best["topic_keyword_raw"], 3),
        "importance_keyword_raw": round(best["importance_keyword_raw"], 3),
    }


def score_context_emphasis(ctx: dict, cfg: Config) -> dict:
    """Context 강조 점수: 내부 keyword 강조(topic/importance) + 음성 강조(pitch/volume)."""
    detail = get_context_emphasis_detail(ctx)
    audio = detail.get("audio") or {}
    topic = detail.get("topic") or {}
    importance = detail.get("importance_keywords") or {}

    signal_score = float(
        audio.get(
            "audio_signal_score",
            audio.get("std_based_score", audio.get("score", 0.0)),
        )
        or 0.0
    )
    topic_score = float(topic.get("topic_keyword_score", 0.0) or 0.0)
    importance_score = float(importance.get("score", 0.0) or 0.0)

    topic_norm = min(topic_score, cfg.AUDIO_TOPIC_MAX) / cfg.AUDIO_TOPIC_MAX
    importance_norm = min(importance_score, cfg.AUDIO_IMPORTANCE_MAX) / cfg.AUDIO_IMPORTANCE_MAX
    signal_norm = min(signal_score, cfg.AUDIO_SIGNAL_MAX) / cfg.AUDIO_SIGNAL_MAX

    keyword_score = round(topic_norm + importance_norm, 3)
    audio_score = round(cfg.W_AUDIO * signal_norm, 3)
    total = round(keyword_score + audio_score, 3)

    return {
        "keyword": keyword_score,
        "audio": audio_score,
        "total": total,
        "raw": {
            "topic_keyword": round(topic_score, 3),
            "importance_keyword": round(importance_score, 3),
            "audio_signal": round(signal_score, 3),
        },
    }


def get_context_emphasis_detail(ctx: dict) -> dict:
    """라벨 필드 없이 feature/detail 위치를 호환 조회한다."""
    return ctx.get("audio_emphasis") or ctx.get("emphasis_detail") or ctx.get("emphasis", {}).get("detail") or {}


def _merge_keyword_entries(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """여러 scene에서 나온 emphasized_keywords를 slide 단위로 합치되 slide 계열 신호만 남긴다."""
    merged: dict[str, dict] = {}
    for item in existing + incoming:
        kw = item.get("keyword")
        if not kw:
            continue
        sources = [s for s in item.get("sources", []) if s == "visual"]
        visual_score = float(item.get("visual_score", 0.0) or 0.0)
        slide_text_score = float(item.get("slide_text_score", 0.0) or 0.0)
        if not sources and visual_score == 0.0 and slide_text_score == 0.0:
            continue
        if kw not in merged:
            merged[kw] = {
                "keyword": kw,
                "sources": [],
                "visual_score": 0.0,
                "slide_text_score": 0.0,
            }
        entry = merged[kw]
        entry["sources"] = sorted(set(entry["sources"]) | set(sources))
        entry["visual_score"] = round(max(entry["visual_score"], visual_score), 3)
        entry["slide_text_score"] = round(max(entry["slide_text_score"], slide_text_score), 3)
    result = list(merged.values())
    result.sort(key=lambda x: (-len(x["sources"]), x["keyword"]))
    return result


def _append_unique(seq: list, value):
    if value is not None and value not in seq:
        seq.append(value)


# ============================================================================
#  키워드 추출 및 소스 태깅
# ============================================================================

def normalize_keyword(word: str) -> str:
    word = word.lower().strip()
    word = re.sub(r'[^\w가-힣a-z0-9]', '', word)
    word = re.sub(
        r'(은|는|이|가|을|를|의|에서|에게|에|로|으로|와|과|도|만|까지|부터|처럼|이란|란)$',
        '', word
    )
    return word.strip()


def _extract_content_words(text: str, min_len: int) -> list[str]:
    try:
        from .emphasis_keyword import extract_contiguous_content_words
    except ImportError:
        from emphasis_keyword import extract_contiguous_content_words
    return extract_contiguous_content_words(text, min_length=min_len)


def extract_keywords_from_text(text: str, stopwords: frozenset, min_len: int) -> set[str]:
    result = set()
    for word in _extract_content_words(text, min_len):
        kw = normalize_keyword(word)
        if len(kw) >= min_len and kw not in stopwords:
            result.add(kw)
    return result


def build_emphasized_keywords(
    audio_keywords: list[str],        # by_scene emphasis.keywords.all_keywords
    visual_keywords: list[str],        # slide_classified slide_emphasis[].text
    annotation_keywords: list[str],    # annotation target_content 토큰
    slide_text_keywords: list[str],    # slide_text 본문 라인 스캔 (4번째 소스)
    cfg: Config,
) -> list[dict]:
    """
    네 소스의 키워드를 통합, 소스 태깅.
      - audio / visual / annotation: 강조 신호 → sources 배열에 포함
      - slide_text: 본문 빈도 신호 → sources에 미포함, slide_text_score에만 누적
    같은 키워드가 여러 강조 소스에서 나오면 sources 배열에 모두 포함.
    """
    kw_map: dict[str, dict] = {}

    def add(kw: str, source: str, score_key: str, score_val: float):
        kw = normalize_keyword(kw)
        if not kw or len(kw) < cfg.MIN_KEYWORD_LEN or kw in cfg.STOPWORDS:
            return
        if kw not in kw_map:
            kw_map[kw] = {"keyword": kw, "sources": [], "audio_score": 0.0,
                          "visual_score": 0.0, "annotation_score": 0.0,
                          "slide_text_score": 0.0}
        entry = kw_map[kw]
        # slide_text는 sources에 포함하지 않음 (강조 신호가 아닌 본문 신호)
        if source != "slide_text" and source not in entry["sources"]:
            entry["sources"].append(source)
        entry[score_key] = round(entry[score_key] + score_val, 3)

    for kw in audio_keywords:
        add(kw, "audio", "audio_score", 1.0)

    for kw in visual_keywords:
        add(kw, "visual", "visual_score", 1.0)

    for kw in annotation_keywords:
        add(kw, "annotation", "annotation_score", 1.0)

    for kw in slide_text_keywords:
        add(kw, "slide_text", "slide_text_score", cfg.SLIDE_TEXT_SCORE)

    # sources 리스트 정렬 (재현성)
    result = []
    for entry in kw_map.values():
        entry["sources"] = sorted(entry["sources"])
        result.append(entry)

    # 소스 수 내림차순, 알파벳 오름차순 정렬
    result.sort(key=lambda x: (-len(x["sources"]), x["keyword"]))
    return result


# ============================================================================
#  annotation 인덱싱
# ============================================================================

def finite_annotation_time(value) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def annotation_record_ids(annotation: dict) -> list[str]:
    ids = annotation.get("record_ids")
    if not isinstance(ids, list) or not ids:
        ids = [r.get("record_id") for r in annotation.get("pixel_records", []) or []
               if isinstance(r, dict)]
    return sorted({rid for rid in ids if isinstance(rid, str) and rid})


def _provenance_id(prefix: str, data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return f"{prefix}/{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"


def with_annotation_provenance(ann: dict, source: Optional[dict] = None) -> dict:
    """Separate snapshot identity from evidence identity; never merge on text alone."""
    source = source or {}
    result = dict(ann)
    for key, source_key in (("source_annot_index", "annot_index"),
                            ("source_annotation_index", "annotation_index"),
                            ("source_event_timestamp_sec", "timestamp_sec"),
                            ("source_annotation_path", "annot_path")):
        if key not in result and source.get(source_key) is not None:
            result[key] = source[source_key]
    scope = ann.get("source_slide_number", source.get("slide_number", ann.get("slide_id")))
    identity = {key: ann.get(key) for key in
                ("type", "target_content", "handwritten_content", "annotation_bbox")}
    identity["slide"] = scope
    records = annotation_record_ids(ann)
    raw_tracks = ann.get("track_ids")
    tracks = sorted({t for t in raw_tracks if isinstance(t, str) and t}) if isinstance(raw_tracks, list) else []
    if records:
        result["record_ids"] = records
        identity["record_ids"] = records
        basis = "record_ids_and_annotation"
    elif tracks:
        identity["track_ids"] = tracks
        basis = "track_ids_and_annotation"
    elif ann.get("annotation_id"):
        identity = {"slide": scope, "annotation_id": ann["annotation_id"]}
        basis = "annotation_id"
    else:
        basis = "observation_only"

    if not result.get("annotation_id"):
        observation = {**identity, **{key: result.get(key) for key in (
            "timestamp_sec", "first_seen_timestamp_sec", "source_snapshot_path",
            "source_snapshot_timestamp_sec", "source_annot_index",
            "source_annotation_index", "source_event_timestamp_sec", "source_annotation_path",
        )}}
        if basis == "observation_only":
            observation["scene_id"] = result.get("scene_id")
        result["annotation_id"] = _provenance_id("annotation_observation", observation)
    if not result.get("evidence_event_id"):
        # No lifecycle/explicit ID means there is no evidence for cross-observation dedup.
        if basis != "observation_only":
            result["evidence_event_id"] = _provenance_id("annotation_event", identity)
        else:
            result["evidence_event_id"] = result["annotation_id"]
    else:
        basis = "provided_evidence_event_id"
    result.setdefault("evidence_identity_basis", basis)
    return result


def annotate_evidence_scores(annotations: list[dict]) -> list[dict]:
    result = []
    for index, ann in enumerate(annotations):
        source = {"annotation_index": index} if not (
            ann.get("annotation_id") or annotation_record_ids(ann) or ann.get("track_ids")
        ) else None
        result.append(with_annotation_provenance(ann, source))
    groups: dict[tuple, list[int]] = {}
    for index, ann in enumerate(result):
        ann["score"] = finite_annotation_time(ann.get("score", _annotation_score(ann))) or 0.0
        key = (ann.get("slide_id", ann.get("source_slide_number")), ann["evidence_event_id"])
        if ann["evidence_identity_basis"] == "observation_only":
            key = ("unproven", index)
        groups.setdefault(key, []).append(index)
    for indices in groups.values():
        winner = min(indices, key=lambda i: (-result[i]["score"], result[i]["annotation_id"]))
        score = result[winner]["score"]
        for index in indices:
            result[index].update(
                score_contribution=score if index == winner else 0.0,
                evidence_event_score=score,
                evidence_event_observation_count=len(indices),
                evidence_scoring_method="max_per_evidence_event",
            )
    return result


def build_annotation_index(annotation_data: list[dict]) -> dict[int, list[dict]]:
    """
    logical slide_number → annotation 이벤트 리스트 인덱스.
    annotation.json은 annotation 이벤트(annot_index별) 배열이므로
    같은 논리 슬라이드에 여러 scene 이벤트가 있을 수 있음.
    """
    index: dict[int, list[dict]] = {}
    for event in annotation_data:
        sid = event.get("slide_number")
        if sid is None:
            continue
        if sid not in index:
            index[sid] = []
        index[sid].append(event)
    return index


def _annotation_timestamp(event: dict, ann: Optional[dict] = None) -> Optional[float]:
    if ann:
        for key in ("first_seen_timestamp_sec", "timestamp_sec"):
            if ann.get(key) is not None:
                return finite_annotation_time(ann[key])
    if event.get("timestamp_sec") is not None:
        return finite_annotation_time(event["timestamp_sec"])
    return None


def filter_annotation_events_for_scene(
    events: list[dict],
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> list[dict]:
    """논리 슬라이드에 묶인 annotation 중 현재 scene 시간대의 이벤트만 남긴다."""
    start, end = finite_annotation_time(start_sec), finite_annotation_time(end_sec)
    if start is None or end is None or end < start:
        return copy_annotation_events(events)

    filtered: list[dict] = []
    for event in events:
        event_ts = _annotation_timestamp(event)
        anns = event.get("annotations")
        if isinstance(anns, list):
            kept_annotations = []
            for index, ann in enumerate(anns):
                ann_ts = _annotation_timestamp(event, ann)
                if ann_ts is None or start <= ann_ts <= end:
                    kept_annotations.append({"source_annotation_index": index, **ann})
            if kept_annotations or event_ts is None or start <= event_ts <= end:
                event_copy = json.loads(json.dumps(event))
                event_copy["annotations"] = kept_annotations
                filtered.append(event_copy)
            continue
        if event_ts is None or start <= event_ts <= end:
            filtered.append(json.loads(json.dumps(event)))
    return filtered


def flatten_annotations_for_slide(events: list[dict]) -> list[dict]:
    """
    슬라이드의 annotation 이벤트 리스트 → 개별 annotation 목록 (timestamp 포함).
    """
    result = []
    for event in events:
        for index, ann in enumerate(event.get("annotations", [])):
            record = with_annotation_provenance({
                **ann,
                "source_slide_number": event.get("slide_number", event.get("source_slide_number", ann.get("source_slide_number"))),
                "timestamp_sec": _annotation_timestamp(event, ann),
            }, {**event, "annotation_index": index})
            # The shared pixel track can start with the text, before the
            # surrounding shape exists. Keep its raw ID and capture metadata.
            if ann.get("ink_outline_shape") and ann.get("ink_onset_method") == "nested_ink_growth_v1":
                record["timestamp_sec"] = ann["source_snapshot_timestamp_sec"]
            result.append(record)
    return result


def copy_annotation_events(events: list[dict]) -> list[dict]:
    """fusion 결과에 실을 수 있도록 annotation 이벤트를 그대로 복사."""
    return json.loads(json.dumps(events))


def attach_scene_to_annotation_events(
    events: list[dict],
    scene_id: str,
    scene_number,
    scene_index,
) -> list[dict]:
    """scene에 실리는 annotation 이벤트에 scene 출처를 명시한다."""
    result = copy_annotation_events(events)
    for event in result:
        if "slide_number" in event:
            event["source_slide_number"] = event.pop("slide_number")
        event["scene_id"] = scene_id
        event["scene_number"] = scene_number
        event["scene_index"] = scene_index
    return result


def attach_scene_to_flat_annotations(
    annotations: list[dict],
    scene_id: str,
    scene_number,
    scene_index,
    slide_number,
) -> list[dict]:
    """flatten annotation에도 scene/slide 출처를 붙인다."""
    result = copy_annotation_events(annotations)
    for ann in result:
        ann["scene_id"] = scene_id
        ann["scene_number"] = scene_number
        ann["scene_index"] = scene_index
        ann["source_slide_number"] = slide_number
    return result


def extract_slide_summary(events: list[dict]) -> str:
    """annotation 이벤트들에서 첫 번째 유효한 slide_summary를 반환."""
    for event in events:
        summary = str(event.get("slide_summary") or "").strip()
        if summary:
            return summary
    return ""


def build_annotation_highlights_summary(annotations: list[dict]) -> str:
    """
    개별 annotation 목록을 사람이 읽기 쉬운 짧은 요약 문장으로 변환.
    annotation.json의 slide_summary를 보완하는 구조화 요약이다.
    """
    if not annotations:
        return ""

    targets: list[str] = []
    target_seen: set[str] = set()
    type_seen: list[str] = []
    for ann in annotations:
        ann_type = str(ann.get("type") or "other").strip()
        if ann_type and ann_type not in type_seen:
            type_seen.append(ann_type)

        target = str(
            ann.get("target_content")
            or ann.get("handwritten_content")
            or ""
        ).strip()
        if target and target not in target_seen:
            target_seen.add(target)
            targets.append(target)

    if targets:
        preview = ", ".join(targets[:5])
        if len(targets) > 5:
            preview += f" 외 {len(targets) - 5}개"
    else:
        preview = "명시적 텍스트 대상 없음"

    type_preview = ", ".join(type_seen[:5]) if type_seen else "other"
    return (
        f"강조 표시는 총 {len(annotations)}개이며, "
        f"주요 대상은 {preview}이다. "
        f"표시 유형은 {type_preview}가 포함된다."
    )


# ============================================================================
#  지시어 매칭
# ============================================================================

def _names_mark(text, label, mentions):
    """Independent lexical cue, not a word copied from a VLM's speech interpretation."""
    if len(mentions) != 1 or not isinstance(label, str) or len(label.strip()) < 2 or not re.search(r"[^\W\d_]", label):
        return False
    if re.fullmatch(_REFERENT_NOUN, label.strip()) or DEICTIC_PATTERNS.fullmatch(label.strip()):
        return False
    name = r"\s+".join(map(re.escape, label.split()))
    # A noun elsewhere in a long utterance need not be what its pronoun refers to.
    lead = r"(?:여기|거기|저기|요기|이|그|저|이쪽|그쪽|this|that|here)\s+"
    return bool(re.match(lead + name + _PARTICLES + r"(?!\w)", text[mentions[0].start():], re.I))


def find_deictic_target(
    seg_start: float,
    seg_text: str,
    slide_annotations: list[dict],
    cfg: Config,
    seg_end: Optional[float] = None,
    *,
    competing_intervals=(),
    mentions=None,
) -> Optional[dict]:
    """Find supported candidate marks, never choose a referent by distance to a snapshot."""
    if mentions is None:
        mentions = list(DEICTIC_PATTERNS.finditer(seg_text))
    if not mentions or not slide_annotations:
        return None
    seg_start = finite_annotation_time(seg_start)
    end = finite_annotation_time(seg_end)
    if seg_start is None or end is None or end <= seg_start:
        return None
    t_low = seg_start - cfg.DEICTIC_WINDOW_BEFORE_SEC
    typed = [m for m in mentions if m['noun'] or m['en_noun']]
    noun = (typed[0]['noun'] or typed[0]['en_noun']) if len(typed) == 1 else None
    noun_pattern = re.compile(r"(?<![\w])" + re.escape(noun) + _PARTICLES + r"(?!\w)", re.I) if noun else None

    candidates = []
    for ann in slide_annotations:
        observed = finite_annotation_time(ann.get("timestamp_sec"))
        if observed is None:
            continue
        lo = finite_annotation_time(ann.get("ink_onset_lo"))
        hi = finite_annotation_time(ann.get("ink_onset_hi"))
        bounded = lo is not None and hi is not None and lo < hi
        precise = bounded and ann.get("ink_onset_method") in PRECISE_ONSET_METHODS and hi-lo <= .500001
        if bounded and lo >= end:
            continue
        new_stroke = bool(precise and seg_start <= lo < hi < end
                          and not any(a < hi and lo < b for a, b in competing_intervals))
        growth = growth_during(ann, seg_start, end, competing_intervals)
        # A sampled image later than the utterance can show an earlier stroke.
        # Conversely, a sample taken during speech can show old ink.
        prior_at = max((t for t in (observed, hi if precise else None)
                        if t is not None and t_low <= t < seg_start), default=None)
        if not (new_stroke or growth) and prior_at is None and not seg_start <= observed < end:
            continue
        labels = [s for s in (ann.get("handwritten_content"), ann.get("target_content")) if s]
        named = any(_names_mark(seg_text, s, mentions) for s in labels)
        if new_stroke:
            basis, evidence_time = "onset_during_utterance", hi
        elif growth:
            basis, evidence_time = "growth_during_utterance", growth[1]
        elif named and prior_at is not None and (not bounded or hi < seg_start):
            basis, evidence_time = "previous_mark_explicitly_named", prior_at
        elif named and seg_start <= observed < end:
            basis, evidence_time = "named_observation_only", observed
        else:
            continue
        ann = with_annotation_provenance(ann)
        candidates.append({
            "annotation_id": ann["annotation_id"],
            "evidence_event_id": ann["evidence_event_id"],
            "record_ids": annotation_record_ids(ann),
            "target_content": ann.get("target_content"),
            "handwritten_content": ann.get("handwritten_content"),
            "annotation_type": ann.get("type"),
            "bbox": ann.get("target_bbox") or ann.get("annotation_bbox") or ann.get("bbox"),
            "timestamp_sec": observed,
            "confidence": ann.get("confidence"),
            "confidence_basis": "annotation_detection_not_reference_resolution",
            "match_method": basis,
            "evidence_time_sec": evidence_time,
            "ink_onset_lo": lo, "ink_onset_hi": hi, "ink_onset_method": ann.get("ink_onset_method"),
            "lexical_support": ("explicit_name" if named else "referent_type" if noun_pattern and
                                any(noun_pattern.search(label) for label in labels) else None),
            "semantic_alignment": "unverified",
            "offset_from_segment_start_sec": round(observed - seg_start, 6),
            "new_stroke_during_speech": new_stroke,
            **({"observed_growth_interval_sec": growth} if growth else {}),
        })
    if not candidates:
        return None

    support_order = {"explicit_name": 0, "referent_type": 1, None: 2}
    candidates.sort(key=lambda a: (support_order[a["lexical_support"]], not a["new_stroke_during_speech"],
                                   a["evidence_time_sec"], a["annotation_id"]))
    target = {
        "policy": ("onset_growth_or_named_observation_v3" if any(c.get("observed_growth_interval_sec")
                   for c in candidates) else DEIXIS_POLICY),
        "semantic_alignment": "unverified",
        "reference_scope": "utterance_not_word",
        "manner_only": all(m["manner"] for m in mentions),
        "resolution_status": "candidate" if len(candidates) == 1 else "ambiguous",
        "candidate_count": len(candidates),
        "candidates": candidates,
        "mentions": [m.group() for m in mentions],
    }
    if noun_pattern:
        matching = [c for c in candidates if any(noun_pattern.search(label) for label in
                    (c["target_content"], c["handwritten_content"]) if label)]
        if len(matching) == 1 and matching[0]["new_stroke_during_speech"] and matching[0]["bbox"]:
            c = matching[0]
            target["resolution_status"] = "inferred"
            target["grounded_referent"] = dict(mention=typed[0].group(), target_content=c["target_content"] or c["handwritten_content"],
                annotation_id=c["annotation_id"], bbox=c["bbox"], basis="unique_typed_target_and_new_stroke", status="inferred")
    return target


def annotate_scene_deixis(scene, cfg):
    segments = [seg for context in scene.get("contexts", []) for seg in context["segments"]]
    if __package__:
        from . import contextual_deixis
    else:
        import contextual_deixis
    previous = {s["segment_id"]:ref for s in segments if s.get("segment_id")
                and (ref := (s.get("deictic_target") or {}).get("grounded_referent"))
                and ref.get("basis")==contextual_deixis.BASIS}
    intervals = [(s, finite_annotation_time(s["start"]), finite_annotation_time(s["end"])) for s in segments]
    for seg, start, end in intervals:
        mentions = list(DEICTIC_PATTERNS.finditer(seg["text"]))
        seg["deictic_mentions"] = [m.group() for m in mentions]
        overlaps = [(a,b) for other,a,b in intervals if other is not seg and a is not None and b is not None
                    and start is not None and end is not None and a < b and a < end and start < b] if mentions else []
        seg["deictic_target"] = find_deictic_target(start, seg["text"], scene.get("annotations_summary", []),
                                                   cfg, end, competing_intervals=overlaps, mentions=mentions)
    contextual_deixis.restore(scene, previous)


# ============================================================================
#  both_bonus 계산
# ============================================================================

def calc_both_bonus(
    audio_score: float,
    annot_score: float,
    annotation_timestamps: list[float],
    audio_contexts: list[dict],
    cfg: Config,
) -> float:
    """
    오디오 강조 구간과 annotation 타임스탬프가 TIME_WINDOW_SEC 내에 겹치면 BOTH_BONUS 부여.
    """
    if audio_score == 0.0 or annot_score == 0.0:
        return 0.0

    for ctx in audio_contexts:
        detail = get_context_emphasis_detail(ctx)
        audio = detail.get("audio") or {}
        score = audio.get("std_based_score", audio.get("score", 0))
        if not score:
            continue
        ctx_start = ctx["start"]
        for ts in annotation_timestamps:
            if abs(ctx_start - ts) <= cfg.TIME_WINDOW_SEC:
                return cfg.BOTH_BONUS

    return 0.0


# ============================================================================
#  메인 퓨전 로직
# ============================================================================

def run_fusion(cfg: Config) -> dict:
    # ── 데이터 로드 ──────────────────────────────────────────────────────────
    with open(cfg.audio_path,      encoding="utf-8") as f:
        audio_data = json.load(f)
    with open(cfg.classified_path, encoding="utf-8") as f:
        classified_data = json.load(f)
    with open(cfg.annotation_path, encoding="utf-8") as f:
        annotation_data = json.load(f)

    audio_slides      = audio_data["scenes"]
    classified_slides = classified_data["scenes"]
    annot_index       = build_annotation_index(annotation_data)

    # audio를 scene_index 기준으로 인덱싱
    audio_index: dict[int, dict] = {
        s.get("scene_index"): s
        for s in audio_slides
        if s.get("scene_index") is not None
    }

    # classified를 slide_id 기준으로 인덱싱
    classified_index: dict[str, dict] = {s["slide_id"]: s for s in classified_slides}

    print(f"로드 완료: audio {len(audio_slides)}개, "
          f"classified {len(classified_slides)}개, "
          f"annotation events {len(annotation_data)}개")

    fused_scenes = []
    slide_records: dict[str, dict] = {}
    _seg_idx = 0

    for cl_slide in classified_slides:
        slide_id  = cl_slide["slide_id"]
        slide_num = cl_slide["slide_number"]
        scene_num = cl_slide.get("scene_number", cl_slide.get("scene_index", slide_num))
        scene_label = int(scene_num) if isinstance(scene_num, int) else int(slide_num)

        # audio scene 매핑
        au_slide = audio_index.get(scene_num)

        # annotation 이벤트 (논리 슬라이드로 찾고, 현재 scene 시간대로 좁힘)
        annot_events_all = annot_index.get(slide_num, [])
        annot_events = filter_annotation_events_for_scene(
            annot_events_all,
            au_slide.get("start_sec") if au_slide else None,
            au_slide.get("end_sec") if au_slide else None,
        )
        flat_annots    = annotate_evidence_scores(flatten_annotations_for_slide(annot_events))
        annot_ts_list  = [a["timestamp_sec"] for a in flat_annots if a.get("timestamp_sec")]
        slide_summary  = extract_slide_summary(annot_events)

        # ── 강조 점수 계산 ───────────────────────────────────────────────────
        visual_score = score_slide_emphasis(cl_slide.get("slide_emphasis", []))
        annot_score  = score_annotation_emphasis(flat_annots)
        audio_score  = score_audio_emphasis(au_slide["contexts"] if au_slide else [], cfg)

        # ── 강조 키워드 수집 ─────────────────────────────────────────────────
        audio_kws: list[str] = []
        if au_slide:
            for ctx in au_slide["contexts"]:
                detail = get_context_emphasis_detail(ctx)
                kws    = detail.get("keywords", {}).get("all_keywords", [])
                if not kws:
                    kws = (detail.get("topic") or {}).get("keywords", [])
                audio_kws.extend(kws)

        visual_kws: list[str] = []
        for item in cl_slide.get("slide_emphasis", []):
            txt = item.get("text", "")
            if txt:
                visual_kws.extend(extract_keywords_from_text(txt, cfg.STOPWORDS, cfg.MIN_KEYWORD_LEN))

        annot_kws: list[str] = []
        for ann in flat_annots:
            if ann["score_contribution"] <= 0:
                continue
            tc = ann.get("target_content", "")
            if tc:
                annot_kws.extend(extract_keywords_from_text(tc, cfg.STOPWORDS, cfg.MIN_KEYWORD_LEN))

        # 4번째 소스: 슬라이드 본문 라인 단위 스캔
        # 강조 신호 없이도 슬라이드에 반복 등장하는 핵심 개념 포착
        # Kiwi 기반 내용어 추출: 공백/기호 없이 붙어 있던 명사열만 복합어로 수집
        slide_text_kws: list[str] = []
        for line in cl_slide.get("t1", "").splitlines():
            line = line.strip()
            if len(line) < cfg.MIN_SLIDE_TEXT_LINE_LEN:
                continue  # 불릿(•, □), 번호(1.), 짧은 기호 제외

            slide_text_kws.extend(
                extract_keywords_from_text(line, cfg.STOPWORDS, cfg.MIN_KEYWORD_LEN)
            )

        emphasized_keywords = build_emphasized_keywords(
            audio_kws, visual_kws, annot_kws, slide_text_kws, cfg
        )

        # ── contexts + segments (지시어 매칭 포함) ──────────────────────────
        fused_contexts = []
        if au_slide:
            for ctx in au_slide["contexts"]:
                detail   = get_context_emphasis_detail(ctx)
                audio_emphasis = ctx.get("audio_emphasis") or {
                    key: detail.get(key)
                    for key in ("audio", "importance_keywords", "topic")
                    if detail.get(key) is not None
                }
                stressed = int(ctx.get("detection_count", 0) or 0) > 0
                context_emphasis_score = score_context_emphasis(ctx, cfg)

                fused_segs = []
                for seg in ctx.get("segments", []):
                    seg_audio_emphasis = seg.get("audio_emphasis") or audio_emphasis
                    fused_segs.append({
                        "segment_id":     f"segment/{_seg_idx:04d}",
                        "start":          seg["start"],
                        "end":            seg["end"],
                        "text":           seg["text"],
                        "stressed":       seg.get("stressed", stressed),
                        "audio_scope":    seg.get("audio_scope", "context"),
                        "audio_emphasis": seg_audio_emphasis,
                    })
                    _seg_idx += 1

                fused_contexts.append({
                    "context_index": ctx["context_index"],
                    "start":         ctx["start"],
                    "end":           ctx["end"],
                    "text":          ctx["text"],
                    "stressed":      stressed,
                    "audio_emphasis": audio_emphasis,
                    "emphasis_score": context_emphasis_score,
                    "segments":      fused_segs,
                })

        # ── annotation 요약 ──────────────────────────────────────────────────
        annotations_summary = []
        for ann in flat_annots:
            annotations_summary.append({
                "type":            ann.get("type"),
                "target_content":  ann.get("target_content"),
                "handwritten_content": ann.get("handwritten_content"),
                "score":           ann["score"],
                "confidence":      ann.get("confidence"),
                "timestamp_sec":   ann.get("timestamp_sec"),
                "bbox":            ann.get("target_bbox") or ann.get("annotation_bbox"),
                **{key: ann[key] for key in ANNOTATION_PROVENANCE_FIELDS if key in ann},
            })
        annotation_highlights_summary = build_annotation_highlights_summary(annotations_summary)

        scene_id = cl_slide.get("scene_id", f"scene/{scene_label:04d}")
        scene_index = cl_slide.get("scene_index", scene_num)
        start_sec = au_slide["start_sec"] if au_slide else None
        end_sec = au_slide["end_sec"] if au_slide else None
        annotation_events = attach_scene_to_annotation_events(
            annot_events,
            scene_id,
            scene_num,
            scene_index,
        )
        scene_flat_annots = attach_scene_to_flat_annotations(
            flat_annots,
            scene_id,
            scene_num,
            scene_index,
            slide_num,
        )
        slide_emphasis_score = {
            "visual":     round(cfg.W_VISUAL * visual_score, 3),
            "text_repeat": 0.0,
        }
        slide_emphasis_score["total"] = round(
            slide_emphasis_score["visual"] + slide_emphasis_score["text_repeat"],
            3,
        )
        context_emphasis_total = round(
            sum((ctx.get("emphasis_score") or {}).get("total", 0.0) for ctx in fused_contexts),
            3,
        )
        scene_annotation_score = round(cfg.W_ANNOT * annot_score, 3)
        scene_emphasis_score = {
            "context": context_emphasis_total,
            "annotation": scene_annotation_score,
            "total": round(context_emphasis_total + scene_annotation_score, 3),
        }

        # ── slide 저장소 구성 ────────────────────────────────────────────────
        if slide_id not in slide_records:
            slide_records[slide_id] = {
                "slide_id":     slide_id,
                "slide_number": slide_num,
                "slide_canonical_number": cl_slide.get("slide_canonical_number", slide_num),
                "representative_scene_number": cl_slide.get("representative_scene_number", slide_num),
                "title":        cl_slide.get("title", ""),
                "slide_text":   cl_slide.get("t1", ""),
                "t1_structure": cl_slide.get("t1_structure"),
                "visual_assets": cl_slide.get("visual_assets", []),
                "slide_type":   cl_slide.get("slide_type", "text"),
                "slide_topic_keywords": cl_slide.get("slide_topic_keywords", []),
                "slide_topic_keyword_scores": cl_slide.get("slide_topic_keyword_scores", {}),
                "slide_topic_keyword_score": cl_slide.get("slide_topic_keyword_score", 0),
                "slide_topic_total_count_sum": cl_slide.get("slide_topic_total_count_sum", 0),
                "scene_ids": [],
                "scene_numbers": [],
                "scene_indexes": [],
                "emphasis_score": {
                    "visual": 0.0,
                    "text_repeat": 0.0,
                    "total": 0.0,
                },
                "emphasized_keywords": [],
            }

        slide_record = slide_records[slide_id]
        _append_unique(slide_record["scene_ids"], scene_id)
        _append_unique(slide_record["scene_numbers"], scene_num)
        _append_unique(slide_record["scene_indexes"], scene_index)
        slide_record["emphasized_keywords"] = _merge_keyword_entries(
            slide_record["emphasized_keywords"],
            emphasized_keywords,
        )
        slide_visual_score = max(
            float((slide_record.get("emphasis_score") or {}).get("visual", 0.0) or 0.0),
            slide_emphasis_score["visual"],
        )
        slide_text_repeat_score = score_slide_text_repeat(slide_record["emphasized_keywords"], cfg)
        slide_record["emphasis_score"] = {
            "visual": round(slide_visual_score, 3),
            "text_repeat": slide_text_repeat_score,
            "total": round(slide_visual_score + slide_text_repeat_score, 3),
        }

        # ── scene 통합 ───────────────────────────────────────────────────────
        fused_scene = {
            "scene_id":     scene_id,
            "scene_number": scene_num,
            "scene_index": scene_index,
            "start_sec":    start_sec,
            "end_sec":      end_sec,
            "role":         cl_slide.get("role"),
            "slide_id":     slide_id,
            "slide_number": slide_num,
            "slide_canonical_number": cl_slide.get("slide_canonical_number", slide_num),
            "slide_visit_order": cl_slide.get("slide_visit_order", 1),
            "slide_is_revisit": cl_slide.get("slide_is_revisit", False),
            "representative_scene_number": cl_slide.get("representative_scene_number", slide_num),
            "text_source": cl_slide.get("text_source"),
            "base_ink": cl_slide.get("base_ink", "uncertain"),
            "title":        cl_slide.get("title", ""),
            "slide_text":   cl_slide.get("t1", ""),
            "t1_structure": cl_slide.get("t1_structure", ""),
            "visual_assets": cl_slide.get("visual_assets", []),
            "slide_type":   cl_slide.get("slide_type", "text"),
            "emphasis_score": scene_emphasis_score,
            "slide_summary": slide_summary,
            "emphasized_keywords": emphasized_keywords,
            "annotation_highlights_summary": annotation_highlights_summary,
            "annotation": annotation_events,
            "annotation_events": annotation_events,
            "annotation_flat": scene_flat_annots,
            "annotations": scene_flat_annots,
            "annotations_summary": annotations_summary,
            "contexts":            fused_contexts,
        }

        annotate_scene_deixis(fused_scene, cfg)
        fused_scenes.append(fused_scene)
        print(f"  scene_{scene_label:03d} / {slide_id} | role={cl_slide.get('role'):12s} | "
              f"total={scene_emphasis_score['total']:.2f} "
              f"(ctx={context_emphasis_total:.2f} ann={scene_annotation_score:.2f} "
              f"slide_vis={slide_emphasis_score['total']:.2f} aud_best={audio_score['norm']:.2f})")

    # ── 출력 ─────────────────────────────────────────────────────────────────
    fused_slides = sorted(
        slide_records.values(),
        key=lambda slide: (
            slide.get("slide_number") is None,
            slide.get("slide_number") or 0,
            slide.get("slide_id") or "",
        ),
    )
    logical_slide_count = len(fused_slides)

    output = {
        "metadata": {
            "total_scenes": len(fused_scenes),
            "transcript_source": audio_data.get("transcript_source", "unknown"),
            "audio_scope": audio_data.get("audio_scope", "unknown"),
            "slide_extraction": {key: value for key, value in classified_data.get("metadata", {}).items()
                                 if key in ("source_policy", "base_sha256", "capture_sha256", "withheld_print",
                                            "prompt_sha256", "model", "provider", "language")},
            "deixis_policy": DEIXIS_POLICY,
            "total_slides": logical_slide_count,
            "source_files": {
                "audio":      str(cfg.audio_path),
                "classified": str(cfg.classified_path),
                "annotation": str(cfg.annotation_path),
            },
            "fusion_weights": {
                "W_AUDIO":                    cfg.W_AUDIO,
                "W_VISUAL":                   cfg.W_VISUAL,
                "W_ANNOT":                    cfg.W_ANNOT,
                "BOTH_BONUS":                 cfg.BOTH_BONUS,
                "AUDIO_SIGNAL_MAX":            cfg.AUDIO_SIGNAL_MAX,
                "AUDIO_TOPIC_MAX":             cfg.AUDIO_TOPIC_MAX,
                "AUDIO_IMPORTANCE_MAX":        cfg.AUDIO_IMPORTANCE_MAX,
                "TIME_WINDOW_SEC":            cfg.TIME_WINDOW_SEC,
                "DEICTIC_WINDOW_BEFORE_SEC":  cfg.DEICTIC_WINDOW_BEFORE_SEC,
            },
        },
        "slides": fused_slides,
        "scenes": fused_scenes,
    }

    return output


# ============================================================================
#  엔트리포인트
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="멀티모달 강의 데이터 퓨전",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--stem", required=True,
                        help="강의 파일 stem (예: os1-1). 경로는 config.output_paths()로 자동 완성됨")
    parser.add_argument("--output_dir", default="output",      help="출력 디렉토리 (기본: output)")
    parser.add_argument("--slides_dir", default="output_slides",help="슬라이드 디렉토리 (기본: output_slides)")
    args = parser.parse_args()

    cfg = Config(
        stem       = args.stem,
        output_dir = Path(args.output_dir),
        slides_dir = Path(args.slides_dir),
    )

    for p, label in [
        (cfg.audio_path,      "audio"),
        (cfg.classified_path, "classified"),
        (cfg.annotation_path, "annotation"),
    ]:
        if not p.exists():
            print(f"❌ {label} 파일 없음: {p}")
            return

    print("\n" + "="*60)
    print("🔀 멀티모달 퓨전 시작")
    print("="*60)

    start = time.time()
    output = run_fusion(cfg)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start
    total_kw = sum(len(s.get("emphasized_keywords", [])) for s in output.get("slides", []))
    total_deictic = sum(
        1
        for s in output["scenes"]
        for ctx in s["contexts"]
        for seg in ctx["segments"]
        if seg.get("deictic_target")
    )

    print("\n" + "="*60)
    print("✅ 완료")
    print("="*60)
    print(f"  scene          : {output['metadata']['total_scenes']}개")
    print(f"  slide          : {output['metadata']['total_slides']}개")
    print(f"  강조 키워드    : {total_kw}개")
    print(f"  지시어 매칭    : {total_deictic}개")
    print(f"  처리 시간      : {elapsed:.2f}초")
    print(f"  출력 파일      : {cfg.output_path}")


if __name__ == "__main__":
    main()
