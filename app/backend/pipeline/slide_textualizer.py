"""
슬라이드 텍스트화 파이프라인 (Stage 1)

슬라이드 이미지 내의 텍스트, 다이어그램, 표 등 시각 요소를
VLM으로 텍스트로 변환합니다.

Input:
  - output_slides/ 폴더: slide_extractor.py 출력 디렉토리
    ├── scene_001_base.jpg         ← 인쇄 문자 및 시각 구조
    ├── scene_001_annot_01.jpg
    ├── scene_001_annot_NN.jpg     ← 교수 필기/강조 프레임
    ├── metadata.json
    └── ...

  재방문은 최초 기준 화면을 공유하고 필기 프레임은 별도 처리한다.

Output:
  - slide_textualized.json: 텍스트화 결과

추출 항목:
  - t1          : 슬라이드 원본 텍스트 (Gemini Vision)
  - t1_structure: 다이어그램/표/화살표 관계 (Stage 3 관계 추출 힌트)

※ annotation 이미지의 강조 분석은 annotation_analyzer.py에서 별도 처리
※ 오디오 정제는 다음 단계에서 t1을 사용하여 진행
"""

import os
import re
import json
import base64
import hashlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from PIL import Image

from google.genai import types

from .config import GEMINI_GENERATIVE_MODEL
from .emphasis_keyword import (
    get_topic_keyword_count_map,
    summarize_topic_keyword_counts_for_text,
    topic_keyword_count_items,
)

try:
    from json_repair import repair_json
    JSON_REPAIR_AVAILABLE = True
except ImportError:
    JSON_REPAIR_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 외부 라이브러리 노이즈 로그 억제
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.WARNING)
logging.getLogger("google.ai.generativelanguage").setLevel(logging.WARNING)
logging.getLogger("google.genai").setLevel(logging.WARNING)

# ============================================================================ #
#  설정                                                                         #
# ============================================================================ #

@dataclass
class Config:
    slides_dir: Path = Path("output_slides")     # slide_extractor.py 출력 디렉토리
    output_dir: Path = Path("output")
    output_filename: str = "slide_textualized.json"  # 저장 파일명 ({stem}_slide_textualized.json)
    provider: str = os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_PROVIDER", "openai")
    model: str = os.getenv(
        "GRAPHLEC_SLIDE_TEXTUALIZER_MODEL",
        os.getenv("GRAPHLEC_OPENAI_TEXTUALIZER_MODEL", "gpt-6-luna"),
    )
    gemini_model: str = GEMINI_GENERATIVE_MODEL
    max_retries: int = 3
    retry_delay: float = 5.0
    printed_output: Path | None = None
    source_video: Path | None = None

    def __post_init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)


BASE_POLICY = "first_capture_base_v1"

BASE_CHECK = """첫 이미지가 원본 영상에서 찾은 후보이고 두 번째는 필기 가능성이 있는 비교 화면이다.
발표자와 커서, 강사가 덧그린 표시만 무시하고 제목·페이지·본문·수식·표·도표·그림과 배치를 대조한다.
내용이 하나라도 사라지거나 추가되었거나 부분 공개·전환 중이면 다른 화면이다.
후보에 강사가 추가한 글이나 선이 없고 인쇄 내용 전체가 명확하게 동일할 때만 두 값 모두 true로 한다.
판독이 불확실하면 false. 설명 없이 JSON {"same_print":true,"candidate_clean":true}만 반환하라."""

TRANSITION_CHECK = """
뒤에 붙인 보조 화면들은 해당 페이지가 나타나는 과정의 원본 영상이다. 시간순으로 살펴보라.
인쇄된 글꼴이나 도표의 선·도형이 페이지와 함께 나타나는 경우와 나중에 덧그린 획을 구분하라.
이미 필기가 남은 화면을 다시 열었거나 선의 출처가 불분명하면 통과시키지 않는다.
앞의 두 이미지의 인쇄 내용이 서로 같고 첫 이미지가 깨끗하며 모든 요소가 페이지와 함께 나타난 것을
직접 확인한 경우에만 true로 한다. 불확실하면 false. 최종 출력 형식:
{"same_print":true,"candidate_clean":true,"visible_from_start":true}
"""

INK_RECHECK = """
base_ink는 인쇄된 잉크나 글자의 존재 여부가 아니다. 영상 강의 도중 덧그린 획이 있는지 판단한다.
화면에 인쇄된 손글씨체 제목, 인쇄 삽화와 수식, 프레젠테이션 테마, 녹화 프로그램 UI는 덧그린 획이 아니다.
덧그린 획이 안 보이면 base_ink="none", 보이면 "present", 판단이 어려우면 "uncertain"이다.
UI는 전사하지 않는다. 정답이나 설명을 덧붙이지 않는다.
"""

PRINT_ONLY_PROMPT = """
이미지의 인쇄 문자만 원래 언어 그대로 읽어 JSON으로 반환하라.
{"base_ink":"none 또는 present 또는 uncertain", "raw_text":"인쇄된 글자"}
제목, 캡션, 그림 속 인쇄 문자, 코드, 수식도 보이는 대로 전사한다.
필기나 덧그린 표시는 제외한다. 덧쓴 획이 있으면 present, 불확실하면 uncertain, 없으면 none이다.
고립된 작은 포인터 점, 인쇄된 색상·테두리는 필기가 아니다. 포인터는 전사하지 않는다.
인쇄되지 않은 구분자, 표 구조, 방향, 연결 관계, 색상, 배치, 요약이나 설명을 만들지 않는다.
코드나 수식에 원래 있는 기호는 그대로 적는다. 글자가 없으면 빈 문자열을 반환한다.
"""

# One native pass: literal print, structured visual information, and printed emphasis.
T1_EXTRACTION_PROMPT = """
이 슬라이드 이미지에서 슬라이드 유형을 판별하고, 텍스트와 구조 정보, 시각적 강조 요소를 추출하라.
설명 없이 JSON만 출력.

출력 형식:
{
  "slide_type": "text" | "image_only" | "mixed",
  "base_ink": "none" | "present" | "uncertain",
  "title": "화면에 실제 인쇄된 제목 원문 (없으면 빈 문자열)",
  "raw_text": "실제 인쇄된 문자만 읽기 순서대로 전사 (줄바꿈은 \\n)",
  "structure": "다이어그램/표/화살표 관계를 텍스트로 기술",
  "visual_assets": [
    {
      "asset_type": "table" | "diagram" | "figure" | "list" | "chart" | "image" | "other",
      "title": "시각자료 제목/캡션 (없으면 빈 문자열)",
      "description": "이 시각자료 하나가 전달하는 내용",
      "raw_text": "시각자료 내부의 셀/레이블/캡션 텍스트",
      "visual_elements": [
        {
          "type": "arrow" | "box" | "icon" | "icon_group" | "line" | "layer" | "callout" | "label" | "text_block" | "table_cell" | "axis" | "marker" | "other",
          "label": "요소에 보이는 텍스트/이름",
          "role": "요소가 시각자료 안에서 맡는 역할",
          "meaning": "요소가 전달하는 의미",
          "bbox": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
        }
      ],
      "visual_relations": [
        {
          "source": "관계 시작 요소",
          "target": "관계 대상 요소",
          "relation": "관계 의미",
          "visual_cue": "arrow" | "line" | "position" | "containment" | "color" | "alignment" | "other",
          "direction": "bidirectional" | "source_to_target" | "target_to_source" | "none",
          "meaning": "이 시각적 관계가 설명하는 내용"
        }
      ],
      "layout": {
        "top": ["상단 요소"],
        "middle": ["중앙 요소"],
        "bottom": ["하단 요소"],
        "left": ["왼쪽 요소"],
        "right": ["오른쪽 요소"]
      },
      "bbox": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
    }
  ],
  "slide_emphasis": [
    {
      "text": "강조된 텍스트 원문",
      "type": "color" | "bold" | "underline" | "box" | "highlight" | "italic" | "callout" | "other",
      "color": "red",
      "bbox": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
    }
  ]
}

slide_type 판별 기준:
- "text"       : 인쇄된 텍스트가 주요 내용 (일반 강의 슬라이드)
- "image_only" : 사진/그림/삽화만 있고 인쇄 텍스트가 없거나 극히 적음
- "mixed"      : 텍스트와 이미지가 함께 있어 둘 다 중요한 내용을 전달

추출 규칙:
- 제목, 본문, 불릿 포인트, 표 내용, 코드, 다이어그램 레이블 모두 포함
- 원문 그대로 추출 (요약하지 말 것)
- raw_text와 title에는 보이지 않는 기호, 제목, 불릿, 행·열 구분자, 관계나 설명을 추가하지 말 것.
- 도표의 선, 화살표, 배치와 의미는 structure 및 visual_assets에만 기록한다.
- 줄바꿈은 \\n으로 표시
- structure 필드: 다이어그램이 없으면 빈 문자열
  예시) "사용자 → 응용소프트웨어 → 운영체제 → 컴퓨터 하드웨어 (위에서 아래 계층 구조)"
  예시) "운영체제 vs 응용소프트웨어 비교표: 목적(자원관리 vs 사용자목적), 개발언어(C/C++ vs 다양)"
- visual_assets 필드: 슬라이드 안의 표/다이어그램/그림/차트/목록 등 독립적인 시각자료를 배열로 분리
  - 한 슬라이드에 표와 다이어그램이 함께 있으면 항목 2개로 분리
  - 텍스트 불릿만 있는 일반 슬라이드는 목록 구조가 의미 전달의 핵심일 때만 "list"로 포함
  - 시각자료가 없으면 빈 배열 []
  - description은 각 시각자료의 의미를 요약하고, raw_text는 내부에 보이는 텍스트를 원문에 가깝게 기재
  - visual_elements는 화살표, 박스, 아이콘, 레이어, 말풍선, 라벨, 선, 축 등 질문 대상이 될 수 있는 시각 요소를 분리
  - visual_relations는 화살표/선/위치/포함 관계가 무엇을 연결하고 무엇을 의미하는지 분리
  - layout은 상단/중앙/하단/좌/우 등 공간 배치가 의미를 갖는 경우에만 작성

image_only / mixed 슬라이드 처리:
- raw_text: 본문과 이미지 내 캡션·레이블 등 인쇄 문자를 모두 기재 (없으면 빈 문자열)
- structure: 이미지가 보여주는 장면/상황을 한 문장으로 기술

손글씨/필기 처리:
- base_ink: 강의 중 덧쓴 획이 있으면 present, 인쇄물과 구별하기 어려우면 uncertain, 없으면 none. 고립된 포인터 점은 제외.
- 슬라이드 위에 교수가 직접 쓴 손글씨, 밑줄, 동그라미, 화살표 등 필기는 모두 무시
- 필기는 structure, visual_assets의 도형 및 연결 관계에도 포함하지 말 것.
- 인쇄된 슬라이드 원본 텍스트만 추출할 것

slide_emphasis 추출 규칙:
- 슬라이드 제작 시 의도적으로 삽입된 시각적 강조만 수집
  (교수 필기/손글씨는 포함하지 말 것)
- 슬라이드 최상단 제목과 페이지 번호는 제외하되, 본문 영역 안에서 하위 내용을 묶는
  섹션 헤더/소제목은 포함할 것. 특히 주변 본문보다 명확히 크거나 굵거나 색이 다르거나
  계층 제목처럼 배치된 텍스트는 "bold" 또는 적절한 type으로 수집할 것.
- 대상 및 type 값:
    "color"     : 다른 텍스트와 색상이 다른 텍스트 (빨간색, 주황색 등)
    "bold"      : 굵게 처리된 텍스트
    "underline" : 슬라이드 디자인의 일부인 밑줄
    "box"       : 강조 박스/테두리로 감싸진 텍스트
    "highlight" : 형광펜 효과
    "italic"    : 기울임 처리된 텍스트
    "callout"   : 말풍선/풍선 도형(callout shape) 안에 담긴 텍스트.
                  특정 요소를 화살표로 가리키며 설명하는 줄글 형태도 포함.
                  (단순 강조 목적이 아닌 설명 대체 용도로 보이는 경우에도 "callout"으로 분류)
    "other"     : 위에 해당하지 않는 기타 강조
- 불릿 포인트/리스트 마커(■ ▪ □ • ▶ 등)의 색상은 텍스트 강조로 보지 말 것.
  마커 색이 주황·빨강이더라도, 그 옆 텍스트 자체가 같은 색이 아니라면 "color" 강조로 포함하지 말 것.
- 강조 요소가 없으면 빈 배열 []
- bbox: 정규화 좌표 (0.0~1.0, 좌상단 기준) {"x": float, "y": float, "w": float, "h": float}
- color: 텍스트 색상이 강조 이유일 때만 기재 (예: "red", "orange"), 아니면 null
"""

# annot 있는 슬라이드 (이미지 2장):
# Image 1 (BASE)       → slide_emphasis 추출 (교수 필기 없는 원본)
# Image 2 (LAST_ANNOT) → t1 텍스트 추출
T1_EXTRACTION_PROMPT_WITH_ANNOT = """
두 장의 이미지가 제공됩니다:
  - Image 1 (BASE)      : 교수 필기 전 원본 슬라이드
  - Image 2 (LAST_ANNOT): 교수 필기가 추가된 최종 상태

설명 없이 JSON만 출력.

출력 형식:
{
  "slide_type": "text" | "image_only" | "mixed",
  "title": "슬라이드 제목 (없으면 빈 문자열)",
  "raw_text": "슬라이드에 보이는 모든 텍스트 (위→아래, 좌→우 순서, 줄바꿈은 \\n)",
  "structure": "다이어그램/표/화살표 관계를 텍스트로 기술",
  "visual_assets": [
    {
      "asset_type": "table" | "diagram" | "figure" | "list" | "chart" | "image" | "other",
      "title": "시각자료 제목/캡션 (없으면 빈 문자열)",
      "description": "이 시각자료 하나가 전달하는 내용",
      "raw_text": "시각자료 내부의 셀/레이블/캡션 텍스트",
      "visual_elements": [
        {
          "type": "arrow" | "box" | "icon" | "icon_group" | "line" | "layer" | "callout" | "label" | "text_block" | "table_cell" | "axis" | "marker" | "other",
          "label": "요소에 보이는 텍스트/이름",
          "role": "요소가 시각자료 안에서 맡는 역할",
          "meaning": "요소가 전달하는 의미",
          "bbox": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
        }
      ],
      "visual_relations": [
        {
          "source": "관계 시작 요소",
          "target": "관계 대상 요소",
          "relation": "관계 의미",
          "visual_cue": "arrow" | "line" | "position" | "containment" | "color" | "alignment" | "other",
          "direction": "bidirectional" | "source_to_target" | "target_to_source" | "none",
          "meaning": "이 시각적 관계가 설명하는 내용"
        }
      ],
      "layout": {
        "top": ["상단 요소"],
        "middle": ["중앙 요소"],
        "bottom": ["하단 요소"],
        "left": ["왼쪽 요소"],
        "right": ["오른쪽 요소"]
      },
      "bbox": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
    }
  ],
  "slide_emphasis": [
    {
      "text": "강조된 텍스트 원문",
      "type": "color" | "bold" | "underline" | "box" | "highlight" | "italic" | "callout" | "other",
      "color": "red",
      "bbox": {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
    }
  ]
}

추출 규칙:
[raw_text / structure / slide_type]
  - Image 2 (LAST_ANNOT) 기준으로 추출
  - 교수가 직접 쓴 손글씨/필기는 무시하고 인쇄된 원본 텍스트만 추출
  - visual_assets는 Image 2 (LAST_ANNOT)의 완전 전개 상태를 기준으로 추출하되,
    교수 필기/손글씨/강의 중 추가된 선과 도형은 포함하지 말 것.
  - 한 슬라이드에 표/다이어그램/그림/차트/목록이 여러 개 있으면 visual_assets 배열에 각각 분리할 것.
  - 시각자료가 없으면 빈 배열 [].
  - visual_elements는 화살표, 박스, 아이콘, 레이어, 말풍선, 라벨, 선, 축 등 질문 대상이 될 수 있는 시각 요소를 분리할 것.
  - visual_relations는 화살표/선/위치/포함 관계가 무엇을 연결하고 무엇을 의미하는지 분리할 것.
  - layout은 상단/중앙/하단/좌/우 등 공간 배치가 의미를 갖는 경우에만 작성할 것.

[slide_emphasis]
  - 반드시 Image 1 (BASE) 만을 기준으로 판단할 것.
    Image 2는 slide_emphasis 판단에 절대 사용하지 말 것.
  - Image 2에만 보이는 빨간 선, 동그라미, 밑줄, 화살표 등은
    교수가 강의 중에 그린 필기이므로 slide_emphasis에 포함하지 말 것.
  - Image 1과 Image 2를 비교했을 때 Image 2에서 새로 생긴 색상/강조는
    슬라이드 디자인이 아닌 교수 필기이므로 포함하지 말 것.
  - 슬라이드 제작 시 의도적으로 삽입된 시각적 강조만 수집:
    - 슬라이드 최상단 제목과 페이지 번호는 제외하되, 본문 영역 안에서 하위 내용을 묶는
      섹션 헤더/소제목은 포함할 것. 특히 주변 본문보다 명확히 크거나 굵거나 색이 다르거나
      계층 제목처럼 배치된 텍스트는 "bold" 또는 적절한 type으로 수집할 것.
    "color"     : Image 1에서 이미 다른 텍스트와 색상이 다른 텍스트 (빨간색, 주황색 등)
    "bold"      : 굵게 처리된 텍스트
    "underline" : 슬라이드 디자인의 일부인 밑줄 (Image 1에 이미 존재하는 것만)
    "box"       : 강조 박스/테두리로 감싸진 텍스트
    "highlight" : 형광펜 효과
    "italic"    : 기울임 처리된 텍스트
    "callout"   : 말풍선/풍선 도형(callout shape) 안에 담긴 텍스트.
                  특정 요소를 화살표로 가리키며 설명하는 줄글 형태도 포함.
                  (단순 강조 목적이 아닌 설명 대체 용도로 보이는 경우에도 "callout"으로 분류)
    "other"     : 위에 해당하지 않는 기타 강조
  - 불릿 포인트/리스트 마커(■ ▪ □ • ▶ 등)의 색상은 텍스트 강조로 보지 말 것.
    마커 색이 주황·빨강이더라도, 그 옆 텍스트 자체가 같은 색이 아니라면 "color" 강조로 포함하지 말 것.
  - 강조 요소가 없으면 빈 배열 []
  - bbox: 정규화 좌표 (0.0~1.0, 좌상단 기준) {"x": float, "y": float, "w": float, "h": float}
  - color: 텍스트 색상이 강조 이유일 때만 기재 (예: "red", "orange"), 아니면 null
"""


# ============================================================================ #
#  슬라이드 로더                                                                 #
# ============================================================================ #

class SlideLoader:
    """
    slide_extractor.py 출력 디렉토리에서 텍스트 추출 대상 이미지 로드.

    같은 슬라이드의 첫 base를 사용하고 필기 프레임 존재 여부는 별도로 보존한다.

    타임스탬프는 metadata.json에서 읽고, 없으면 파일명 패턴으로 폴백.
    """

    def __init__(self, slides_dir: Path):
        self.slides_dir = Path(slides_dir)

    def load(self) -> List[Dict]:
        metadata_path = self.slides_dir / "metadata.json"

        if metadata_path.exists():
            return self._load_from_metadata(metadata_path)
        else:
            logger.warning("metadata.json 없음 - 파일명 패턴으로 폴백")
            return self._load_from_filenames()

    def _load_from_metadata(self, metadata_path: Path) -> List[Dict]:
        """
        metadata.json 기준으로 scene별 텍스트 추출 대상을 결정한다.
        실제 Gemini 호출은 slide_canonical_number 기준으로 캐시 가능하도록
        representative scene 정보를 함께 싣는다.
        """
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)

        return self._from_entries(metadata)

    def _from_entries(self, metadata: list[dict]) -> List[Dict]:
        slide_number_lookup = self._build_slide_number_lookup(metadata)

        # scene_index 기준으로 base / annot 분류
        base_entries: Dict[int, dict] = {}
        annot_entries: Dict[int, List[dict]] = {}

        for entry in metadata:
            idx = entry.get("scene_index")
            if idx is None:
                continue
            if entry.get("capture_type") == "base":
                if idx in base_entries:
                    raise ValueError(f"Duplicate base frame for scene {idx}")
                base_entries[idx] = entry
            elif entry.get("capture_type") in ("annot", "annotation"):
                annot_entries.setdefault(idx, []).append(entry)

        if missing := set(annot_entries) - set(base_entries):
            raise ValueError(f"Missing base frames for scenes {sorted(missing)}")
        scene_records = []
        for scene_num in sorted(base_entries.keys()):
            base = base_entries[scene_num]
            annots = annot_entries.get(scene_num, [])
            scene_type = base.get("scene_type", "slide")

            canonical = (
                base.get("slide_canonical_index")
                or base.get("same_slide_canonical")
                or scene_num
            )
            slide_number = base.get("slide_number")
            if not isinstance(slide_number, int):
                slide_number = slide_number_lookup.get(int(canonical), int(canonical))
            scene_records.append({
                "scene_number": scene_num,
                "scene_index": scene_num,
                "slide_number": slide_number,
                "slide_canonical_number": canonical,
                "slide_visit_order": base.get("slide_visit_order", base.get("same_slide_visit_order", 1)),
                "slide_is_revisit": bool(base.get("slide_is_revisit", base.get("same_slide_is_revisit", False))),
                "timestamp": base.get("timestamp_sec", 0.0),
                "scene_type": scene_type,
                "base_entry": base,
                "has_annot": bool(annots),
                "has_teacher_annotation": bool(annots),
            })

        # Later visits can still display handwriting from the first explanation.
        canonical_representatives = {}
        for record in scene_records:
            if record["scene_type"] != "video":
                canonical_representatives.setdefault(record["slide_canonical_number"], record)
        slides = []
        for record in scene_records:
            if record.get("scene_type") == "video":
                image_path = self.slides_dir / record["base_entry"]["filename"]
                if not image_path.exists():
                    logger.warning(f"video thumbnail 없음: {image_path}, 스킵")
                    continue
                slides.append({
                    "scene_number":  record["scene_number"],
                    "scene_index":   record["scene_index"],
                    "scene_type":    "video",
                    "slide_number":  record["slide_number"],
                    "slide_canonical_number": record["slide_canonical_number"],
                    "slide_visit_order": record["slide_visit_order"],
                    "slide_is_revisit": record["slide_is_revisit"],
                    "representative_scene_number": record["scene_number"],
                    "timestamp":      record["timestamp"],
                    "image_path":     str(image_path),
                    "image":          None,
                    "base_image":     None,
                    "has_annot":      False,
                    "has_teacher_annotation": False,
                    "text_image_has_annot": False,
                    "text_source":    "video",
                    "title":          "영상 구간",
                    "t1":             "",
                    "t1_structure":   "",
                    "slide_type":     "video",
                    "slide_emphasis": [],
                })
                continue

            canonical = record["slide_canonical_number"]
            rep = canonical_representatives[canonical]

            image_path = self.slides_dir / rep["base_entry"]["filename"]
            if not image_path.is_file() or re.search(r"_annot(?:ation)?[_\d.]", image_path.resolve().name, re.I):
                raise ValueError(f"Missing or invalid first base frame: {image_path}")
            image = Image.open(image_path).convert("RGB")
            slides.append({
                "scene_number":  record["scene_number"],
                "scene_index":   record["scene_index"],
                "scene_type":    record.get("scene_type", "slide"),
                "slide_number":  record["slide_number"],
                "slide_canonical_number": canonical,
                "slide_visit_order": record["slide_visit_order"],
                "slide_is_revisit": record["slide_is_revisit"],
                "representative_scene_number": rep["scene_number"],
                "timestamp":      record["timestamp"],  # 타임스탬프는 현재 scene 기준
                "image_path":     str(image_path),
                "image":          image,
                "base_image":     image,
                "has_annot":      record["has_annot"],
                "has_teacher_annotation": record["has_teacher_annotation"],
                "text_image_has_annot": False,
                "text_source":    "base",
            })

        slides.sort(key=lambda x: x["scene_number"])
        logger.info("Loaded %d scenes with first-base selection", len(slides))
        return slides

    @staticmethod
    def _build_slide_number_lookup(metadata: list[dict]) -> dict[int, int]:
        from collections import defaultdict

        by_scene: dict[int, list[dict]] = defaultdict(list)
        for item in metadata:
            scene_idx = item.get("scene_index")
            if isinstance(scene_idx, int):
                by_scene[scene_idx].append(item)

        ordered_pairs: list[tuple[float, int]] = []
        for scene_idx in sorted(by_scene):
            items = by_scene[scene_idx]
            base = next((x for x in items if x.get("capture_type") == "base"), items[0])
            canonical = int(base.get("slide_canonical_index") or base.get("same_slide_canonical") or scene_idx)
            ts = float(base.get("scene_start_sec", base.get("slide_start_sec", base.get("timestamp_sec", 0.0))) or 0.0)
            ordered_pairs.append((ts, canonical))

        lookup: dict[int, int] = {}
        for _, canonical in sorted(ordered_pairs, key=lambda x: x[0]):
            if canonical not in lookup:
                lookup[canonical] = len(lookup) + 1
        return lookup

    def _load_from_filenames(self) -> List[Dict]:
        pattern = re.compile(r"(?:slide|scene)_(\d+)_(base|annot_\d+)\.(jpg|png)", re.I)
        entries = []
        for path in self.slides_dir.iterdir():
            match = pattern.fullmatch(path.name)
            if match:
                number = int(match[1])
                entries.append({
                    "scene_index": number, "slide_number": number, "filename": path.name,
                    "capture_type": "base" if match[2].lower() == "base" else "annot",
                })
        return self._from_entries(entries)

# ============================================================================ #
#  t1 추출기 (Gemini Vision)                                                    #
# ============================================================================ #

class T1Extractor:
    """슬라이드 base 이미지 → t1 (원본 텍스트) + t1_structure 추출"""

    _ASSET_TYPES = {"table", "diagram", "figure", "list", "chart", "image", "other"}

    def __init__(self, config: Config):
        self.config = config
        self.provider = str(config.provider or "gemini").strip().lower()
        if self.provider == "openai":
            from .config import get_openai_client
            self.client = get_openai_client()
            if self.client is None:
                raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다.")
            logger.info(f"✓ OpenAI initialized for t1 extraction: {self.config.model}")
        else:
            from .config import gemini_client
            self.client = gemini_client
            logger.info(f"✓ Gemini initialized for t1 extraction: {self.config.gemini_model}")

    @staticmethod
    def _image_to_data_url(image: Image.Image) -> str:
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def _call_openai(self, image: Image.Image, base_image: Image.Image = None, *, print_only=False,
                     check_base=False, recheck=False, transition=()) -> str:
        if base_image is not None:
            prompt = BASE_CHECK if check_base else T1_EXTRACTION_PROMPT_WITH_ANNOT
            content = [
                {"type": "text", "text": "Image 1 (BASE):"},
                {"type": "image_url", "image_url": {"url": self._image_to_data_url(base_image), "detail": "high"}},
                {"type": "text", "text": "Image 2 (LAST_ANNOT):"},
                {"type": "image_url", "image_url": {"url": self._image_to_data_url(image), "detail": "high"}},
            ]
            if transition:
                prompt += TRANSITION_CHECK
                for _, sec, frame in transition:
                    content.extend([{"type":"text", "text":f"Video {sec:.3f}s"},
                                    {"type":"image_url", "image_url":{"url":self._image_to_data_url(frame),
                                                                    "detail":"high"}}])
            content.append({"type": "text", "text": prompt})
        else:
            prompt = PRINT_ONLY_PROMPT if print_only else T1_EXTRACTION_PROMPT
            if print_only and recheck:
                prompt += INK_RECHECK
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": self._image_to_data_url(image), "detail": "high"}},
            ]

        last_exc = None
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=([{"role": "system", "content":
                        "The lecture is in English. Preserve printed text and labels verbatim in their original language. "
                        "Write visual descriptions, titles, relationships and summaries in English. Do not translate into Korean."}]
                        if not print_only and os.getenv("GRAPHLEC_TRANSCRIPT_LANGUAGE", "ko").lower() == "en" else [])
                        + [{"role": "user", "content": content}],
                    response_format={"type": "json_object"},
                    max_completion_tokens=8192,
                )
                try:
                    from .cost_report import record_model_call

                    record_model_call(
                        stage="stage2a_check_base" if check_base else (
                            "stage2a_print_only" if print_only else "stage2a_slide_textualizer"),
                        provider="openai",
                        model=self.config.model,
                        response=response,
                        image_count=2+len(transition) if base_image is not None else 1,
                        prompt_chars=len(prompt),
                    )
                except Exception:
                    pass
                text = (response.choices[0].message.content or "").strip()
                if not text or response.choices[0].finish_reason == "length":
                    raise RuntimeError("Slide model response is empty or truncated")
                return text
            except Exception as e:
                last_exc = e
                logger.warning(
                    f"  ⚠ OpenAI call failed "
                    f"(attempt {attempt+1}/{self.config.max_retries}): {e}"
                )
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
        raise last_exc

    @staticmethod
    def _filter_emphasis(emphasis_list: List[Dict]) -> List[Dict]:
        """
        slide_emphasis 후처리:
          1. 순번 단독 항목 제거
             - "1" / "2." / "3)" 처럼 숫자 + 구두점/공백만 남는 경우 제거
             - "1. 운영체제의 목적"(뒤에 내용 있음), "256GB"(단위 혼합)는 유지
          2. 동일 텍스트 중복 병합
             - 같은 text(정규화 기준)가 여러 항목으로 등장하면 하나로 합침
             - type은 리스트로 수집 후 중복 제거: ["bold", "box"]
             - bbox는 첫 번째 항목 기준 유지
        """
        # 순번 단독 패턴: "1" / "2." / "3)" / "10. " 등
        _standalone_num = re.compile(r'^\d+[\.\)]*\s*$')

        # ── 1단계: 순번 제거 + 텍스트별 버킷으로 수집 ──────────────────────── #
        buckets: Dict[str, Dict] = {}
        for item in emphasis_list:
            text = item.get("text", "").strip()
            if not text:
                continue
            if _standalone_num.match(text):
                logger.debug(f"  [emphasis filter] 순번 단독 제거: '{text}'")
                continue

            key = " ".join(text.lower().split())
            t   = item.get("type", "other") or "other"

            if key not in buckets:
                buckets[key] = {
                    "text":   text,
                    "types":  [t],
                    "color":  item.get("color"),
                    "bbox":   item.get("bbox"),
                }
            else:
                if t not in buckets[key]["types"]:
                    buckets[key]["types"].append(t)
                # color가 있으면 채움 (첫 항목에 없을 수도 있으므로)
                if not buckets[key]["color"] and item.get("color"):
                    buckets[key]["color"] = item.get("color")

        # ── 2단계: 최종 리스트 생성 ────────────────────────────────────────── #
        filtered = []
        for bucket in buckets.values():
            types = bucket["types"]
            type_val = types[0] if len(types) == 1 else types  # 단일이면 str, 복수면 list

            filtered.append({
                "text":  bucket["text"],
                "type":  type_val,
                "color": bucket["color"],
                "bbox":  bucket["bbox"],
            })

        return filtered

    @classmethod
    def _normalize_visual_elements(cls, elements: Any) -> List[Dict]:
        if not isinstance(elements, list):
            return []

        normalized: List[Dict] = []
        for item in elements:
            if isinstance(item, str):
                item = {"label": item}
            if not isinstance(item, dict):
                continue

            bbox = item.get("bbox")
            if not isinstance(bbox, dict):
                bbox = None

            entry = {
                "type": str(item.get("type") or "other").strip().lower(),
                "label": str(item.get("label") or item.get("text") or item.get("name") or "").strip(),
                "role": str(item.get("role") or "").strip(),
                "meaning": str(item.get("meaning") or item.get("description") or "").strip(),
                "bbox": bbox,
            }
            if any(entry.get(k) for k in ("label", "role", "meaning")):
                normalized.append(entry)
        return normalized

    @classmethod
    def _normalize_visual_relations(cls, relations: Any) -> List[Dict]:
        if not isinstance(relations, list):
            return []

        normalized: List[Dict] = []
        for item in relations:
            if isinstance(item, str):
                item = {"meaning": item}
            if not isinstance(item, dict):
                continue

            entry = {
                "source": str(item.get("source") or item.get("from") or "").strip(),
                "target": str(item.get("target") or item.get("to") or "").strip(),
                "relation": str(item.get("relation") or item.get("type") or "").strip(),
                "visual_cue": str(item.get("visual_cue") or item.get("cue") or "").strip().lower(),
                "direction": str(item.get("direction") or "").strip().lower(),
                "meaning": str(item.get("meaning") or item.get("description") or "").strip(),
            }
            if any(entry.values()):
                normalized.append(entry)
        return normalized

    @staticmethod
    def _normalize_visual_layout(layout: Any) -> Dict:
        if not isinstance(layout, dict):
            return {}
        normalized: Dict[str, Any] = {}
        for key, value in layout.items():
            key_s = str(key).strip()
            if not key_s:
                continue
            if isinstance(value, list):
                vals = [str(v).strip() for v in value if str(v).strip()]
                if vals:
                    normalized[key_s] = vals
            elif isinstance(value, (str, int, float)):
                value_s = str(value).strip()
                if value_s:
                    normalized[key_s] = value_s
        return normalized

    @staticmethod
    def _visual_elements_text(elements: List[Dict]) -> str:
        lines = []
        for el in elements:
            parts = [
                str(el.get("type") or "").strip(),
                str(el.get("label") or "").strip(),
                str(el.get("role") or "").strip(),
                str(el.get("meaning") or "").strip(),
            ]
            line = " | ".join(part for part in parts if part)
            if line:
                lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _visual_relations_text(relations: List[Dict]) -> str:
        lines = []
        for rel in relations:
            endpoints = " -> ".join(
                part for part in [str(rel.get("source") or "").strip(), str(rel.get("target") or "").strip()]
                if part
            )
            parts = [
                endpoints,
                str(rel.get("relation") or "").strip(),
                str(rel.get("visual_cue") or "").strip(),
                str(rel.get("direction") or "").strip(),
                str(rel.get("meaning") or "").strip(),
            ]
            line = " | ".join(part for part in parts if part)
            if line:
                lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _visual_layout_text(layout: Dict) -> str:
        lines = []
        for key, value in layout.items():
            if isinstance(value, list):
                value_s = ", ".join(str(v) for v in value if str(v).strip())
            else:
                value_s = str(value).strip()
            if value_s:
                lines.append(f"{key}: {value_s}")
        return "\n".join(lines)

    @classmethod
    def _normalize_visual_assets(cls, assets: Any) -> List[Dict]:
        if not isinstance(assets, list):
            return []

        normalized: List[Dict] = []
        for idx, item in enumerate(assets, start=1):
            if isinstance(item, str):
                item = {"description": item}
            if not isinstance(item, dict):
                continue

            asset_type = str(item.get("asset_type") or item.get("type") or "other").strip().lower()
            if asset_type not in cls._ASSET_TYPES:
                asset_type = "other"

            title = str(item.get("title") or item.get("caption") or "").strip()
            description = str(item.get("description") or item.get("summary") or "").strip()
            raw_text = str(item.get("raw_text") or item.get("text") or "").strip()
            bbox = item.get("bbox")
            if not isinstance(bbox, dict):
                bbox = None
            visual_elements = cls._normalize_visual_elements(item.get("visual_elements") or item.get("elements"))
            visual_relations = cls._normalize_visual_relations(item.get("visual_relations") or item.get("relations"))
            layout = cls._normalize_visual_layout(item.get("layout"))
            if not (title or description or raw_text or visual_elements or visual_relations or any(layout.values())):
                continue

            normalized.append(
                {
                    "asset_index": idx,
                    "asset_type": asset_type,
                    "title": title,
                    "description": description,
                    "raw_text": raw_text,
                    "visual_elements": visual_elements,
                    "visual_relations": visual_relations,
                    "layout": layout,
                    "visual_elements_text": cls._visual_elements_text(visual_elements),
                    "visual_relations_text": cls._visual_relations_text(visual_relations),
                    "layout_text": cls._visual_layout_text(layout),
                    "bbox": bbox,
                }
            )
        return normalized

    def _call_gemini(self, image: Image.Image, base_image: Image.Image = None, *, print_only=False) -> str:
        """재시도 로직 포함 Gemini Vision 호출.

        base_image가 주어지면 annot 있는 슬라이드 — 2장 프롬프트 사용:
          Image 1 (BASE)      → slide_emphasis 추출
          Image 2 (LAST_ANNOT)→ t1 텍스트 추출
        base_image가 없으면 단일 이미지 프롬프트 사용.
        """
        if print_only and base_image is not None:
            raise ValueError("Printed OCR requires a single clean base image")
        if self.provider == "openai":
            if print_only:
                return self._call_openai(image, print_only=True)
            return self._call_openai(image, base_image=base_image)

        if base_image is not None:
            contents = [
                "Image 1 (BASE):", base_image,
                "Image 2 (LAST_ANNOT):", image,
                T1_EXTRACTION_PROMPT_WITH_ANNOT,
            ]
        else:
            contents = [PRINT_ONLY_PROMPT if print_only else T1_EXTRACTION_PROMPT, image]

        last_exc = None
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.config.gemini_model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                )
                try:
                    from .cost_report import record_model_call

                    record_model_call(
                        stage="stage2a_print_only" if print_only else "stage2a_slide_textualizer",
                        provider="google",
                        model=self.config.gemini_model,
                        response=response,
                        image_count=2 if base_image is not None else 1,
                        prompt_chars=len(PRINT_ONLY_PROMPT if print_only else
                                         T1_EXTRACTION_PROMPT_WITH_ANNOT if base_image is not None else T1_EXTRACTION_PROMPT),
                    )
                except Exception:
                    pass
                return response.text
            except Exception as e:
                last_exc = e
                logger.warning(
                    f"  ⚠ Gemini call failed "
                    f"(attempt {attempt+1}/{self.config.max_retries}): {e}"
                )
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
        raise last_exc

    def _read_base(self, slide, image, analyze, *, recheck=False):
        """Never publish a print transcript when either independent pass flags ink."""
        result = json.loads(self._call_openai(image, print_only=True, recheck=True) if recheck
                            else self._call_gemini(image, print_only=True))
        if (not isinstance(result, dict) or set(result) != {"raw_text", "base_ink"}
                or not isinstance(result["raw_text"], str)):
            raise ValueError("Unsafe or invalid printed OCR: bad format")
        if result["base_ink"] != "none":
            logger.info("Scene %s: print OCR flagged %s", slide.get("scene_number"), result["base_ink"])
            return None
        visual = {}
        if analyze:
            record = self.extract(dict(slide, image=image, base_image=image))
            if record["base_ink"] != "none":
                logger.info("Scene %s: graphic analysis flagged %s", slide.get("scene_number"), record["base_ink"])
                return None
            visual = {k: record[k] for k in ("base_ink", "title", "t1_structure", "slide_type",
                                               "visual_assets", "slide_emphasis")}
        return result["raw_text"].strip(), visual

    def _recover_print(self, slides, slide, analyze, recovered, *, check_transition=False):
        from .printed_frames import clean_candidates, page_transition
        if self.provider != "openai" or not self.config.source_video:
            return None
        start = max((s["timestamp"] for s in slides if s["timestamp"] < slide["timestamp"]
                     and s["scene_type"] != "video"), default=0)
        earlier = [s.get("print_source_sec", s["timestamp"]) for s in slides
                   if s["scene_type"] != "video" and s["timestamp"] < start]
        if recovered:
            earlier = recovered
        transition = page_transition(self.config.source_video, slide) if check_transition else []
        candidates = transition[-1:] if check_transition else clean_candidates(
                self.config.source_video, slide, start, earlier_pages=earlier, recovered_only=bool(recovered))
        for index, sec, candidate in candidates:
            verdict = json.loads(self._call_openai(slide["image"], base_image=candidate, check_base=True,
                                                     transition=transition))
            logger.info("Scene %s candidate %.2fs: same print %s, clean %s", slide["scene_number"], sec,
                        verdict.get("same_print") if isinstance(verdict, dict) else None,
                        verdict.get("candidate_clean") if isinstance(verdict, dict) else None)
            if (not isinstance(verdict, dict) or verdict.get("same_print") is not True
                    or verdict.get("candidate_clean") is not True
                    or (transition and verdict.get("visible_from_start") is not True)):
                continue
            if transition:
                verdict["transition_frames"] = [entry[0] for entry in transition]
                verdict["transition_prompt"] = hashlib.sha256(TRANSITION_CHECK.encode()).hexdigest()
            result = self._read_base(slide, candidate, analyze, recheck=True)
            if result is None:
                continue
            path = self.config.output_dir / "printed_frames" / f"verified_{index:08d}.png"
            candidate.save(path)
            logger.info("Recovered matching clean print for scene %s at %.3fs", slide["scene_number"], sec)
            return *result, {"frame": index, "sec": sec, "verdict": verdict,
                             "recheck_sha256": hashlib.sha256(INK_RECHECK.encode()).hexdigest(),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        return None

    def extract_printed(self, slides: List[Dict], signature: dict, *, analyze=False) -> dict:
        """A separate native OCR call: no transcript, annotations or diagram analysis."""
        review = analyze and os.getenv("GRAPHLEC_REVIEW_ONLY_CACHED_PRINT") == "1"
        if review and any(s.get("has_annot") or s.get("has_teacher_annotation") for s in slides):
            raise ValueError("Cannot omit a screen with possible annotation dependencies")
        sources = {}
        for slide in slides:
            if slide["scene_type"] == "video":
                continue
            if slide.get("text_source") != "base" or slide.get("text_image_has_annot"):
                raise ValueError("Printed OCR requires an unmarked base")
            key = str(slide["representative_scene_number"])
            sources.setdefault(key, slide)

        def read(key, recovered=()):
            slide = sources[key]
            if analyze:
                token = json.dumps([signature, key, PRINT_ONLY_PROMPT, BASE_CHECK], sort_keys=True)
                cache = self.config.output_dir / "checked_pages" / (hashlib.sha256(token.encode()).hexdigest()+".json")
                if cache.is_file():
                    return json.loads(cache.read_bytes())
                if review:
                    # Never retry until a clean verdict appears. Preserve only verified
                    # pages and keep the speech for missing screens in a review copy.
                    return "", {"base_ink": "uncertain", "text_source": "withheld",
                                "title": "", "t1_structure": "", "visual_assets": [],
                                "slide_emphasis": []}, None
            if recovered:
                result = None
            else:
                result = self._read_base(slide, slide["image"], analyze)
            if result is not None:
                page = (*result, None)
            elif getattr(self, "config", None) and self.config.source_video:
                page = self._recover_print(slides, slide, analyze, recovered)
            else:
                page = None
            if analyze and page:
                cache.parent.mkdir(exist_ok=True)
                tmp = cache.with_suffix(".tmp")
                tmp.write_text(json.dumps(page, ensure_ascii=False))
                tmp.replace(cache)
            return page

        by_image = {}
        for key in sources:
            by_image.setdefault(signature["base_sha256"][key], key)
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = dict(zip(by_image, pool.map(read, by_image.values())))
        for digest, key in by_image.items():
            if results[digest] is None:
                # Revisited pages may only have an unmarked original recovered
                # during the first pass. Recheck against the video, not its OCR.
                earlier = [r[2]["sec"] for r in results.values() if r and r[2]
                           and r[2]["sec"] < sources[key]["timestamp"]]
                if earlier:
                    results[digest] = read(key, earlier)
                if results[digest] is None and analyze:
                    results[digest] = self._recover_print(slides, sources[key], analyze, (), check_transition=True)
                if results[digest] is None:
                    raise ValueError(f"Unsafe or invalid printed OCR for base {key}: no verified clean frame")
        pages, recoveries = {}, {}
        for key in sources:
            original = signature["base_sha256"][key]
            pages[key], _, receipt = results[original]
            if receipt:
                recoveries[key] = dict(receipt, rejected_sha256=original,
                                       check_sha256=hashlib.sha256(BASE_CHECK.encode()).hexdigest())
        withheld = {key: signature["base_sha256"][key] for key in sources
                    if results[signature["base_sha256"][key]][1].get("text_source") == "withheld"}
        if withheld:
            if len(withheld) == len(sources):
                raise ValueError("No verified screen available")
            signature["withheld_print"] = withheld
            logger.warning("REVIEW ONLY: missing verified screen(s): %s", sorted(withheld))
        if analyze:
            for s in slides:
                if s["scene_type"] == "video":
                    self.extract(s)
                    continue
                key = str(s["representative_scene_number"])
                s.update(results[signature["base_sha256"][key]][1], t1=pages[key])
        if recoveries:
            _restore_verified_frames(self.config, slides, signature, recoveries)
        return {"prompt_sha256": hashlib.sha256(PRINT_ONLY_PROMPT.encode()).hexdigest(),
                **({"withheld_print": withheld} if withheld else {}),
                "source_policy": BASE_POLICY, "base_sha256": signature["base_sha256"], "pages": pages}

    def extract(self, slide: Dict) -> Dict:
        """단일 슬라이드에서 t1, t1_structure, slide_emphasis 추출"""
        slide.setdefault("title", f"Slide {slide['slide_number']}")
        slide.setdefault("t1", "")
        slide.setdefault("t1_structure", "")
        slide.setdefault("visual_assets", [])
        slide.setdefault("slide_emphasis", [])
        if slide.get("scene_type") == "video":
            slide["title"] = slide.get("title") or "영상 구간"
            slide["slide_type"] = "video"
            slide["has_teacher_annotation"] = False
            slide["text_image_has_annot"] = False
            slide["text_source"] = "video"
            return slide

        # 텍스트 추출 대상이 annot 이미지일 때만 base + annot 2장 전달.
        text_image_has_annot = slide.get("text_image_has_annot", slide.get("has_annot", False))
        base_image = slide.get("base_image") if text_image_has_annot else None

        try:
            raw_text = self._call_gemini(slide["image"], base_image=base_image)

            # 코드펜스 제거
            if "```json" in raw_text:
                raw_text = raw_text.split("```json")[1].split("```")[0]
            elif "```" in raw_text:
                raw_text = raw_text.split("```")[1].split("```")[0]
            raw_text = raw_text.strip()

            # 문자열 값 내부의 제어문자 정제
            def clean_string_value(m):
                inner = m.group(1)
                inner = re.sub(r'[\n\r\t]', ' ', inner)
                inner = re.sub(r' {2,}', ' ', inner).strip()
                return f'"{inner}"'
            raw_text = re.sub(r'"((?:[^"\\]|\\.)*)"', clean_string_value, raw_text)

            # 파싱 → json_repair fallback
            try:
                result = json.loads(raw_text)
            except json.JSONDecodeError:
                if JSON_REPAIR_AVAILABLE:
                    result = json.loads(repair_json(raw_text))
                else:
                    raise

            ink = result.get("base_ink")
            slide["base_ink"] = ink if ink in ("none", "present") else "uncertain"
            slide["title"]          = result.get("title") or ""
            slide["t1"]             = result.get("raw_text", "")
            slide["t1_structure"]   = result.get("structure", "")
            slide["slide_type"]     = result.get("slide_type", "text")
            slide["visual_assets"]  = self._normalize_visual_assets(
                result.get("visual_assets", [])
            )
            slide["slide_emphasis"] = self._filter_emphasis(
                result.get("slide_emphasis", [])
            )

        except Exception as e:
            logger.error(
                f"  ✗ t1 extraction failed for slide {slide['slide_number']}: {e}"
            )
            raise RuntimeError(f"Slide textualization failed for scene {slide.get('scene_number')}") from e

        return slide

    def extract_batch(self, slides: List[Dict]) -> List[Dict]:
        unique_slides = len({s.get("slide_canonical_number", s["slide_number"]) for s in slides})
        logger.info(
            f"Extracting t1 from {len(slides)} scenes "
            f"(unique slides: {unique_slides})..."
        )

        cache: Dict[int, Dict] = {}
        for i, slide in enumerate(slides):
            if slide.get("scene_type") == "video":
                self.extract(slide)
                logger.info(
                    f"  [{i+1}/{len(slides)}] Scene {slide['scene_number']} "
                    "(video, textualization skipped)"
                )
                continue

            cache_key = int(slide.get("slide_canonical_number", slide["slide_number"]))
            if cache_key in cache:
                cached = cache[cache_key]
                slide["base_ink"] = cached["base_ink"]
                slide["title"] = cached["title"]
                slide["t1"] = cached["t1"]
                slide["t1_structure"] = cached["t1_structure"]
                slide["slide_type"] = cached["slide_type"]
                slide["visual_assets"] = list(cached.get("visual_assets", []))
                slide["slide_emphasis"] = list(cached["slide_emphasis"])
                logger.info(
                    f"  [{i+1}/{len(slides)}] Scene {slide['scene_number']} "
                    f"(slide {cache_key}, cached from scene {cached['representative_scene_number']})"
                )
                continue

            self.extract(slide)
            cache[cache_key] = {
                "base_ink": slide["base_ink"],
                "title": slide["title"],
                "t1": slide["t1"],
                "t1_structure": slide["t1_structure"],
                "slide_type": slide.get("slide_type", "text"),
                "visual_assets": list(slide.get("visual_assets", [])),
                "slide_emphasis": list(slide.get("slide_emphasis", [])),
                "representative_scene_number": slide.get("representative_scene_number", slide.get("scene_number")),
            }
            logger.info(
                f"  [{i+1}/{len(slides)}] Scene {slide['scene_number']} "
                f"(slide {cache_key}) "
                f"[{slide.get('text_source', 'base')}]: "
                f"t1={len(slide['t1'])} chars, "
                f"structure={len(slide['t1_structure'])} chars, "
                f"visual_assets={len(slide.get('visual_assets', []))}개, "
                f"slide_emphasis={len(slide.get('slide_emphasis', []))}개"
            )

        logger.info("✓ t1 extraction complete")
        return slides


# ============================================================================ #
#  파이프라인                                                                    #
# ============================================================================ #

def _source_slides(config: Config):
    slides = SlideLoader(config.slides_dir).load()
    if config.source_video is not None:
        from .printed_frames import select_frames
        select_frames(slides, config.source_video, config.output_dir / "printed_frames")
    return slides


def extraction_signature(config: Config, slides: List[Dict]) -> dict:
    """Identify the native model inputs, not just the output filename."""
    frames = {}
    for s in slides:
        if s["scene_type"] == "video":
            continue
        key = str(s["representative_scene_number"])
        if key not in frames:
            frames[key] = hashlib.sha256(Path(s["image_path"]).read_bytes()).hexdigest()
    metadata = config.slides_dir / "metadata.json"
    return {
        "source_policy": BASE_POLICY,
        "provider": config.provider,
        "model": config.model if config.provider.lower() == "openai" else config.gemini_model,
        "language": os.getenv("GRAPHLEC_TRANSCRIPT_LANGUAGE", "ko"),
        "prompt_sha256": hashlib.sha256(T1_EXTRACTION_PROMPT.encode()).hexdigest(),
        "capture_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest() if metadata.is_file() else None,
        "base_sha256": frames,
    }


def _restore_verified_frames(config, slides, signature, recoveries):
    for s in slides:
        key = str(s["representative_scene_number"])
        if key not in recoveries or s["scene_type"] == "video":
            continue
        entry = recoveries[key]
        verdict = entry["verdict"]
        if "transition_frames" in verdict and (verdict.get("visible_from_start") is not True
                or verdict.get("transition_prompt") != hashlib.sha256(TRANSITION_CHECK.encode()).hexdigest()):
            raise RuntimeError("Transition check changed")
        if "recheck_sha256" in entry and entry["recheck_sha256"] != hashlib.sha256(INK_RECHECK.encode()).hexdigest():
            raise RuntimeError("Recheck instructions changed")
        if (hashlib.sha256(Path(s["image_path"]).read_bytes()).hexdigest() != entry["rejected_sha256"]
                or entry["check_sha256"] != hashlib.sha256(BASE_CHECK.encode()).hexdigest()
                or entry["verdict"].get("same_print") is not True
                or entry["verdict"].get("candidate_clean") is not True):
            raise RuntimeError("Recovered print inputs or validation changed")
        path = config.output_dir / "printed_frames" / f"verified_{int(entry['frame']):08d}.png"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != entry.get("sha256", actual):
            raise RuntimeError("Recovered print frame changed")
        s["image_path"], s["print_source_sec"] = str(path), entry["sec"]
        s["image"] = s["base_image"] = Image.open(path).convert("RGB")
        signature["base_sha256"][key] = actual
    signature["verified_recoveries"] = recoveries


def validate_text_cache(config: Config, path: Path) -> None:
    saved = json.loads(path.read_bytes())
    current = _source_slides(config)
    signature = extraction_signature(config, current)
    recoveries = saved.get("metadata", {}).get("verified_recoveries")
    if recoveries:
        _restore_verified_frames(config, current, signature, recoveries)
    if config.printed_output is not None:
        if not config.printed_output.is_file():
            raise RuntimeError("Missing separate printed OCR. Use a new output directory.")
        ocr = json.loads(config.printed_output.read_bytes())
        withheld = saved.get("metadata", {}).get("withheld_print", {})
        if withheld or ocr.get("withheld_print"):
            if (os.getenv("GRAPHLEC_REVIEW_ONLY_CACHED_PRINT") != "1"
                    or withheld != ocr.get("withheld_print")
                    or any(not v or signature["base_sha256"].get(k) != v
                           or ocr["pages"].get(k) != "" for k, v in withheld.items())):
                raise RuntimeError("Review-only screens cannot be used for evaluation")
            for scene in current:
                if str(scene["representative_scene_number"]) in withheld:
                    scene["text_source"] = "withheld"
        if (ocr.get("prompt_sha256") != hashlib.sha256(PRINT_ONLY_PROMPT.encode()).hexdigest()
                or ocr.get("base_sha256") != signature["base_sha256"]):
            raise RuntimeError("Printed OCR inputs or prompt changed. Use a new output directory.")
        signature["printed_sha256"] = hashlib.sha256(config.printed_output.read_bytes()).hexdigest()
    elif saved.get("metadata", {}).get("printed_sha256"):
        raise RuntimeError("Comparison OCR cannot replace the regular slide cache.")
    expected = [(s["scene_number"], s["representative_scene_number"], s["text_source"]) for s in current]
    observed = [(s.get("scene_number"), s.get("representative_scene_number"), s.get("text_source"))
                for s in saved.get("scenes", [])]
    if (not current or expected != observed or any(s.get("text_image_has_annot") for s in saved["scenes"])
            or any(saved.get("metadata", {}).get(k) != v for k, v in signature.items())):
        raise RuntimeError(f"{path}: slide inputs or model changed. Use a new output directory or --force.")


class TextualizationPipeline:
    """슬라이드 텍스트화 파이프라인"""

    def __init__(self, config: Config = None):
        self.config = config or Config()

    def run(self) -> Dict:
        start_time = time.time()

        print("\n" + "="*70)
        print("🎓 슬라이드 텍스트화 파이프라인 (Stage 1)")
        print("="*70)
        print(f"📁 Slides : {self.config.slides_dir}")
        print(f"📂 Output : {self.config.output_dir}")

        # Stage 1: base 슬라이드 로드
        print("\n" + "-"*70)
        print("Stage 1: 슬라이드별 최초 기준 화면 로드")
        print("-"*70)

        slides = _source_slides(self.config)
        if not slides:
            raise ValueError(f"No base frames found in {self.config.slides_dir}")
        signature = extraction_signature(self.config, slides)

        # Stage 2: t1 추출 (텍스트 + 구조)
        print("\n" + "-"*70)
        print(f"Stage 2: 텍스트화 ({self.config.provider})")
        print("-"*70)

        extractor = T1Extractor(self.config)
        if self.config.printed_output is not None:
            printed = extractor.extract_printed(slides, signature, analyze=True)
            payload = json.dumps(printed, ensure_ascii=False, indent=2).encode()
            self.config.printed_output.write_bytes(payload)
            signature["printed_sha256"] = hashlib.sha256(payload).hexdigest()
        else:
            slides = extractor.extract_batch(slides)

        # Stage 3: 결과 저장
        print("\n" + "-"*70)
        print("Stage 3: 결과 저장")
        print("-"*70)

        for slide in slides:
            ts = slide["timestamp"]
            mins, secs = divmod(ts, 60)
            hrs, mins = divmod(mins, 60)
            slide["timestamp_formatted"] = f"{int(hrs):02d}:{int(mins):02d}:{secs:05.2f}"
            slide["slide_id"] = f"slide_{slide['slide_number']:03d}"
            slide["scene_id"] = f"scene/{int(slide.get('scene_number', slide['slide_number'])):04d}"

        slide_keyword_units = [
            {
                "text": s.get("t1") or "",
                "slide_id": s["slide_id"],
                "slide_number": s["slide_number"],
            }
            for s in slides
            if (s.get("t1") or "").strip()
        ]
        slide_topic_keyword_counts = get_topic_keyword_count_map(
            slide_keyword_units,
            min_freq=2,
            max_keywords=20,
            max_segment_ratio=1.0,
            min_keyword_len=2,
            candidate_pool_size=80,
            use_llm_filter=True,
        )
        for slide in slides:
            summary = summarize_topic_keyword_counts_for_text(
                slide.get("t1") or "",
                slide_topic_keyword_counts,
                min_keyword_len=2,
            )
            slide["slide_topic_keywords"] = summary["keywords"]
            slide["slide_topic_total_count_sum"] = summary["total_count_sum"]
            slide["slide_topic_keyword_scores"] = summary["keyword_scores"]
            slide["slide_topic_keyword_score"] = summary["score_sum"]

        total_time = time.time() - start_time

        result = {
            "metadata": {
                **signature,
                "slides_dir":      str(self.config.slides_dir),
                "processing_time": total_time,
                "total_scenes":    len(slides),
                "total_slides":    len({s.get("slide_canonical_number", s["slide_number"]) for s in slides}),
            },
            "slide_keyword_report": {
                "description": "slide_textualized t1 전체에서 추출한 반복 주제 키워드와 전체 등장 횟수",
                "min_freq": 2,
                "slide_topic_keywords": topic_keyword_count_items(slide_topic_keyword_counts),
            },
            "scenes": [
                {
                    "slide_id":            s["slide_id"],
                    "scene_id":            s.get("scene_id"),
                    "scene_type":          s.get("scene_type", "slide"),
                    "scene_number":        s.get("scene_number", s["slide_number"]),
                    "scene_index":         s.get("scene_index", s.get("scene_number", s["slide_number"])),
                    "slide_number":        s["slide_number"],
                    "slide_canonical_number": s.get("slide_canonical_number", s["slide_number"]),
                    "slide_visit_order":   s.get("slide_visit_order", 1),
                    "slide_is_revisit":    s.get("slide_is_revisit", False),
                    "representative_scene_number": s.get("representative_scene_number", s["slide_number"]),
                    "timestamp":           s["timestamp"],
                    "timestamp_formatted": s["timestamp_formatted"],
                    "image_path":          s["image_path"],
                    "print_source_sec":    s.get("print_source_sec", s["timestamp"]),
                    "base_ink":            s.get("base_ink", "not_applicable"),
                    "title":               s["title"],
                    "t1":                  s["t1"],
                    "t1_structure":        s["t1_structure"],
                    "slide_type":          s.get("slide_type", "text"),
                    "visual_assets":       s.get("visual_assets", []),
                    "slide_emphasis":      s.get("slide_emphasis", []),
                    "slide_topic_keywords": s.get("slide_topic_keywords", []),
                    "slide_topic_total_count_sum": s.get("slide_topic_total_count_sum", 0),
                    "slide_topic_keyword_scores": s.get("slide_topic_keyword_scores", {}),
                    "slide_topic_keyword_score": s.get("slide_topic_keyword_score", 0),
                    "text_source":         s.get("text_source", "base"),
                    "has_teacher_annotation": s.get("has_teacher_annotation", s.get("has_annot", False)),
                    "text_image_has_annot": s.get("text_image_has_annot", False),
                }
                for s in slides
            ]
        }

        output_path = self.config.output_dir / self.config.output_filename
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info(f"✓ Saved: {output_path}")

        structure_count = sum(1 for s in slides if s.get("t1_structure"))

        print("\n" + "="*70)
        print("✅ 텍스트화 완료!")
        print("="*70)
        print(f"\n📊 결과:")
        print(f"  • 슬라이드:      {len(slides)}개")
        image_only_count = sum(1 for s in slides if s.get("slide_type") == "image_only")
        mixed_count      = sum(1 for s in slides if s.get("slide_type") == "mixed")
        print(f"  • t1 추출:       {sum(1 for s in slides if s['t1'])}개")
        print(f"  • t1_structure:  {structure_count}개")
        print(f"  • image_only:    {image_only_count}개")
        print(f"  • mixed:         {mixed_count}개")
        print(f"\n📁 생성된 파일:")
        print(f"  • {output_path}")
        print(f"\n⏱️  처리 시간: {total_time:.2f}초")

        return result


# ============================================================================ #
#  메인                                                                         #
# ============================================================================ #

def main():
    import argparse
    from .config import DEFAULT_SLIDES_DIR, DEFAULT_OUTPUT_DIR

    parser = argparse.ArgumentParser(description="슬라이드 시각 정보 텍스트화")
    parser.add_argument("-s", "--slides", default=str(DEFAULT_SLIDES_DIR),
                        help=f"slide_extractor.py 출력 디렉토리 (default: {DEFAULT_SLIDES_DIR})")
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT_DIR),
                        help=f"결과 저장 디렉토리 (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--retries", type=int, default=3,
                        help="Gemini API 재시도 횟수 (default: 3)")
    parser.add_argument("--print-only", action="store_true",
                        help="기준 화면에서 인쇄 문자만 별도로 추출해 printed.json 생성")

    args = parser.parse_args()

    config = Config(
        slides_dir=Path(args.slides),
        output_dir=Path(args.output),
        max_retries=args.retries,
    )

    if not config.slides_dir.exists():
        print(f"❌ Slides folder not found: {config.slides_dir}")
        return

    if args.print_only:
        target = config.output_dir / "printed.json"
        if target.exists():
            raise FileExistsError(target)
        slides = SlideLoader(config.slides_dir).load()
        if not slides:
            raise ValueError(f"No base frames found in {config.slides_dir}")
        printed = T1Extractor(config).extract_printed(slides, extraction_signature(config, slides))
        target.write_text(json.dumps(printed, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    TextualizationPipeline(config).run()


if __name__ == "__main__":
    main()
