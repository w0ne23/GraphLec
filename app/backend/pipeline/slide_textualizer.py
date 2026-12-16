"""
슬라이드 텍스트화 파이프라인 (Stage 1)

슬라이드 이미지 내의 텍스트, 다이어그램, 표 등 시각 요소를
Gemini Vision을 통해 텍스트로 변환합니다.

Input:
  - output_slides/ 폴더: slide_extractor.py 출력 디렉토리
    ├── scene_001_base.jpg         ← annot 없을 때 사용
    ├── scene_001_annot_01.jpg
    ├── scene_001_annot_NN.jpg     ← 교수 필기/강조 프레임
    ├── metadata.json
    └── ...

  annot 프레임이 있으면 마지막 annot 프레임을 텍스트 추출 기준으로 사용한다.
  annot이 없으면 base 프레임을 사용한다.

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
import logging
import time
from io import BytesIO
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple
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
    provider: str = os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_PROVIDER", "gemini")
    model: str = os.getenv(
        "GRAPHLEC_SLIDE_TEXTUALIZER_MODEL",
        os.getenv("GRAPHLEC_OPENAI_TEXTUALIZER_MODEL", "gpt-4.1-mini"),
    )
    gemini_model: str = GEMINI_GENERATIVE_MODEL
    max_retries: int = 3
    retry_delay: float = 5.0
    # 동시에 처리할 고유 슬라이드 수. 1이면 순차 처리. 요청 한도(429)에 걸리면 줄일 것.
    workers: int = max(1, int(os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_WORKERS", "4")))
    # 출력 토큰 상한. 첫 상한은 일반 슬라이드가 충분히 들어가는 수준으로 두고,
    # 잘리면 원인에 따라 재시도한다 (T1Extractor._call_model 참고).
    #   - 반복 출력으로 잘림 → 상한을 올리지 않고 간략 모드로 재시도 (반복이 길어지며 낭비되는 것 방지)
    #   - 내용이 많아서 잘림 → ceiling까지 올려 재시도 → 그래도 잘리면 간략 모드
    # (gpt-4.1-mini 최대 32,768 / gemini-2.5-flash 최대 65,536, Gemini는 thinking 토큰 포함)
    openai_max_tokens: int = int(os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_OPENAI_MAX_TOKENS", "8192"))
    openai_max_tokens_ceiling: int = int(os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_OPENAI_MAX_TOKENS_CEILING", "32768"))
    gemini_max_tokens: int = int(os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_GEMINI_MAX_TOKENS", "32768"))
    gemini_max_tokens_ceiling: int = int(os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_GEMINI_MAX_TOKENS_CEILING", "65536"))
    # Gemini 2.5 thinking 토큰 예산. 비워 두면 모델 기본값(동적). 0이면 thinking 끔.
    # thinking 토큰은 출력 단가로 과금되고 max_output_tokens 한도에도 포함된다.
    gemini_thinking_budget: Optional[int] = (
        int(os.environ["GRAPHLEC_SLIDE_TEXTUALIZER_GEMINI_THINKING_BUDGET"])
        if os.getenv("GRAPHLEC_SLIDE_TEXTUALIZER_GEMINI_THINKING_BUDGET", "").strip()
        else None
    )

    def __post_init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)


# 두 프롬프트(annot 유무)가 공유하는 slide_type / raw_text / structure 규칙
_CONTENT_EXTRACTION_RULES = """
slide_type 판별 기준:
- "text"       : 인쇄된 텍스트가 주요 내용 (일반 강의 슬라이드)
- "image_only" : 사진/그림/삽화만 있고 인쇄 텍스트가 없거나 극히 적음
- "mixed"      : 텍스트와 이미지가 함께 있어 둘 다 중요한 내용을 전달

raw_text 추출 규칙:
- 제목, 본문, 불릿 포인트, 표 내용, 코드, 다이어그램 레이블, 그림 캡션을 모두 포함
- 원문 그대로 추출 (요약하지 말 것)
- 줄바꿈은 \\n으로 표시
- 불릿 포인트는 "- "로 시작하고, 하위 단계는 단계마다 공백 2칸씩 들여쓸 것
  예시) "- 상위 항목\\n  - 하위 항목\\n    - 세부 항목"
- 표는 한 행을 한 줄로 쓰고 셀은 " | "로 구분 (머리글 행 포함)
- image_only 슬라이드는 그림 안에 인쇄된 캡션/레이블 텍스트만 기재 (없으면 빈 문자열)

structure 추출 규칙:
- structure는 슬라이드의 구조를 "내용 그대로" 옮겨 적는 필드다. 형태를 묘사하지 말 것.
  나쁜 예) "항목과 설명을 두 열로 나눈 표가 있다"
  나쁜 예) "A에서 B로 화살표가 이어진다"
  나쁜 예) "각 구간의 내용을 대응시킨다"
  → 표가 있다는 사실이 아니라 각 행의 값을, 화살표가 있다는 사실이 아니라
    무엇이 무엇으로 어떤 의미로 이어지는지를, 대응시킨다는 말이 아니라 대응 내용 자체를 적을 것.
- 구조 종류별 형식 (여러 종류가 있으면 모두 적고, 줄을 바꿔 구분):
  - 표: 행마다 한 줄, "행 이름 | 열 이름: 값 | 열 이름: 값"
    예시) "[표: 표 제목]\\n항목A | 특징: 값1 | 시기: 값2\\n항목B | 특징: 값3 | 시기: 값4"
  - 계층 목록 (2단계 이상): 상위에서 하위까지의 경로를 " > "로 연결, 경로마다 한 줄
    예시) "[목록]\\n상위 항목 > 하위 항목 > 세부 내용"
  - 화살표/흐름/연결선: "A → B : 관계의 의미"
    의미가 슬라이드에 표시되지 않았으면 "의미 미표기"라고 적을 것 (추측해서 지어내지 말 것)
  - 순서가 있는 진행/구간/단계: 순서대로 한 줄씩 "구간 이름: 내용"
    예시) "[진행]\\n1단계: 내용\\n2단계: 내용\\n3단계: 내용"
  - 테두리 상자/그룹: "[그룹: 상자 제목 또는 역할] 포함된 항목들"
  - 그림/사진: "[그림] 보이는 대상, 동작, 그림 안의 텍스트"
    사진/그림이 있으면 반드시 [그림] 항목을 적을 것. 인물 사진이면 보이는 외형/자세/복장/배경을 적을 것.
    인물의 옷, 주요 사물(제품, 차량 등)의 눈에 띄는 색도 함께 적을 것 (예: "빨간 스포츠카", "검은 정장 차림의 남성")
    인물이나 대상의 이름은 캡션/슬라이드 제목/그림 안 텍스트로 확인될 때만 적고,
    근거를 괄호로 표시할 것 (예: "(캡션 근거)", "(슬라이드 제목 근거)")
- 목록 경로에 슬라이드 제목은 넣지 말고, 글머리표 기호(•, -, ▪ 등)도 빼고 적을 것
- 1단계 불릿만 있고 위 구조가 하나도 없으면 빈 문자열
- slide_type(text/image_only/mixed)과 관계없이 위 규칙을 그대로 적용할 것.
  그림이 함께 있어도 표/목록/화살표/진행 구조를 생략하거나 한 문장으로 줄이지 말 것.
- 공간 배치(왼쪽/오른쪽/위/아래)는 배치 자체가 의미를 가질 때만 적을 것.
"""

# annot 없는 슬라이드 (이미지 1장): t1 + slide_emphasis 동시 추출
T1_EXTRACTION_PROMPT = """
이 슬라이드 이미지에서 슬라이드 유형을 판별하고, 텍스트와 구조 정보, 시각적 강조 요소를 추출하라.
설명 없이 JSON만 출력.

출력 형식:
{
  "slide_type": "text" | "image_only" | "mixed",
  "title": "슬라이드 제목 (없으면 빈 문자열)",
  "raw_text": "슬라이드에 보이는 모든 텍스트 (위→아래, 좌→우 순서, 줄바꿈은 \\n)",
  "structure": "표/목록 계층/화살표/진행 순서/그룹/그림 내용을 structure 규칙의 형식대로 내용 그대로 옮겨 적은 텍스트",
  "visual_assets": [
    {
      "asset_type": "table" | "diagram" | "figure" | "list" | "chart" | "image" | "other",
      "title": "시각자료 제목/캡션 (없으면 빈 문자열)",
      "description": "이 시각자료 하나가 전달하는 내용",
      "raw_text": "시각자료 내부의 셀/레이블/캡션 텍스트",
      "table": {"headers": ["열 이름"], "rows": [["셀 값"]]},
      "chart": {"x_axis": "x축", "y_axis": "y축", "unit": "단위", "series": [{"name": "계열 이름", "values": ["x값: y값"], "trend": "추세"}]},
      "color_legend": [{"color": "red", "meaning": "이 색이 나타내는 의미"}],
      "visual_elements": [
        {
          "id": "e1",
          "parent_id": "이 요소를 감싸는 상위 요소의 id",
          "order": 1,
          "type": "arrow" | "box" | "icon" | "icon_group" | "line" | "layer" | "callout" | "label" | "text_block" | "table_cell" | "axis" | "marker" | "other",
          "shape": "rectangle" | "rounded_rectangle" | "circle" | "ellipse" | "diamond" | "triangle" | "cylinder" | "cloud" | "other",
          "label": "요소에 보이는 텍스트/이름 (아이콘/그림이면 무엇을 그린 것인지)",
          "role": "요소가 시각자료 안에서 맡는 역할",
          "meaning": "요소가 전달하는 의미",
          "fill_color": "red",
          "border_color": "black",
          "text_color": "white",
          "line_style": "solid" | "dashed" | "dotted" | "thick" | "double",
          "color_meaning": "이 요소의 색이 나타내는 의미"
        }
      ],
      "visual_relations": [
        {
          "source": "관계 시작 요소의 id",
          "target": "관계 대상 요소의 id",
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

""" + _CONTENT_EXTRACTION_RULES + """
visual_assets 추출 규칙:
- 슬라이드 안의 표/다이어그램/그림/차트/목록 등 독립적인 시각자료를 배열로 분리
- 한 슬라이드에 표와 다이어그램이 함께 있으면 항목 2개로 분리
- 일반 글머리표 목록(텍스트만 나열된 불릿)은 visual_assets에 넣지 말 것 (raw_text/structure에 이미 있음).
  목록이 도형/색/아이콘/화살표/번호 배지 등으로 시각화된 경우에만 "list"로 포함
- 시각자료가 없으면 빈 배열 []
- description은 각 시각자료의 의미를 요약하고, raw_text는 내부에 보이는 텍스트를 원문에 가깝게 기재
  (표는 table 필드에만 작성하고 raw_text는 빈 문자열로 둘 것 — 표 텍스트는 table로부터 자동 생성된다)
- visual_elements는 화살표, 박스, 아이콘, 레이어, 말풍선, 라벨, 선, 축 등 질문 대상이 될 수 있는 시각 요소를 분리
- visual_relations는 화살표/선/위치/포함 관계가 무엇을 연결하고 무엇을 의미하는지 분리
- layout은 상단/중앙/하단/좌/우 등 공간 배치가 의미를 갖는 경우에만 작성
- table: asset_type이 "table"이면 반드시 작성
  - headers는 머리글 행의 열 이름, rows는 각 행의 셀 값을 headers 순서대로 나열
  - 행 이름(첫 열)도 셀로 포함하고, 병합된 셀은 해당하는 각 행에 같은 값을 반복해서 채울 것
  - 머리글이 없으면 headers는 빈 배열 []
  - table을 작성한 시각자료에는 셀마다 table_cell 요소를 만들지 말 것 (table과 중복)
- chart: asset_type이 "chart"일 때만 작성. 축 이름, 단위, 계열별 값(읽을 수 있는 만큼)과 추세
- visual_elements 작성 규칙:
  - id는 요소마다 고유하게 "e1", "e2", ... 로 부여
  - parent_id: 다른 요소(상자/레이어/그룹) 안에 포함된 요소면 그 상위 요소의 id
  - order: 순서/단계/진행이 있는 요소면 1부터 순서 번호
  - shape: 모양이 의미를 갖거나 요소 구분에 필요할 때 (예: 판단=diamond, 저장소=cylinder)
  - 아이콘/그림 요소는 label에 무엇을 그린 것인지 적을 것 (예: "서버 아이콘", "사람 아이콘")
- 색 규칙:
  - 색 이름은 다음 중에서만 고를 것: red, orange, yellow, green, blue, navy, purple, pink, brown, gray, black, white
  - 원/상자/레이어 등 도형 안이 색으로 칠해져 있으면(흰색·투명이 아니면) 반드시 fill_color를 기재할 것.
    색이 서로 다른 도형이 여러 개면 도형마다 각각 기재할 것 (색이 다르다는 것 자체가 구분 정보다)
  - 테두리/선/글자는 검정·회색이 아닌 색일 때만 border_color/text_color를 기재
  - 흰 채움, 검정 글자, 검정 테두리 같은 기본 색은 기재하지 말 것
  - 색이 그룹/상태/단계/대비/중요도 등을 구분하는 데 쓰였으면 각 요소의 color_meaning에 그 의미를 적고,
    같은 색이 여러 요소에 같은 의미로 쓰였으면 color_legend에도 정리할 것
  - 범례가 있으면 color_legend에 {"color": 색, "meaning": 레이블}로 옮길 것.
    색 견본(점/네모/선) 옆에 레이블이 붙은 것, 레이블 글자 자체가 색으로 구분된 것 모두 범례로 볼 것
  - 순수 장식용 색이면 color_meaning은 생략
- line_style: 점선/굵은 선 등 선 모양이 실선과 구분되는 의미를 가질 때 기재하고 그 의미는 meaning에 적을 것
- visual_relations의 source/target에는 visual_elements의 id를 쓸 것
- 도형이 다른 도형 안에 있거나 서로 겹치면 visual_relations에 반드시 적을 것:
  포함은 visual_cue "containment", 겹침/교차는 visual_cue "position"으로 하고,
  무엇이 무엇을 포함하는지/어떻게 겹치는지를 meaning에 적을 것.
  같은 요소들의 여러 배치(경우1, 경우2…)를 비교하는 그림이면 배치마다 관계를 각각 적을 것
- 해당 사항이 없는 필드(table, chart, color_legend, parent_id, order, shape, 색, line_style, color_meaning)는
  빈 값으로 채우지 말고 필드 자체를 생략할 것

손글씨/필기 처리:
- 슬라이드 위에 교수가 직접 쓴 손글씨, 밑줄, 동그라미, 화살표 등 필기는 모두 무시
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
- color: 텍스트 색상이 강조 이유일 때만 기재, 아니면 null.
  색 이름은 red, orange, yellow, green, blue, navy, purple, pink, brown, gray, black, white 중에서 고를 것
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
  "structure": "표/목록 계층/화살표/진행 순서/그룹/그림 내용을 structure 규칙의 형식대로 내용 그대로 옮겨 적은 텍스트",
  "visual_assets": [
    {
      "asset_type": "table" | "diagram" | "figure" | "list" | "chart" | "image" | "other",
      "title": "시각자료 제목/캡션 (없으면 빈 문자열)",
      "description": "이 시각자료 하나가 전달하는 내용",
      "raw_text": "시각자료 내부의 셀/레이블/캡션 텍스트",
      "table": {"headers": ["열 이름"], "rows": [["셀 값"]]},
      "chart": {"x_axis": "x축", "y_axis": "y축", "unit": "단위", "series": [{"name": "계열 이름", "values": ["x값: y값"], "trend": "추세"}]},
      "color_legend": [{"color": "red", "meaning": "이 색이 나타내는 의미"}],
      "visual_elements": [
        {
          "id": "e1",
          "parent_id": "이 요소를 감싸는 상위 요소의 id",
          "order": 1,
          "type": "arrow" | "box" | "icon" | "icon_group" | "line" | "layer" | "callout" | "label" | "text_block" | "table_cell" | "axis" | "marker" | "other",
          "shape": "rectangle" | "rounded_rectangle" | "circle" | "ellipse" | "diamond" | "triangle" | "cylinder" | "cloud" | "other",
          "label": "요소에 보이는 텍스트/이름 (아이콘/그림이면 무엇을 그린 것인지)",
          "role": "요소가 시각자료 안에서 맡는 역할",
          "meaning": "요소가 전달하는 의미",
          "fill_color": "red",
          "border_color": "black",
          "text_color": "white",
          "line_style": "solid" | "dashed" | "dotted" | "thick" | "double",
          "color_meaning": "이 요소의 색이 나타내는 의미"
        }
      ],
      "visual_relations": [
        {
          "source": "관계 시작 요소의 id",
          "target": "관계 대상 요소의 id",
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
""" + _CONTENT_EXTRACTION_RULES + """
[visual_assets]
  - 표는 table 필드에만 작성하고 시각자료의 raw_text는 빈 문자열로 둘 것 (표 텍스트는 table로부터 자동 생성된다).
  - 일반 글머리표 목록(텍스트만 나열된 불릿)은 visual_assets에 넣지 말 것 (raw_text/structure에 이미 있음).
    목록이 도형/색/아이콘/화살표/번호 배지 등으로 시각화된 경우에만 "list"로 포함
  - visual_assets는 Image 2 (LAST_ANNOT)의 완전 전개 상태를 기준으로 추출하되,
    교수 필기/손글씨/강의 중 추가된 선과 도형은 포함하지 말 것.
  - 한 슬라이드에 표/다이어그램/그림/차트/목록이 여러 개 있으면 visual_assets 배열에 각각 분리할 것.
  - 시각자료가 없으면 빈 배열 [].
  - visual_elements는 화살표, 박스, 아이콘, 레이어, 말풍선, 라벨, 선, 축 등 질문 대상이 될 수 있는 시각 요소를 분리할 것.
  - visual_relations는 화살표/선/위치/포함 관계가 무엇을 연결하고 무엇을 의미하는지 분리할 것.
  - layout은 상단/중앙/하단/좌/우 등 공간 배치가 의미를 갖는 경우에만 작성할 것.
  - 색/선 스타일은 슬라이드 원래 디자인의 것만 기재하고, 교수 필기의 색(빨간 펜 등)은 포함하지 말 것.
  - table: asset_type이 "table"이면 반드시 작성
    - headers는 머리글 행의 열 이름, rows는 각 행의 셀 값을 headers 순서대로 나열
    - 행 이름(첫 열)도 셀로 포함하고, 병합된 셀은 해당하는 각 행에 같은 값을 반복해서 채울 것
    - 머리글이 없으면 headers는 빈 배열 []
    - table을 작성한 시각자료에는 셀마다 table_cell 요소를 만들지 말 것 (table과 중복)
  - chart: asset_type이 "chart"일 때만 작성. 축 이름, 단위, 계열별 값(읽을 수 있는 만큼)과 추세
  - visual_elements 작성 규칙:
    - id는 요소마다 고유하게 "e1", "e2", ... 로 부여
    - parent_id: 다른 요소(상자/레이어/그룹) 안에 포함된 요소면 그 상위 요소의 id
    - order: 순서/단계/진행이 있는 요소면 1부터 순서 번호
    - shape: 모양이 의미를 갖거나 요소 구분에 필요할 때 (예: 판단=diamond, 저장소=cylinder)
    - 아이콘/그림 요소는 label에 무엇을 그린 것인지 적을 것 (예: "서버 아이콘", "사람 아이콘")
  - 색 규칙:
    - 색 이름은 다음 중에서만 고를 것: red, orange, yellow, green, blue, navy, purple, pink, brown, gray, black, white
    - 원/상자/레이어 등 도형 안이 색으로 칠해져 있으면(흰색·투명이 아니면) 반드시 fill_color를 기재할 것.
      색이 서로 다른 도형이 여러 개면 도형마다 각각 기재할 것 (색이 다르다는 것 자체가 구분 정보다)
    - 테두리/선/글자는 검정·회색이 아닌 색일 때만 border_color/text_color를 기재
    - 흰 채움, 검정 글자, 검정 테두리 같은 기본 색은 기재하지 말 것
    - 색이 그룹/상태/단계/대비/중요도 등을 구분하는 데 쓰였으면 각 요소의 color_meaning에 그 의미를 적고,
      같은 색이 여러 요소에 같은 의미로 쓰였으면 color_legend에도 정리할 것
    - 범례가 있으면 color_legend에 {"color": 색, "meaning": 레이블}로 옮길 것.
      색 견본(점/네모/선) 옆에 레이블이 붙은 것, 레이블 글자 자체가 색으로 구분된 것 모두 범례로 볼 것
    - 순수 장식용 색이면 color_meaning은 생략
  - line_style: 점선/굵은 선 등 선 모양이 실선과 구분되는 의미를 가질 때 기재하고 그 의미는 meaning에 적을 것
  - visual_relations의 source/target에는 visual_elements의 id를 쓸 것
  - 도형이 다른 도형 안에 있거나 서로 겹치면 visual_relations에 반드시 적을 것:
    포함은 visual_cue "containment", 겹침/교차는 visual_cue "position"으로 하고,
    무엇이 무엇을 포함하는지/어떻게 겹치는지를 meaning에 적을 것.
    같은 요소들의 여러 배치(경우1, 경우2…)를 비교하는 그림이면 배치마다 관계를 각각 적을 것
  - 해당 사항이 없는 필드(table, chart, color_legend, parent_id, order, shape, 색, line_style, color_meaning)는
    빈 값으로 채우지 말고 필드 자체를 생략할 것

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
  - color: 텍스트 색상이 강조 이유일 때만 기재, 아니면 null.
    색 이름은 red, orange, yellow, green, blue, navy, purple, pink, brown, gray, black, white 중에서 고를 것
"""


# 출력이 토큰 상한에서 잘렸을 때 재시도용으로 이미지 뒤에 덧붙이는 간략 모드 지시.
# 핵심 내용(raw_text, structure)은 유지하고 부가 정보만 줄인다.
# (프롬프트 본문 뒤에 따로 붙여서, 본문 prefix에 대한 프롬프트 캐시가 그대로 적용되게 한다)
T1_COMPACT_SUFFIX = """

[간략 모드] 이전 응답이 너무 길어 잘렸다. 위 형식을 유지하되 아래처럼 줄여서 출력할 것:
- raw_text와 structure는 위 규칙 그대로 빠짐없이 작성 (줄이지 말 것)
- visual_elements는 질문 대상이 될 핵심 요소만 남길 것
- shape/line_style/색 필드는 의미를 전달하는 경우(color_meaning이 있는 경우)에만 남길 것
- table/chart는 생략하지 말 것
- 같은 항목을 반복해서 출력하지 말 것
- visual_relations는 화살표/선으로 명시된 관계만 남길 것
- layout은 생략 (빈 객체 {})
"""


# ============================================================================ #
#  슬라이드 로더                                                                 #
# ============================================================================ #

class SlideLoader:
    """
    slide_extractor.py 출력 디렉토리에서 텍스트 추출 대상 이미지 로드.

    선택 전략:
      - annot 프레임이 있는 슬라이드 → 마지막 annot 프레임 사용
      - annot이 없는 슬라이드 → base 프레임 사용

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

        slide_number_lookup = self._build_slide_number_lookup(metadata)

        # scene_index 기준으로 base / annot 분류
        base_entries: Dict[int, dict] = {}
        annot_entries: Dict[int, List[dict]] = {}

        for entry in metadata:
            idx = entry.get("scene_index")
            if idx is None:
                continue
            if entry.get("capture_type") == "base":
                base_entries[idx] = entry
            elif entry.get("capture_type") in ("annot", "annotation"):
                annot_entries.setdefault(idx, []).append(entry)

        scene_records = []
        for scene_num in sorted(base_entries.keys()):
            base = base_entries[scene_num]
            annots = annot_entries.get(scene_num, [])
            scene_type = base.get("scene_type", "slide")

            if annots:
                last_annot = max(
                    annots,
                    key=lambda x: (
                        int(x.get("annot_index", 0) or 0),
                        float(x.get("timestamp_sec", 0.0) or 0.0),
                    ),
                )
                target = last_annot
                source = f"last_annot (annot_index={last_annot.get('annot_index')})"
                text_image_has_annot = True
            else:
                target = base
                source = "base"
                text_image_has_annot = False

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
                "target_entry": target,
                "has_annot": bool(annots),
                "has_teacher_annotation": bool(annots),
                "text_image_has_annot": text_image_has_annot,
                "text_source": source,
            })

        # 같은 slide family는 가장 정보가 많은 representative scene 하나만 LLM 입력으로 사용
        canonical_representatives: Dict[int, dict] = {}
        for record in scene_records:
            if record.get("scene_type") == "video":
                continue
            canonical = record["slide_canonical_number"]
            current = canonical_representatives.get(canonical)
            score = (
                1 if record["text_image_has_annot"] else 0,
                float(record["timestamp"]),
                int(record["scene_number"]),
            )
            if current is None or score > current["_rep_score"]:
                canonical_representatives[canonical] = {
                    "_rep_score": score,
                    "scene_number": record["scene_number"],
                    "target_entry": record["target_entry"],
                    "base_entry": record["base_entry"],
                    "text_image_has_annot": record["text_image_has_annot"],
                    "has_teacher_annotation": record["has_teacher_annotation"],
                    "text_source": record["text_source"],
                }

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

            image_path = self.slides_dir / rep["target_entry"]["filename"]
            if not image_path.exists():
                logger.warning(f"파일 없음: {image_path}, base로 재시도")
                image_path = self.slides_dir / rep["base_entry"]["filename"]
                if not image_path.exists():
                    logger.warning(f"base도 없음: {image_path}, 스킵")
                    continue
                record["text_source"] = "base (fallback)"

            base_image_path = self.slides_dir / rep["base_entry"]["filename"]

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
                "image":          Image.open(image_path).convert("RGB"),
                "base_image":     Image.open(base_image_path).convert("RGB"),
                "has_annot":      record["has_annot"],
                "has_teacher_annotation": record["has_teacher_annotation"],
                "text_image_has_annot": rep["text_image_has_annot"],
                "text_source":    rep["text_source"],
            })

        slides.sort(key=lambda x: x["scene_number"])
        last_annot_count = sum(1 for s in slides if "annot" in s["text_source"])
        base_count = len(slides) - last_annot_count
        logger.info(
            f"✓ Loaded {len(slides)} scenes from metadata.json "
            f"(unique slides: {len(canonical_representatives)}, "
            f"last_annot: {last_annot_count}, base: {base_count})"
        )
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
        """
        metadata 없을 때 파일명 패턴으로 폴백.
        annot 있으면 마지막 annot, 없으면 base 사용.
        """
        base_pattern  = re.compile(r'slide_(\d+)_base\.(jpg|png)', re.IGNORECASE)
        annot_pattern = re.compile(r'slide_(\d+)_annot_(\d+)\.(jpg|png)', re.IGNORECASE)

        base_files: Dict[int, Path] = {}
        annot_files: Dict[int, List[tuple]] = {}  # {slide_num: [(annot_idx, path), ...]}

        for file in self.slides_dir.iterdir():
            m = base_pattern.match(file.name)
            if m:
                base_files[int(m.group(1))] = file
                continue
            m = annot_pattern.match(file.name)
            if m:
                num, idx = int(m.group(1)), int(m.group(2))
                annot_files.setdefault(num, []).append((idx, file))

        slides = []
        for slide_num in sorted(base_files.keys()):
            base_path = base_files[slide_num]
            annots = annot_files.get(slide_num, [])

            if annots:
                last_annot_path = max(annots, key=lambda x: x[0])[1]
                target_path = last_annot_path
                source = f"last_annot"
                text_image_has_annot = True
            else:
                target_path = base_path
                source = "base"
                text_image_has_annot = False

            slides.append({
                "scene_number": slide_num,
                "scene_index": slide_num,
                "scene_type": "slide",
                "slide_number": slide_num,
                "slide_canonical_number": slide_num,
                "slide_visit_order": 1,
                "slide_is_revisit": False,
                "representative_scene_number": slide_num,
                "timestamp":    0.0,
                "image_path":   str(target_path),
                "image":        Image.open(target_path).convert("RGB"),
                "base_image":   Image.open(base_path).convert("RGB"),
                "has_annot":    bool(annots),
                "has_teacher_annotation": bool(annots),
                "text_image_has_annot": text_image_has_annot,
                "text_source":  source,
            })

        last_annot_count = sum(1 for s in slides if "annot" in s["text_source"])
        base_count = len(slides) - last_annot_count
        logger.info(
            f"✓ Loaded {len(slides)} slides from filenames "
            f"(last_annot: {last_annot_count}, base: {base_count})"
        )
        return slides


# ============================================================================ #
#  t1 추출기 (Gemini Vision)                                                    #
# ============================================================================ #

class FatalAPIError(RuntimeError):
    """인증 실패/크레딧 소진/권한 없음처럼 재시도해도 소용없는 API 오류.

    이 오류가 나면 나머지 슬라이드도 모두 같은 이유로 실패하므로 즉시 중단한다.
    (중단하지 않으면 빈 결과가 저장되고, 다음 실행에서 이미 완료된 단계로 보고 건너뛴다)
    """


_FATAL_STATUS_CODES = {401, 402, 403}


def _api_status_code(exc: Exception) -> Optional[int]:
    """OpenAI(status_code) / google-genai(code) 예외에서 HTTP 상태 코드를 꺼낸다."""
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _raise_if_fatal(exc: Exception, provider: str) -> None:
    code = _api_status_code(exc)
    if code in _FATAL_STATUS_CODES:
        raise FatalAPIError(
            f"{provider} API 오류 {code} — 인증/크레딧/권한 문제로 재시도하지 않고 중단합니다: {exc}"
        ) from exc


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

    def _build_openai_content(
        self, prompt: str, image: Image.Image, base_image: Image.Image = None, suffix: str = ""
    ) -> list:
        # 고정된 프롬프트 본문을 맨 앞에 둬야 요청 간 prefix가 같아져 프롬프트 캐시가 적용된다.
        content = [{"type": "text", "text": prompt}]
        if base_image is not None:
            content += [
                {"type": "text", "text": "Image 1 (BASE):"},
                {"type": "image_url", "image_url": {"url": self._image_to_data_url(base_image), "detail": "high"}},
                {"type": "text", "text": "Image 2 (LAST_ANNOT):"},
                {"type": "image_url", "image_url": {"url": self._image_to_data_url(image), "detail": "high"}},
            ]
        else:
            content.append(
                {"type": "image_url", "image_url": {"url": self._image_to_data_url(image), "detail": "high"}}
            )
        if suffix:
            content.append({"type": "text", "text": suffix})
        return content

    def _request_openai(
        self, prompt: str, image: Image.Image, base_image: Image.Image, max_tokens: int, suffix: str = ""
    ) -> Tuple[str, bool]:
        """OpenAI 호출 (예외 시 재시도). (응답 텍스트, 토큰 상한으로 잘렸는지) 반환."""
        content = self._build_openai_content(prompt, image, base_image, suffix)
        last_exc = None
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=[{"role": "user", "content": content}],
                    response_format={"type": "json_object"},
                    max_completion_tokens=max_tokens,
                    temperature=0,
                )
                try:
                    from .cost_report import record_model_call

                    record_model_call(
                        stage="stage2a_slide_textualizer",
                        provider="openai",
                        model=self.config.model,
                        response=response,
                        image_count=2 if base_image is not None else 1,
                        prompt_chars=len(prompt) + len(suffix),
                    )
                except Exception:
                    pass
                choice = response.choices[0]
                truncated = getattr(choice, "finish_reason", None) == "length"
                return (choice.message.content or "").strip(), truncated
            except Exception as e:
                _raise_if_fatal(e, "OpenAI")
                last_exc = e
                logger.warning(
                    f"  ⚠ OpenAI call failed "
                    f"(attempt {attempt+1}/{self.config.max_retries}): {e}"
                )
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
        raise last_exc

    @staticmethod
    def _gemini_truncated(response: Any) -> bool:
        try:
            reason = response.candidates[0].finish_reason
        except (AttributeError, IndexError, TypeError):
            return False
        name = getattr(reason, "name", None) or str(reason or "")
        return name.upper().endswith("MAX_TOKENS")

    def _request_gemini(
        self, prompt: str, image: Image.Image, base_image: Image.Image, max_tokens: int, suffix: str = ""
    ) -> Tuple[str, bool]:
        """Gemini 호출 (예외 시 재시도). (응답 텍스트, 토큰 상한으로 잘렸는지) 반환.

        Gemini 2.5의 thinking 토큰도 max_output_tokens 한도에 포함된다.
        고정된 프롬프트 본문을 맨 앞에 둬서 implicit 프롬프트 캐시가 적용되게 한다.
        """
        if base_image is not None:
            contents = [
                prompt,
                "Image 1 (BASE):", base_image,
                "Image 2 (LAST_ANNOT):", image,
            ]
        else:
            contents = [prompt, image]
        if suffix:
            contents.append(suffix)

        last_exc = None
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.config.gemini_model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        max_output_tokens=max_tokens,
                        thinking_config=(
                            types.ThinkingConfig(thinking_budget=self.config.gemini_thinking_budget)
                            if self.config.gemini_thinking_budget is not None
                            else None
                        ),
                    )
                )
                try:
                    from .cost_report import record_model_call

                    record_model_call(
                        stage="stage2a_slide_textualizer",
                        provider="google",
                        model=self.config.gemini_model,
                        response=response,
                        image_count=2 if base_image is not None else 1,
                        prompt_chars=len(prompt) + len(suffix),
                    )
                except Exception:
                    pass
                return (response.text or "").strip(), self._gemini_truncated(response)
            except Exception as e:
                _raise_if_fatal(e, "Gemini")
                last_exc = e
                logger.warning(
                    f"  ⚠ Gemini call failed "
                    f"(attempt {attempt+1}/{self.config.max_retries}): {e}"
                )
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay * (attempt + 1))
        raise last_exc

    def _token_limits(self) -> Tuple[int, int]:
        if self.provider == "openai":
            first = self.config.openai_max_tokens
            ceiling = self.config.openai_max_tokens_ceiling
        else:
            first = self.config.gemini_max_tokens
            ceiling = self.config.gemini_max_tokens_ceiling
        return first, max(first, ceiling)

    @staticmethod
    def _looks_repetitive(text: str, tail_chars: int = 6000, probe_len: int = 60, min_repeats: int = 3) -> bool:
        """잘린 응답이 같은 내용을 반복하다 끊긴 것인지 추정.

        응답 끝부분에서 조각 하나를 떼어, 끝부분 안에 min_repeats번 이상 나오면 반복으로 본다.
        맨 끝은 항목 중간에서 잘렸을 수 있어 조금 앞에서 조각을 뗀다.
        """
        tail = (text or "")[-tail_chars:]
        if len(tail) < probe_len * (min_repeats + 2):
            return False
        probe = tail[-(probe_len * 3):-(probe_len * 2)]
        if not probe.strip():
            return False
        return tail.count(probe) >= min_repeats

    def _call_model(
        self, image: Image.Image, base_image: Image.Image = None, slide_label: str = ""
    ) -> Tuple[str, bool]:
        """잘림 감지 + 원인별 재시도 포함 Vision 호출. (응답 텍스트, 최종적으로도 잘렸는지) 반환.

        base_image가 주어지면 annot 있는 슬라이드 — 2장 프롬프트 사용:
          Image 1 (BASE)      → slide_emphasis 추출
          Image 2 (LAST_ANNOT)→ t1 텍스트 추출
        base_image가 없으면 단일 이미지 프롬프트 사용.

        응답이 토큰 상한에서 잘리면 (finish_reason):
          - 반복 출력으로 잘림 → 같은 상한으로 간략 모드 재시도
            (상한을 올려봐야 반복만 길어져 비용이 낭비되므로)
          - 내용이 많아서 잘림 → 상한을 ceiling까지 올려 재시도 → 그래도 잘리면 간략 모드
        그래도 잘리면 마지막 응답을 반환하고 경고를 남긴다 (json_repair로 복구 시도됨).
        """
        prompt = T1_EXTRACTION_PROMPT_WITH_ANNOT if base_image is not None else T1_EXTRACTION_PROMPT
        request = self._request_openai if self.provider == "openai" else self._request_gemini
        first, ceiling = self._token_limits()

        max_tokens, mode = first, "normal"
        while True:
            suffix = T1_COMPACT_SUFFIX if mode == "compact" else ""
            text, truncated = request(prompt, image, base_image, max_tokens, suffix)
            if not truncated:
                if (max_tokens, mode) != (first, "normal"):
                    logger.info(
                        f"  ↻ {slide_label} 잘림 재시도 성공 (mode={mode}, max_tokens={max_tokens})"
                    )
                return text, False

            if mode == "compact":
                break
            if self._looks_repetitive(text):
                reason, mode = "반복 출력", "compact"
            elif max_tokens < ceiling:
                reason, max_tokens = "내용 과다", ceiling
            else:
                reason, mode = "내용 과다", "compact"
            logger.warning(
                f"  ⚠ {slide_label} 출력이 토큰 상한에서 잘림 ({reason}) "
                f"→ 재시도 (mode={mode}, max_tokens={max_tokens})"
            )

        logger.warning(
            f"  ⚠ {slide_label} 간략 모드에서도 출력이 잘림 — 뒤쪽 필드가 누락됐을 수 있음 "
            f"(t1_output_truncated=True로 표시)"
        )
        return text, True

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
                    "color":  T1Extractor._normalize_color(item.get("color")) or None,
                    "bbox":   item.get("bbox"),
                }
            else:
                if t not in buckets[key]["types"]:
                    buckets[key]["types"].append(t)
                # color가 있으면 채움 (첫 항목에 없을 수도 있으므로)
                if not buckets[key]["color"] and item.get("color"):
                    buckets[key]["color"] = T1Extractor._normalize_color(item.get("color")) or None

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

    # ------------------------------------------------------------------ #
    #  visual_assets 정규화 + 검색용 텍스트 생성                             #
    #  모델에게는 구조화 필드만 받고, 이후 단계가 쓰는 텍스트(raw_text,        #
    #  visual_elements_text 등)는 여기서 정해진 형식으로 만든다.             #
    # ------------------------------------------------------------------ #

    _COLOR_LABELS = {
        "red": "빨강", "orange": "주황", "yellow": "노랑", "green": "초록", "blue": "파랑",
        "navy": "남색", "purple": "보라", "pink": "분홍", "brown": "갈색", "gray": "회색",
        "black": "검정", "white": "흰색",
    }
    # 의미 없는 기본 색: 모델이 규칙을 어기고 적어도 정규화 단계에서 버린다
    _DEFAULT_COLORS = {
        "fill_color": {"white", "transparent", "none"},
        "text_color": {"black"},
        "border_color": {"black"},
    }
    _ELEMENT_OPTIONAL_STR_FIELDS = (
        "parent_id", "shape", "fill_color", "border_color", "text_color", "line_style", "color_meaning",
    )

    @staticmethod
    def _clean_str(value: Any) -> str:
        if value is None or isinstance(value, (dict, list)):
            return ""
        return str(value).strip()

    # 셀 안의 글머리표 기호 (하이픈은 범위·음수 표기와 겹쳐서 제외)
    _BULLET_RE = re.compile(r"(?:^|(?<=\s))[•▪■□▶◦●○·]\s*")

    @classmethod
    def _clean_cell(cls, value: Any) -> str:
        text = cls._BULLET_RE.sub("", cls._clean_str(value))
        return re.sub(r"\s{2,}", " ", text).strip()

    # 모델이 목록 밖 이름을 쓴 경우 12개 기본 색으로 맞춘다 (목록에도 없으면 소문자 그대로 둔다)
    _COLOR_SYNONYMS = {
        "grey": "gray", "silver": "gray", "dark gray": "gray", "light gray": "gray",
        "dark blue": "navy", "navy blue": "navy",
        "light blue": "blue", "sky blue": "blue", "skyblue": "blue", "cyan": "blue", "teal": "blue",
        "dark red": "red", "crimson": "red", "scarlet": "red", "maroon": "brown",
        "gold": "yellow", "amber": "orange",
        "violet": "purple", "lavender": "purple", "magenta": "pink",
        "lime": "green", "dark green": "green", "light green": "green", "olive": "green",
        "beige": "brown",
        "빨강": "red", "빨간색": "red", "주황": "orange", "주황색": "orange", "노랑": "yellow", "노란색": "yellow",
        "초록": "green", "초록색": "green", "파랑": "blue", "파란색": "blue", "남색": "navy", "보라": "purple",
        "보라색": "purple", "분홍": "pink", "분홍색": "pink", "갈색": "brown", "회색": "gray", "검정": "black",
        "검은색": "black", "흰색": "white", "하얀색": "white",
    }

    @classmethod
    def _normalize_color(cls, color: Any) -> str:
        value = cls._clean_str(color).lower()
        if value in ("", "null", "none"):
            return ""
        return cls._COLOR_SYNONYMS.get(value, value)

    @classmethod
    def _color_text(cls, color: str) -> str:
        """'red' → '빨강(red)'. 목록 밖의 값은 그대로 둔다."""
        key = color.strip().lower()
        label = cls._COLOR_LABELS.get(key)
        return f"{label}({key})" if label else color

    @classmethod
    def _normalize_visual_elements(cls, elements: Any) -> List[Dict]:
        if not isinstance(elements, list):
            return []

        normalized: List[Dict] = []
        used_ids: set = set()
        for item in elements:
            if isinstance(item, str):
                item = {"label": item}
            if not isinstance(item, dict):
                continue

            entry: Dict[str, Any] = {
                "type": cls._clean_str(item.get("type") or "other").lower(),
                "label": cls._clean_str(item.get("label") or item.get("text") or item.get("name")),
                "role": cls._clean_str(item.get("role")),
                "meaning": cls._clean_str(item.get("meaning") or item.get("description")),
            }
            if not any(entry.get(k) for k in ("label", "role", "meaning")):
                continue

            # id: 관계/포함 관계 참조용. 없거나 중복이면 순번으로 부여
            elem_id = cls._clean_str(item.get("id"))
            if not elem_id or elem_id in used_ids:
                elem_id = f"e{len(normalized) + 1}"
                while elem_id in used_ids:
                    elem_id += "_"
            used_ids.add(elem_id)
            entry = {"id": elem_id, **entry}

            for key in cls._ELEMENT_OPTIONAL_STR_FIELDS:
                value = cls._clean_str(item.get(key))
                if key in ("fill_color", "border_color", "text_color"):
                    value = cls._normalize_color(value)
                elif key in ("shape", "line_style"):
                    value = value.lower()
                if value in cls._DEFAULT_COLORS.get(key, ()):
                    continue
                if value:
                    entry[key] = value

            order = item.get("order")
            try:
                if order is not None and str(order).strip() != "":
                    entry["order"] = int(float(order))
            except (TypeError, ValueError):
                pass

            normalized.append(entry)

        # 존재하지 않는 요소를 가리키는 parent_id는 버림
        valid_ids = {e["id"] for e in normalized}
        for e in normalized:
            if e.get("parent_id") and (e["parent_id"] not in valid_ids or e["parent_id"] == e["id"]):
                e.pop("parent_id")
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
                "source": cls._clean_str(item.get("source") or item.get("from")),
                "target": cls._clean_str(item.get("target") or item.get("to")),
                "relation": cls._clean_str(item.get("relation") or item.get("type")),
                "visual_cue": cls._clean_str(item.get("visual_cue") or item.get("cue")).lower(),
                "direction": cls._clean_str(item.get("direction")).lower(),
                "meaning": cls._clean_str(item.get("meaning") or item.get("description")),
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

    @classmethod
    def _normalize_table(cls, table: Any) -> Optional[Dict]:
        """{"headers": [...], "rows": [[...], ...]} 형태로 정규화. 내용이 없으면 None."""
        if not isinstance(table, dict):
            return None
        headers = table.get("headers") or table.get("columns") or []
        headers = [cls._clean_str(h) for h in headers] if isinstance(headers, list) else []
        rows_in = table.get("rows") or []
        rows: List[List[str]] = []
        if isinstance(rows_in, list):
            for row in rows_in:
                if isinstance(row, dict):  # {"열 이름": 값} 형태로 온 경우
                    if not headers:
                        headers = [cls._clean_str(k) for k in row.keys()]
                    cells = [cls._clean_cell(row.get(h)) for h in headers]
                elif isinstance(row, list):
                    cells = [cls._clean_cell(c) for c in row]
                else:
                    continue
                if any(cells):
                    rows.append(cells)
        if not rows and not any(headers):
            return None
        # 모델이 행 이름 열(첫 열)을 headers에서 빠뜨리는 경우 보정:
        # 행의 과반이 headers보다 셀이 정확히 1개 많으면 첫 열을 이름 없는 행 이름 열로 본다.
        # (보정하지 않으면 셀 값이 한 칸씩 밀려 엉뚱한 열 이름에 붙는다)
        if headers and rows:
            plus_one = sum(1 for r in rows if len(r) == len(headers) + 1)
            if plus_one * 2 > len(rows):
                headers = [""] + headers
        return {"headers": headers, "rows": rows}

    @staticmethod
    def _table_text(table: Optional[Dict]) -> str:
        """행마다 한 줄, '열 이름: 값 | 열 이름: 값' 형식 (첫 열이 보통 행 이름)."""
        if not table:
            return ""
        headers = table.get("headers") or []
        lines = []
        if any(headers):
            lines.append("[표 열] " + " | ".join(h for h in headers if h))
        for row in table.get("rows") or []:
            parts = []
            for i, cell in enumerate(row):
                if not cell:
                    continue
                header = headers[i] if i < len(headers) else ""
                parts.append(f"{header}: {cell}" if header else cell)
            if parts:
                lines.append(" | ".join(parts))
        return "\n".join(lines)

    @classmethod
    def _normalize_chart(cls, chart: Any) -> Optional[Dict]:
        if not isinstance(chart, dict):
            return None
        out: Dict[str, Any] = {}
        for key in ("x_axis", "y_axis", "unit"):
            value = cls._clean_str(chart.get(key))
            if value:
                out[key] = value
        series = []
        for s in chart.get("series") or []:
            if not isinstance(s, dict):
                continue
            values = s.get("values") or []
            values = [cls._clean_str(v) for v in values if cls._clean_str(v)] if isinstance(values, list) else []
            item = {
                "name": cls._clean_str(s.get("name")),
                "values": values,
                "trend": cls._clean_str(s.get("trend")),
            }
            if item["name"] or item["values"] or item["trend"]:
                series.append(item)
        if series:
            out["series"] = series
        return out or None

    @staticmethod
    def _chart_text(chart: Optional[Dict]) -> str:
        if not chart:
            return ""
        lines = []
        axes = [
            f"x축: {chart['x_axis']}" if chart.get("x_axis") else "",
            f"y축: {chart['y_axis']}" if chart.get("y_axis") else "",
            f"단위: {chart['unit']}" if chart.get("unit") else "",
        ]
        axes_line = " | ".join(a for a in axes if a)
        if axes_line:
            lines.append(f"[차트] {axes_line}")
        for s in chart.get("series") or []:
            parts = [f"계열: {s['name']}" if s.get("name") else "계열"]
            if s.get("values"):
                parts.append("값: " + ", ".join(s["values"]))
            if s.get("trend"):
                parts.append(f"추세: {s['trend']}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    @classmethod
    def _normalize_color_legend(cls, legend: Any) -> List[Dict]:
        if not isinstance(legend, list):
            return []
        out = []
        for item in legend:
            if not isinstance(item, dict):
                continue
            color = cls._normalize_color(item.get("color"))
            meaning = cls._clean_str(item.get("meaning"))
            if color and meaning:
                out.append({"color": color, "meaning": meaning})
        return out

    @classmethod
    def _visual_elements_text(cls, elements: List[Dict], color_legend: List[Dict] = None) -> str:
        label_by_id = {e["id"]: (e.get("label") or e["id"]) for e in elements if e.get("id")}
        lines = []
        for el in sorted(elements, key=lambda e: (e.get("order") is None, e.get("order") or 0)):
            parts = [
                f"[{el['order']}]" if el.get("order") is not None else "",
                el.get("type") or "",
                el.get("label") or "",
                el.get("role") or "",
                el.get("meaning") or "",
            ]
            if el.get("shape"):
                parts.append(f"모양: {el['shape']}")
            colors = [
                f"{name} {cls._color_text(el[key])}"
                for key, name in (("fill_color", "채움"), ("border_color", "테두리"), ("text_color", "글자"))
                if el.get(key)
            ]
            if colors:
                parts.append("색: " + ", ".join(colors))
            if el.get("line_style"):
                parts.append(f"선: {el['line_style']}")
            if el.get("color_meaning"):
                parts.append(f"색 의미: {el['color_meaning']}")
            if el.get("parent_id"):
                parts.append(f"상위: {label_by_id.get(el['parent_id'], el['parent_id'])}")
            line = " | ".join(str(p).strip() for p in parts if str(p).strip())
            if line:
                lines.append(line)
        if color_legend:
            lines.append(
                "색 범례: " + "; ".join(f"{cls._color_text(c['color'])} = {c['meaning']}" for c in color_legend)
            )
        return "\n".join(lines)

    @staticmethod
    def _visual_relations_text(relations: List[Dict], label_by_id: Dict[str, str] = None) -> str:
        label_by_id = label_by_id or {}
        lines = []
        for rel in relations:
            source = label_by_id.get(rel.get("source") or "", rel.get("source") or "")
            target = label_by_id.get(rel.get("target") or "", rel.get("target") or "")
            endpoints = " -> ".join(p for p in [str(source).strip(), str(target).strip()] if p)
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

    _PLAIN_TEXT_ELEMENT_TYPES = {"text_block", "label", "other"}
    _ELEMENT_VISUAL_FIELDS = ("shape", "fill_color", "border_color", "text_color", "line_style",
                              "color_meaning", "parent_id", "order")

    @classmethod
    def _is_plain_text_list(cls, elements: List[Dict], relations: List[Dict], color_legend: List[Dict]) -> bool:
        """도형/색/관계 등 시각 정보 없이 텍스트 항목만 나열된 목록인지."""
        if relations or color_legend:
            return False
        for e in elements:
            if e.get("type") not in cls._PLAIN_TEXT_ELEMENT_TYPES:
                return False
            if any(e.get(k) not in (None, "") for k in cls._ELEMENT_VISUAL_FIELDS):
                return False
        return True

    @classmethod
    def _normalize_visual_assets(cls, assets: Any) -> List[Dict]:
        if not isinstance(assets, list):
            return []

        normalized: List[Dict] = []
        for item in assets:
            if isinstance(item, str):
                item = {"description": item}
            if not isinstance(item, dict):
                continue

            asset_type = cls._clean_str(item.get("asset_type") or item.get("type") or "other").lower()
            if asset_type not in cls._ASSET_TYPES:
                asset_type = "other"

            title = cls._clean_str(item.get("title") or item.get("caption"))
            description = cls._clean_str(item.get("description") or item.get("summary"))
            model_raw_text = cls._clean_str(item.get("raw_text") or item.get("text"))

            table = cls._normalize_table(item.get("table"))
            chart = cls._normalize_chart(item.get("chart"))
            table_text = cls._table_text(table)
            chart_text = cls._chart_text(chart)

            # 표는 셀 대응이 보존된 table_text를 raw_text로 사용 (검색/그래프 단계가 raw_text를 씀).
            # 표가 없거나 비어 있으면 모델이 준 raw_text를 그대로 쓴다.
            raw_text = table_text or model_raw_text
            if chart_text:
                raw_text = f"{raw_text}\n{chart_text}" if raw_text else chart_text

            if not (title or description or raw_text):
                continue

            bbox = item.get("bbox")
            if not isinstance(bbox, dict):
                bbox = None
            visual_elements = cls._normalize_visual_elements(item.get("visual_elements") or item.get("elements"))
            if table:
                # 표 내용은 table로 이미 보존되므로 셀 단위 요소는 중복이다
                visual_elements = [e for e in visual_elements if e.get("type") != "table_cell"]
            visual_relations = cls._normalize_visual_relations(item.get("visual_relations") or item.get("relations"))
            layout = cls._normalize_visual_layout(item.get("layout"))
            color_legend = cls._normalize_color_legend(item.get("color_legend"))
            if asset_type == "list" and cls._is_plain_text_list(visual_elements, visual_relations, color_legend):
                # 텍스트만 나열된 목록은 슬라이드 raw_text/structure와 중복이라 시각자료로 남기지 않는다
                continue
            label_by_id = {e["id"]: (e.get("label") or e["id"]) for e in visual_elements}

            normalized.append(
                {
                    "asset_index": len(normalized) + 1,
                    "asset_type": asset_type,
                    "title": title,
                    "description": description,
                    "raw_text": raw_text,
                    "table": table,
                    "chart": chart,
                    "color_legend": color_legend,
                    "visual_elements": visual_elements,
                    "visual_relations": visual_relations,
                    "layout": layout,
                    "visual_elements_text": cls._visual_elements_text(visual_elements, color_legend),
                    "visual_relations_text": cls._visual_relations_text(visual_relations, label_by_id),
                    "layout_text": cls._visual_layout_text(layout),
                    "bbox": bbox,
                }
            )
        return normalized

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
            raw_text, truncated = self._call_model(
                slide["image"],
                base_image=base_image,
                slide_label=f"slide {slide['slide_number']}",
            )
            if truncated:
                slide["t1_output_truncated"] = True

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
                # 연속 공백은 줄이되, 이스케이프된 줄바꿈(\n) 바로 뒤의 들여쓰기(목록 계층)는 보존
                inner = re.sub(r'(?<!\\n)(?<! ) {2,}', ' ', inner).strip()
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
            if not isinstance(result, dict):
                raise ValueError(
                    f"응답이 JSON 객체가 아님 ({type(result).__name__}): {raw_text[:120]!r}"
                )

            slide["title"]          = result.get("title", f"Slide {slide['slide_number']}")
            slide["t1"]             = result.get("raw_text", "")
            slide["t1_structure"]   = result.get("structure", "")
            slide["slide_type"]     = result.get("slide_type", "text")
            slide["visual_assets"]  = self._normalize_visual_assets(
                result.get("visual_assets", [])
            )
            slide["slide_emphasis"] = self._filter_emphasis(
                result.get("slide_emphasis", [])
            )
            slide.pop("t1_extraction_failed", None)
            slide.pop("t1_extraction_error", None)

        except FatalAPIError:
            raise
        except Exception as e:
            slide["t1_extraction_failed"] = True
            slide["t1_extraction_error"] = f"{type(e).__name__}: {e}"[:500]
            logger.error(
                f"  ✗ t1 extraction failed for slide {slide['slide_number']}: {e}"
            )

        return slide

    _CACHED_FIELDS = ("title", "t1", "t1_structure", "slide_type", "visual_assets", "slide_emphasis")

    @staticmethod
    def _slide_cache_key(slide: Dict) -> int:
        return int(slide.get("slide_canonical_number", slide["slide_number"]))

    def _to_cache(self, slide: Dict) -> Dict:
        entry = {k: slide.get(k) for k in self._CACHED_FIELDS}
        entry["visual_assets"] = list(slide.get("visual_assets") or [])
        entry["slide_emphasis"] = list(slide.get("slide_emphasis") or [])
        entry["slide_type"] = slide.get("slide_type", "text")
        entry["t1_output_truncated"] = bool(slide.get("t1_output_truncated"))
        entry["representative_scene_number"] = slide.get(
            "representative_scene_number", slide.get("scene_number")
        )
        return entry

    @staticmethod
    def _apply_cache(slide: Dict, cached: Dict) -> None:
        for key in T1Extractor._CACHED_FIELDS:
            value = cached[key]
            slide[key] = list(value) if isinstance(value, list) else value
        if cached.get("t1_output_truncated"):
            slide["t1_output_truncated"] = True
        slide.pop("t1_extraction_failed", None)
        slide.pop("t1_extraction_error", None)

    def _extract_parallel(self, targets: List[Dict], label: str) -> None:
        """targets 슬라이드들을 동시에 추출한다 (각 슬라이드 dict를 제자리에서 채움).

        FatalAPIError(인증/크레딧/권한)가 나면 아직 시작하지 않은 작업은 취소하고 즉시 다시 던진다.
        """
        if not targets:
            return
        workers = max(1, min(int(self.config.workers or 1), len(targets)))
        if workers == 1:
            for i, slide in enumerate(targets, start=1):
                self.extract(slide)
                self._log_extracted(slide, i, len(targets), label)
            return

        stop = threading.Event()

        def run(slide: Dict) -> Dict:
            if stop.is_set():
                return slide
            return self.extract(slide)

        done = 0
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="t1") as pool:
            futures = {pool.submit(run, slide): slide for slide in targets}
            try:
                for future in as_completed(futures):
                    future.result()  # FatalAPIError는 여기서 올라온다
                    done += 1
                    self._log_extracted(futures[future], done, len(targets), label)
            except FatalAPIError:
                stop.set()
                for f in futures:
                    f.cancel()
                raise

    @staticmethod
    def _log_extracted(slide: Dict, done: int, total: int, label: str) -> None:
        if slide.get("t1_extraction_failed"):
            return  # 실패 로그는 extract()에서 이미 남김
        logger.info(
            f"  [{label} {done}/{total}] Scene {slide.get('scene_number')} "
            f"(slide {T1Extractor._slide_cache_key(slide)}) "
            f"[{slide.get('text_source', 'base')}]: "
            f"t1={len(slide.get('t1') or '')} chars, "
            f"structure={len(slide.get('t1_structure') or '')} chars, "
            f"visual_assets={len(slide.get('visual_assets', []))}개, "
            f"slide_emphasis={len(slide.get('slide_emphasis', []))}개"
        )

    def extract_batch(self, slides: List[Dict]) -> List[Dict]:
        """장면 목록을 텍스트화한다.

        같은 슬라이드(slide_canonical_number)를 다시 보여주는 장면은 한 번만 추출하고 결과를 복사한다.
        고유 슬라이드들은 config.workers개씩 동시에 추출한다.
        """
        # 슬라이드별 장면 묶기 (장면 순서 유지). 영상 장면은 API 호출이 없으므로 바로 처리.
        groups: Dict[int, List[Dict]] = {}
        for slide in slides:
            if slide.get("scene_type") == "video":
                self.extract(slide)
                continue
            groups.setdefault(self._slide_cache_key(slide), []).append(slide)

        logger.info(
            f"Extracting t1 from {len(slides)} scenes "
            f"(unique slides: {len(groups)}, workers: {min(self.config.workers, max(1, len(groups)))})..."
        )

        # 1차: 슬라이드마다 첫 장면을 대표로 추출
        self._extract_parallel([scenes[0] for scenes in groups.values()], "t1")

        # 2차: 실패한 슬라이드는 한 번 더 시도 (일시적인 오류/깨진 응답 대비).
        # 같은 슬라이드의 다른 장면이 있으면 그 장면으로, 없으면 같은 장면으로 다시 시도한다.
        source: Dict[int, Dict] = {}
        retry_targets: List[Dict] = []
        for key, scenes in groups.items():
            if not scenes[0].get("t1_extraction_failed"):
                source[key] = scenes[0]
            else:
                retry_targets.append(scenes[1] if len(scenes) > 1 else scenes[0])
        if retry_targets:
            logger.warning(f"  ↻ 추출 실패 {len(retry_targets)}개 슬라이드 재시도")
            self._extract_parallel(retry_targets, "retry")
            for slide in retry_targets:
                if not slide.get("t1_extraction_failed"):
                    source[self._slide_cache_key(slide)] = slide

        # 결과를 같은 슬라이드의 나머지 장면에 복사
        for key, scenes in groups.items():
            src = source.get(key)
            if src is None:
                error = next((s.get("t1_extraction_error") for s in scenes if s.get("t1_extraction_error")), None)
                for scene in scenes:
                    scene["t1_extraction_failed"] = True
                    scene["t1_extraction_error"] = error
                continue
            cached = self._to_cache(src)
            for scene in scenes:
                if scene is not src:
                    self._apply_cache(scene, cached)

        still_failed = [s for s in slides if s.get("t1_extraction_failed")]
        if still_failed:
            logger.error(
                f"✗ t1 extraction: {len(still_failed)}/{len(slides)}개 장면 추출 실패 "
                f"(slide {sorted({self._slide_cache_key(s) for s in still_failed})}) "
                "— 결과 파일에 t1_extraction_failed=true로 표시됨"
            )
        else:
            logger.info("✓ t1 extraction complete")
        return slides


# ============================================================================ #
#  파이프라인                                                                    #
# ============================================================================ #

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
        print("Stage 1: 텍스트 추출 대상 슬라이드 로드 (annot 우선, base fallback)")
        print("-"*70)

        slides = SlideLoader(self.config.slides_dir).load()

        # Stage 2: t1 추출 (텍스트 + 구조)
        print("\n" + "-"*70)
        print("Stage 2: 텍스트화 (Gemini Vision)")
        print("-"*70)

        slides = T1Extractor(self.config).extract_batch(slides)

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
                "slides_dir":      str(self.config.slides_dir),
                "processing_time": total_time,
                "total_scenes":    len(slides),
                "total_slides":    len({s.get("slide_canonical_number", s["slide_number"]) for s in slides}),
                "failed_scenes":   [s["slide_id"] for s in slides if s.get("t1_extraction_failed")],
                "truncated_scenes": [s["slide_id"] for s in slides if s.get("t1_output_truncated")],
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
                    "t1_extraction_failed": bool(s.get("t1_extraction_failed")),
                    "t1_extraction_error": s.get("t1_extraction_error"),
                    "t1_output_truncated": bool(s.get("t1_output_truncated")),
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
        failed_count = len(result["metadata"]["failed_scenes"])
        truncated_count = len(result["metadata"]["truncated_scenes"])
        if failed_count:
            print(f"  ✗ 추출 실패:     {failed_count}개  (metadata.failed_scenes 참고)")
        if truncated_count:
            print(f"  ⚠ 출력 잘림:     {truncated_count}개  (metadata.truncated_scenes 참고)")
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

    args = parser.parse_args()

    config = Config(
        slides_dir=Path(args.slides),
        output_dir=Path(args.output),
        max_retries=args.retries,
    )

    if not config.slides_dir.exists():
        print(f"❌ Slides folder not found: {config.slides_dir}")
        return

    TextualizationPipeline(config).run()


if __name__ == "__main__":
    main()
