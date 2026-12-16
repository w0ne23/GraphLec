"""
json_to_graph_triples.py — fused.json → 그래프 Parquet

입력: {stem}_fused.json  (fusion.py 출력)
출력: {stem}_graph_triples.parquet, {stem}_nodes.parquet, {stem}_edges.parquet

레이어:
  - 구조 레이어: 결정론적 (Slide, Segment, AnnotationEmphasis 노드 + 관계)
  - 개념 레이어: Gemini 기반 (Concept 노드, MENTIONS/APPEARS_IN/관계 엣지)

사용법:
  python json_to_graph_triples.py --stem os1-1
"""

import os
import re
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from google import genai
from dotenv import load_dotenv

from .config import GEMINI_GENERATIVE_MODEL
from .annotation_aggregation import annotation_aggregates, aggregate_properties
from .screen_targets import build_screen_targets, endpoints
from .fusion import (
    ANNOTATION_PROVENANCE_FIELDS,
    annotate_evidence_scores,
    annotation_record_ids,
    finite_annotation_time,
)
load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
#  설정
# ============================================================================

@dataclass
class Config:
    stem:        str  = "lecture"
    output_dir:  Path = Path("output")
    slides_dir:  Path = Path("output_slides")

    fused_path:  Path = field(default=None)
    output_triples_parquet: Path = field(default=None)

    google_api_key: str = field(default_factory=lambda: os.getenv('GOOGLE_API_KEY_1', ''))
    gemini_model:   str = GEMINI_GENERATIVE_MODEL
    lecture_title:  str = "강의"
    domain:         str = ""
    subdomain:      str = ""

    def __post_init__(self):
        try:
            from .config import output_paths
            paths = output_paths(self.stem, self.output_dir, self.slides_dir)
            if self.fused_path is None: self.fused_path = paths["fused"]
        except ImportError:
            if self.fused_path is None:
                self.fused_path = self.output_dir / f"{self.stem}_fused.json"
        if self.output_triples_parquet is None:
            self.output_triples_parquet = self.output_dir / f"{self.stem}_graph_triples.parquet"


RELATION_TYPES = {
    "is_a", "part_of", "instance_of", "has_attribute",
    "prerequisite_of", "causes", "influences",
    "uses", "applies",
    "compared_to", "illustrates",
    "abstracts",
    "solves", "optimizes",
    "implements", "replaces",
}

ENTITY_TYPES = {
    "concept", "agent", "system", "artifact",
    "method", "event", "phenomenon", "metric",
    "location", "time_period"
}

# 상위 도메인 (프롬프트·후처리와 동일 집합 유지)
DOMAIN_TYPES = frozenset({
    "engineering",
    "natural_science",
    "humanities",
    "social_science",
    "arts",
    "health_sciences",
    "sports",
    "education",
    "etc",
})
DOMAIN_FALLBACK = "etc"


def _normalize_domain_token(raw: str) -> str:
    s = raw.strip().lower().replace("-", "_")
    return s


def resolve_domain_from_api(domain_result: Optional[Dict]) -> Tuple[str, str]:
    """
    Gemini 도메인 JSON → (domain, subdomain).
    API 실패·누락·허용 목록 밖 값은 DOMAIN_FALLBACK(etc), engineering 등 임의 기본값은 쓰지 않음.
    """
    if not domain_result or not isinstance(domain_result, dict):
        return DOMAIN_FALLBACK, ""

    sub = domain_result.get("subdomain", "")
    subdomain = sub.strip() if isinstance(sub, str) else ""

    dom = domain_result.get("domain")
    if not dom or not isinstance(dom, str):
        return DOMAIN_FALLBACK, subdomain

    token = _normalize_domain_token(dom)
    if token in DOMAIN_TYPES:
        return token, subdomain
    return DOMAIN_FALLBACK, subdomain


DOMAIN_PROMPT = """
아래 강의 내용을 보고 도메인을 분류해라. 설명 없이 JSON만 출력.

[본문]
{content}

출력 형식:
{{
  "domain": "engineering|natural_science|humanities|social_science|arts|health_sciences|sports|education|etc",
  "subdomain": "세부 분야를 짧은 영어 스네이크케이스로 (예: computer_science, cardiology). 애매하면 빈 문자열 \"\""
}}

도메인 기준 (위 목록 중 정확히 하나만 선택):
- engineering: 설계·시스템·구현·최적화·공학적 문제 해결 중심
- natural_science: 자연 현상·법칙·실험·측정·이론 모델링 중심
- humanities: 해석·사상·텍스트·역사·철학·언어·문화 비평 중심
- social_science: 사회 구조·제도·정책·행위자·지표·조사·경제·법 중심
- arts: 작품·표현·매체·양식·창작·미학·공연·시각예술 중심
- health_sciences: 의학·간호·보건·역학·임상·신체·질병·치료·예방 중심
- sports: 체육·운동생리·경기·훈련법·스포츠 과학·신체 활동 교육 중심
- education: 교수학습·교육과정·평가·교육 심리·교수법 일반(특정 교과 내용이 주가 아닐 때)
- etc: 위 어디에도 단일하게 속하기 어렵거나, 학제간·소개·행정 안내 위주 등 판단이 애매할 때

반드시 domain 값은 위 파이프(|)로 나열한 토큰 중 하나와 정확히 일치해야 한다.
"""

_TRIPLE_FORMAT = """
아래는 강의 전체 내용이다. 도메인: {domain} / {subdomain}
설명 없이 JSON만 출력.

각 텍스트 단위에는 [source_id] 태그가 붙어 있다.
- [slide_XXX]      : 슬라이드 제목/텍스트
- [segment/NNNN]   : 오디오 전사 세그먼트

[본문]
{content}

출력 형식:
{{
  "entities": [
    {{"name": "엔티티명", "type": "엔티티타입"}},
    ...
  ],
  "relations": [
    {{
      "from": "출발 엔티티명",
      "to": "도착 엔티티명",
      "type": "관계 타입"
    }}
  ],
  "mentions": {{
    "엔티티명": ["segment/0001", "slide_002"],
    ...
  }}
}}

"""

# Shared by the JSON triple generator and the Microsoft GraphRAG extractor.
LECTURE_ENTITY_RULES = """
엔티티 타입 (10가지만 사용):
- concept   : 추상 개념, 이론, 원리, 분류
- agent     : 행위 주체, 사람, 집단, 조직, 기관
- system    : 구조적으로 결합된 체계
- artifact  : 인공물, 문서, 도구, 소프트웨어
- method    : 절차, 알고리즘, 기법, 실험법
- event     : 사건, 실행, 변화, 실험, 시행
- phenomenon: 현상, 문제, 효과, 상태
- metric    : 변수, 지표, 측정값, 성능값
- location  : 장소, 영역, 공간, 구간
- time_period: 시점, 기간, 시대, 단계

엔티티 추출 규칙:
- 강의 전체에서 등장하는 모든 핵심 엔티티 추출, 동일 엔티티 통합
- 정의·용어·기술적 메커니즘·문제·현상·구체적 식별자·행위자·도구 모두 포함
- 슬라이드 레이블(코드 번호, 그림 번호), 교육 메타 표현("다음 슬라이드", "예제") 제외
- 수량 제한 없음: 강의에 등장하는 모든 의미있는 엔티티 추출
- 자기 자신과의 관계 제외
- 상위 개념의 구성 요소·기능·하위 항목은 반드시 개별 엔티티로 분리해서 추출
  예) "마의 효능: 위벽 보호, 소화 촉진" → 기능(X), 위벽 보호(O), 소화 촉진(O) 각각 별도 엔티티
- 정의, 기능, 비교, 원인, 작동 과정에서 구별되는 항목은 열거된 경우에도 각각 추출한다.
- 단순히 표의 각 행, 예시 숫자, 눈금, 장식, 페이지 머리글이라는 이유로 개별 노드를 만들지 않는다.
  비교에 사용된 값·단위·계산 및 행별 대응은 관련 설명에 보존한다. 수치나 시각 요소 자체가
  학습 대상인 경우(임계값, 작품의 색채·구도, 개별 회로 신호 등)는 별도로 추출한다.
- 입력에 없는 정의나 연결을 지식으로 보충하지 않는다. 단어 나열만으로 배치나 연결을 추정하지 않는다.
- 실제로 같은 대상을 뜻하는 번역·약어·띄어쓰기 변형은 대표 이름 하나로 통합하고 별칭을 설명에 남긴다.
  서로 다른 변수, 부호, 인덱스, 인수, 객체, 비교 대상은 합치지 않는다. 식별자의 정확한 표기는 설명에 남긴다.
"""

LECTURE_RELATION_RULES = """
관계 타입 (아래 16가지만 사용; 다른 문자열 금지):
is_a, part_of, instance_of, has_attribute,
prerequisite_of, causes, influences,
uses, applies,
compared_to, illustrates,
abstracts,
solves, optimizes,
implements, replaces

각 관계 의미 (방향: from → to):
- is_a: from은 to의 한 종류·범주·유형이다. (from=하위, to=상위)
- part_of: from은 to의 구성 요소·부분·하위 단위다. (from=부분, to=전체)
- instance_of: from은 to의 구체적 사례·실례·표본이다. (from=사례, to=범주)
- has_attribute: from은 속성·특성·조건으로 to를 갖는다 (정의·성질·전제).
- prerequisite_of: from을 이해·다루기 전에 to가 필요하다 (선행 지식).
- causes: from이 to를 일으키거나 강한 인과로 이끈다 (메커니즘·직접 원인).
- influences: from이 to에 영향을 준다 (causes보다 약하거나 다방향·맥락적 영향).
- uses: from이 to를 수단·도구·방법·자료로 쓴다.
- applies: from(이론·규칙·방법)이 to(상황·대상·문제)에 적용된다.
- compared_to: from과 to가 대조·비교된다.
- illustrates: from(사례·예)가 to(개념·주장)를 설명·뒷받침한다. (단순 분류가 아닐 때; 분류면 instance_of/is_a)
- abstracts: from(상위·일반 개념)이 to(하위·구체 세부)를 포괄·일반화한다. (from=상위·일반, to=하위·구체)
- solves: from이 to(문제·과제)를 해결한다.
- optimizes: from이 to(목표·지표·과정)를 개선·최적화한다.
- implements: from이 to(명세·아이디어·요구)를 실현·구현한다.
- replaces: from이 to를 대체한다.

관계 작성 규칙:
- 위 16개 외 타입 금지. 애매하면 엣지를 생략한다.
- causes vs influences: 직접·강한 인과면 causes, 약하거나 상호·맥락적이면 influences.
- uses vs applies: 도구·자료 활용은 uses; 이론·규칙의 적용은 applies.
- illustrates 남용 금지: 명백한 예시·사례 설명일 때만.
"""

EXTRACTION_PROMPT = _TRIPLE_FORMAT + LECTURE_ENTITY_RULES + LECTURE_RELATION_RULES + """
mentions 작성 규칙:
- 각 엔티티가 직접 언급·설명·예시로 다뤄지는 모든 source_id 나열
- 정확한 단어 일치 불필요, 관련 설명·예시도 포함
- segment와 slide 양쪽 모두 포함 가능
- 모든 entity는 최소 1개 이상의 source_id 필수
"""


# ============================================================================
#  트리플 수집기
# ============================================================================

class TripleCollector:
    def __init__(self):
        self.triples: List[Tuple] = []
        self._edge_set: set = set()

    def add(self, subject: str, predicate: str, obj: str, properties: dict = None):
        key = (subject, predicate, obj)
        if key in self._edge_set:
            return
        self._edge_set.add(key)
        props_str = json.dumps(properties, ensure_ascii=False) if properties else ''
        self.triples.append((subject, predicate, obj, props_str))

    def postprocess_abstracts(self):
        """
        abstracts 엣지 방향 후처리.

        abstracts 정의: from(상위·일반) → to(하위·구체)
        Gemini가 가끔 역전시킴 → concept 노드 out-degree 기반으로 교정.

        교정 기준:
          - out-degree가 높을수록 다른 노드와 많이 연결된 상위 개념
          - abstracts 엣지에서 src_degree < tgt_degree 이면 from이 더 구체적 → swap
          - degree가 같으면 판단 불가 → 그대로 유지
        """
        # concept 노드의 out-degree 계산
        degree: Dict[str, int] = {}
        for subj, pred, obj, _ in self.triples:
            if subj.startswith('concept/'):
                degree[subj] = degree.get(subj, 0) + 1

        corrected: List[Tuple] = []
        swap_count = 0

        for subj, pred, obj, props in self.triples:
            if (pred == 'abstracts'
                    and subj.startswith('concept/')
                    and obj.startswith('concept/')):
                src_deg = degree.get(subj, 0)
                tgt_deg = degree.get(obj, 0)
                if src_deg < tgt_deg:
                    # from이 더 구체적 → swap
                    corrected.append((obj, pred, subj, props))
                    swap_count += 1
                    logger.info(
                        f"  [abstracts 교정] {subj} → {obj} 역전 "
                        f"(degree: {src_deg} < {tgt_deg})"
                    )
                    continue
            corrected.append((subj, pred, obj, props))

        self.triples = corrected
        self._edge_set = {(s, p, o) for s, p, o, _ in self.triples}
        logger.info(f"✓ abstracts 방향 교정 완료: {swap_count}개 역전")

    def write_parquet_outputs(self, stem: str, output_dir: Path) -> dict:
        from .graph_parquet_export import write_graph_parquet_bundle

        return write_graph_parquet_bundle(self.triples, stem, output_dir)


# ============================================================================
#  전처리: fused.json 인덱싱
# ============================================================================

class Preprocessor:
    """
    fused.json → 구조 레이어·개념 레이어에서 사용할 인덱스 생성

    인덱스:
      - slide_map:    slide_id → slide dict
      - unique_slides: logical slide_id별 대표 slide dict
      - segment_data: segment_id → segment dict (slide_id 포함)
      - annot_data:   annot_id  → annotation_summary dict (slide_id 포함)
    """

    def __init__(self, slides: List[Dict]):
        self.slides = slides
        self.slide_map:    Dict[str, Dict] = {}
        self.unique_slides: Dict[str, Dict] = {}
        self.segment_data: Dict[str, Dict] = {}  # segment/NNNN → dict
        self.annot_data:   Dict[str, Dict] = {}  # annotation/NNNN → dict
        self.scene_data:   Dict[str, Dict] = {}  # scene/0000 → dict
        self.context_data: Dict[str, Dict] = {}  # scene_id/context/NN → dict
        self._build()

    @staticmethod
    def _content_score(slide: Dict) -> int:
        visual_text = ' '.join(
            f"{asset.get('title', '')} {asset.get('description', '')} {asset.get('raw_text', '')}"
            for asset in (slide.get('visual_assets') or [])
            if isinstance(asset, dict)
        )
        return (
            len(str(slide.get('slide_text') or ''))
            + len(str(slide.get('t1_structure') or ''))
            + len(visual_text)
            + len(str(slide.get('title') or ''))
        )

    @staticmethod
    def _visual_type(slide: Dict, asset: Optional[Dict] = None) -> str:
        if isinstance(asset, dict):
            asset_type = str(asset.get('asset_type') or asset.get('type') or '').strip().lower()
            if asset_type in {'table', 'diagram', 'figure', 'list', 'chart', 'image', 'other'}:
                return asset_type
        slide_type = str(slide.get('slide_type') or '').lower()
        structure = ' '.join(
            [
                str(slide.get('t1_structure') or ''),
                str((asset or {}).get('description') or ''),
                str((asset or {}).get('raw_text') or ''),
            ]
        ).lower()
        if any(k in structure for k in ('표 형태', '표로 구성', '비교표', 'table')):
            return 'table'
        if any(k in structure for k in ('다이어그램', 'diagram', '구조도')):
            return 'diagram'
        if any(k in structure for k in ('list', '목록', '불릿', '리스트')):
            return 'list'
        if '계층' in structure:
            return 'diagram'
        if slide_type in {'mixed', 'image_only'}:
            return 'figure'
        return slide_type or 'visual'

    @staticmethod
    def _asset_text(asset: Dict) -> str:
        parts = [
            str(asset.get('title') or '').strip(),
            str(asset.get('description') or '').strip(),
            str(asset.get('raw_text') or '').strip(),
            str(asset.get('visual_elements_text') or '').strip(),
            str(asset.get('visual_relations_text') or '').strip(),
            str(asset.get('layout_text') or '').strip(),
        ]
        return '\n'.join(part for part in parts if part)

    def _visual_assets(self, slide: Dict) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        for idx, asset in enumerate(slide.get('visual_assets') or [], start=1):
            if isinstance(asset, str):
                asset = {'description': asset}
            if not isinstance(asset, dict):
                continue
            text = self._asset_text(asset)
            if not text:
                continue
            normalized.append({
                'asset_index': int(asset.get('asset_index') or idx),
                'asset_type': self._visual_type(slide, asset),
                'title': str(asset.get('title') or '').strip(),
                'description': str(asset.get('description') or text).strip(),
                'raw_text': str(asset.get('raw_text') or '').strip(),
                'visual_elements': asset.get('visual_elements') if isinstance(asset.get('visual_elements'), list) else [],
                'visual_relations': asset.get('visual_relations') if isinstance(asset.get('visual_relations'), list) else [],
                'layout': asset.get('layout') if isinstance(asset.get('layout'), dict) else {},
                'visual_elements_text': str(asset.get('visual_elements_text') or '').strip(),
                'visual_relations_text': str(asset.get('visual_relations_text') or '').strip(),
                'layout_text': str(asset.get('layout_text') or '').strip(),
                'bbox': asset.get('bbox') if isinstance(asset.get('bbox'), dict) else None,
            })

        if normalized:
            return normalized

        structure_text = str(slide.get('t1_structure') or '').strip()
        if not structure_text:
            return []
        return [{
            'asset_index': 1,
            'asset_type': self._visual_type(slide),
            'title': str(slide.get('title') or '').strip(),
            'description': structure_text,
            'raw_text': '',
            'visual_elements': [],
            'visual_relations': [],
            'layout': {},
            'visual_elements_text': '',
            'visual_relations_text': '',
            'layout_text': '',
            'bbox': None,
        }]

    @staticmethod
    def _emphasis_keywords_text(slide: Dict) -> str:
        keywords = []
        for entry in slide.get('slide_node_emphasized_keywords', slide.get('emphasized_keywords', [])) or []:
            if isinstance(entry, dict):
                keyword = entry.get('keyword') or entry.get('text') or entry.get('name')
            else:
                keyword = entry
            keyword = str(keyword or '').strip()
            if keyword and keyword not in keywords:
                keywords.append(keyword)
        return ' '.join(keywords)

    def _build(self):
        from .annotation_graph_ids import annotation_ids
        seg_idx = 0
        ids = annotation_ids(self.slides)

        for slide in self.slides:
            sid = slide['slide_id']
            self.slide_map[sid] = slide
            current = self.unique_slides.get(sid)
            if current is None or self._content_score(slide) > self._content_score(current):
                self.unique_slides[sid] = slide

            scene_number = slide.get('scene_number', slide.get('scene_index'))
            if isinstance(scene_number, int):
                scene_id = slide.get('scene_id') or f"scene/{scene_number:04d}"
            else:
                scene_id = slide.get('scene_id') or f"scene/{len(self.scene_data):04d}"
            self.scene_data[scene_id] = {
                'slide_id':       sid,
                'scene_number':   scene_number,
                'scene_index':    slide.get('scene_index'),
                'slide_visit_order': slide.get('slide_visit_order'),
                'slide_is_revisit': slide.get('slide_is_revisit'),
                'start':          slide.get('start_sec'),
                'end':            slide.get('end_sec'),
                'slide_number':   slide.get('slide_number'),
                'role':           slide.get('role'),
                'emphasis_total': (slide.get('emphasis_score') or {}).get('total', 0.0),
                'emphasis_score':  slide.get('emphasis_score', {}),
            }

            for ctx in slide.get('contexts', []):
                context_id = f"{scene_id}/context/{ctx['context_index']:02d}"
                for seg in ctx.get('segments', []):
                    seg_id = seg.get('segment_id') or f'segment/{seg_idx:04d}'
                    self.segment_data[seg_id] = {
                        **seg,
                        'slide_id':      sid,
                        'scene_id':      scene_id,
                        'context_id':    context_id,
                        'context_index': ctx['context_index'],
                    }
                    seg_idx += 1

            for ctx in slide.get('contexts', []):
                context_id = f"{scene_id}/context/{ctx['context_index']:02d}"
                self.context_data[context_id] = {
                    'slide_id':      sid,
                    'scene_id':      scene_id,
                    'context_index': ctx['context_index'],
                    'start':         ctx.get('start'),
                    'end':           ctx.get('end'),
                    'stressed':      ctx.get('stressed', False),
                    'text':          ctx.get('text', ''),
                    'audio_emphasis': ctx.get('audio_emphasis', {}),
                    'emphasis_score': ctx.get('emphasis_score', {}),
                }

            annotations = [{**ann, 'slide_id': sid, 'scene_id': scene_id}
                           for ann in slide.get('annotations_summary', [])]
            for ann in annotate_evidence_scores(annotations):
                ann_id = next(ids)
                # scene_id 보존 — _build_annotations에서 재계산 없이 직접 참조
                self.annot_data[ann_id] = {**ann, 'slide_id': sid, 'scene_id': scene_id}

        logger.info(f"✓ 전처리 완료: slide {len(self.slides)}개, "
                    f"segment {seg_idx}개, annotation {len(self.annot_data)}개")


# ============================================================================
#  개념 정규화
# ============================================================================

class ConceptNormalizer:

    def __init__(self):
        pass

    def normalize(self, concept: str) -> str:
        concept = concept.strip()
        if '(' in concept:
            concept = concept.split('(')[0].strip()
        return concept

    @staticmethod
    def to_slug(name: str) -> str:
        return name.strip().lower()

    @staticmethod
    def to_display_name(name: str) -> str:
        return name.strip().upper()


# ============================================================================
#  구조 레이어 빌더
# ============================================================================

class StructureLayerBuilder:

    def __init__(self, pre: Preprocessor, collector: TripleCollector, config: Config):
        self.pre = pre
        self.c   = collector
        self.cfg = config
        self.vid = f'lecture_video/{config.stem}'
        self.annotation_aggregates = annotation_aggregates(getattr(pre, 'annot_data', {}).values())

    def build(self):
        if not self.pre.unique_slides and not self.pre.segment_data and not self.pre.annot_data:
            return
        self._build_root()
        self._build_slides()
        self._build_scenes()
        self._build_segments()
        self._build_annotations()
        build_screen_targets(self.pre.annot_data, self.c)
        self._build_temporal_annotation_links()
        self._build_deictic_candidate_links()
        from .reviewed_screen import reviewed_edges
        for triple in reviewed_edges(self.pre.segment_data, self.pre.annot_data):
            self.c.add(*triple)
        logger.info("✓ 구조 레이어 완료")

    def _build_root(self):
        props = {'title': self.cfg.lecture_title, 'stem': self.cfg.stem}
        if self.cfg.domain:
            props['domain'] = self.cfg.domain
        if self.cfg.subdomain:
            props['subdomain'] = self.cfg.subdomain
        self.c.add(self.vid, 'type', 'Video', props)

    def _build_slides(self):
        for slide in self.pre.unique_slides.values():
            sid = slide['slide_id']
            visual_assets = self.pre._visual_assets(slide)
            visual_asset_text = '\n\n'.join(
                self.pre._asset_text(asset) for asset in visual_assets if self.pre._asset_text(asset)
            )
            self.c.add(self.vid, 'HAS_SLIDE', sid)
            self.c.add(sid, 'type', 'Slide', {
                **aggregate_properties('slide', slide, self.annotation_aggregates['slide'].get(sid)),
                'slide_number': slide.get('slide_number'),
                'title':        slide.get('title', ''),
                'slide_text':   slide.get('slide_text', ''),
                't1_structure': slide.get('t1_structure', ''),
                'visual_asset_text': visual_asset_text,
                'slide_type': slide.get('slide_type', ''),
                'emphasis_score': slide.get('slide_node_emphasis_score', slide.get('emphasis_score', {})),
                'emphasis_total': (
                    slide.get('slide_node_emphasis_score', slide.get('emphasis_score', {})) or {}
                ).get('total', 0.0),
                'emphasis_keywords_text': Preprocessor._emphasis_keywords_text(slide),
                'emphasized_keywords': slide.get(
                    'slide_node_emphasized_keywords',
                    slide.get('emphasized_keywords', []),
                ),
            })
            for idx, asset in enumerate(visual_assets, start=1):
                visual_id = f"{sid}/visual/{idx:02d}"
                self.c.add(sid, 'HAS_VISUAL_ASSET', visual_id)
                self.c.add(visual_id, 'type', 'VisualAsset', {
                    'asset_index': asset.get('asset_index', idx),
                    'asset_type': asset.get('asset_type') or self.pre._visual_type(slide, asset),
                    'description': asset.get('description', ''),
                    'raw_text': asset.get('raw_text', ''),
                    'visual_elements': asset.get('visual_elements', []),
                    'visual_relations': asset.get('visual_relations', []),
                    'layout': asset.get('layout', {}),
                    'visual_elements_text': asset.get('visual_elements_text', ''),
                    'visual_relations_text': asset.get('visual_relations_text', ''),
                    'layout_text': asset.get('layout_text', ''),
                    'bbox': asset.get('bbox'),
                    'slide_id': sid,
                    'slide_number': slide.get('slide_number'),
                    'scene_number': slide.get('representative_scene_number', slide.get('scene_number')),
                    'title': asset.get('title') or slide.get('title', ''),
                    'image_path': slide.get('image_path', ''),
                })

    def _build_scenes(self):
        """Scene 노드 생성 (슬라이드 등장 구간, 1 per scene occurrence)."""
        for scene_id, data in self.pre.scene_data.items():
            sid = data['slide_id']
            self.c.add(self.vid, 'HAS_SCENE', scene_id)
            self.c.add(scene_id, 'USES_SLIDE', sid)
            self.c.add(scene_id, 'type', 'Scene', {
                'source_slide_id': sid,
                'scene_number':    data.get('scene_number'),
                'scene_index':     data.get('scene_index'),
                'slide_visit_order': data.get('slide_visit_order'),
                'slide_is_revisit': data.get('slide_is_revisit'),
                'slide_number':    data.get('slide_number'),
                'start_sec':       data['start'],
                'end_sec':         data['end'],
                'role':            data.get('role'),
                'emphasis_total':  data.get('emphasis_total', 0.0),
                'emphasis_score':  data.get('emphasis_score', {}),
                **aggregate_properties('scene', data, self.annotation_aggregates['scene'].get(scene_id)),
            })
        """Context 노드 생성 (발화 문맥 묶음, Scene 내부)"""
        for context_id, data in self.pre.context_data.items():
            self.c.add(data['scene_id'], 'HAS_CONTEXT', context_id)
            self.c.add(context_id, 'type', 'Context', {
                'slide_id':      data['slide_id'],
                'scene_id':      data['scene_id'],
                'context_index': data['context_index'],
                'start':         data['start'],
                'end':           data['end'],
                'stressed':      data['stressed'],
                'text':          data['text'],
                'audio_emphasis': data.get('audio_emphasis', {}),
                'emphasis_score': data.get('emphasis_score', {}),
            })

    def _build_segments(self):
        """segment → Segment 노드 + Context에 HAS_SEGMENT 연결"""
        for seg_id, data in self.pre.segment_data.items():
            self.c.add(data['context_id'], 'HAS_SEGMENT', seg_id)
            props = {
                'start':    data['start'],
                'end':      data['end'],
                'text':     data['text'],
                'stressed': data.get('stressed', False),
                'audio_scope': data.get('audio_scope'),
                'scene_id': data['scene_id'],
                'slide_id': data['slide_id'],
                'context_id': data['context_id'],
                'context_index': data.get('context_index'),
                'audio_emphasis': data.get('audio_emphasis', {}),
            }
            if 'deictic_target' in data:
                props['deictic_target'] = data['deictic_target']
            if data.get('deictic_mentions'):
                props['deictic_mentions'] = data['deictic_mentions']
            if data.get('deictic_screen'):
                props['deictic_screen'] = data['deictic_screen']
            self.c.add(seg_id, 'type', 'Segment', props)

    def _build_annotations(self):
        """annotation_summary → AnnotationEmphasis 노드 + Scene에 HAS_ANNOTATION 연결
        주석은 특정 영상 장면에서 발생한 시점 이벤트이므로 Scene에 귀속."""
        for ann_id, data in self.pre.annot_data.items():
            self.c.add(data['scene_id'], 'HAS_ANNOTATION', ann_id)
            props = {
                'type':           data.get('type'),
                'target_content': data.get('target_content'),
                'score':          data.get('score', 0.0),
                'confidence':     data.get('confidence'),
                'timestamp_sec':  data.get('timestamp_sec'),
                'scene_id':       data['scene_id'],
                'slide_id':       data.get('slide_id'),
            }
            if data.get('bbox'):
                props['bbox'] = data['bbox']
            if data.get('handwritten_content'):
                props['handwritten_content'] = data['handwritten_content']
            for key in ANNOTATION_PROVENANCE_FIELDS:
                if key in data and (key != 'screen_link' or endpoints(data)):
                    props[key] = data[key]
            self.c.add(ann_id, 'type', 'AnnotationEmphasis', props)

    def _build_temporal_annotation_links(self):
        """Link same-scene observations within speech, without claiming semantic alignment."""
        from .ink_before_speech import gap_decisions, RELATION, precise_onset, ordered_onsets
        from .ink_growth import growth_during
        for aid, result in gap_decisions(self.pre.segment_data,self.pre.annot_data).items():
            if result['reason']=='matched':
                self.c.add(result['segment_id'],RELATION,aid,{
                    **{k:result[k] for k in ('onset_lo','onset_hi','speech_start','gap_sec','named_target')},
                    'match_method':'ink_before_named_speech','semantic_alignment':'target_named_not_intent_verified'})
        by_scene = {}
        for ann_id, data in self.pre.annot_data.items():
            time = finite_annotation_time(data.get('timestamp_sec'))
            scene = data.get('scene_id')
            if scene and time is not None:
                by_scene.setdefault(scene, []).append((ann_id, time, data))

        intervals = {}
        for sid, s in self.pre.segment_data.items():
            a,b = finite_annotation_time(s.get('start')),finite_annotation_time(s.get('end'))
            if a is not None and b is not None and a<b:
                intervals.setdefault(s.get('scene_id'),[]).append((sid,a,b))
        for seg_id, segment in self.pre.segment_data.items():
            start = finite_annotation_time(segment.get('start'))
            end = finite_annotation_time(segment.get('end'))
            if start is None or end is None or end <= start:
                continue
            starts = []
            for aid, _, mark in by_scene.get(segment.get('scene_id'), []):
                bounds = precise_onset(mark)
                if bounds is None:
                    continue
                lo, hi = bounds
                if start <= lo and hi < end and not any(
                        sid != seg_id and a < hi and lo < b for sid,a,b in intervals[segment.get('scene_id')]):
                    starts.append((aid, lo, hi, mark.get('evidence_event_id')))
            order = ordered_onsets(starts)
            new_ink = {aid: (lo, hi) for aid,lo,hi,_ in starts}
            for ann_id, time, annotation in by_scene.get(segment.get('scene_id'), []):
                growth = growth_during(annotation, start, end, [(a,b) for sid,a,b in intervals[segment['scene_id']]
                                       if sid != seg_id]) if annotation.get('ink_growth_method') else None
                if growth:
                    self.c.add(seg_id, 'INK_GROWS_DURING', ann_id, {
                        'growth_lo': growth[0], 'growth_hi': growth[1], 'method': annotation['ink_growth_method'],
                        'semantic_alignment': 'unverified'})
                if ann_id in new_ink:
                    lo, hi = new_ink[ann_id]
                    self.c.add(seg_id, 'NEW_INK_DURING', ann_id, {
                        'onset_lo': lo, 'onset_hi': hi, 'method': annotation['ink_onset_method'],
                        **({'onset_order': order[ann_id], 'onset_count': len(order)} if order else {}),
                        'semantic_alignment': 'unverified'})
                if start <= time <= end:
                    self.c.add(seg_id, 'TEMPORALLY_OVERLAPS', ann_id, {
                        'match_method': 'same_scene_observed_point_within_segment',
                        'annotation_observed_sec': time,
                        'segment_start_sec': start,
                        'segment_end_sec': end,
                        'offset_from_segment_start_sec': round(time - start, 6),
                        'annotation_timing_basis': annotation.get('timing_basis') or 'unspecified',
                        'semantic_alignment': 'unverified',
                        'temporal_basis': 'observed_point',
                        'interval_bounds': 'closed',
                        'scene_id': segment.get('scene_id'),
                        'annotation_id': annotation.get('annotation_id'),
                        'evidence_event_id': annotation.get('evidence_event_id'),
                    })

    def _build_deictic_candidate_links(self):
        """Resolve candidate identities only; proximity does not resolve semantics."""
        by_scene = {}
        for ann_id, annotation in self.pre.annot_data.items():
            by_scene.setdefault(annotation.get('scene_id'), []).append((ann_id, annotation))
        for seg_id, segment in self.pre.segment_data.items():
            target = segment.get('deictic_target')
            scene_id = segment.get('scene_id')
            if not scene_id or not isinstance(target, dict):
                continue
            candidates = target.get('candidates', [target])
            if not isinstance(candidates, list):
                continue
            for rank, candidate in enumerate(candidates, start=1):
                if not isinstance(candidate, dict):
                    continue
                if candidate.get('scene_id') not in (None, scene_id):
                    continue
                records = annotation_record_ids(candidate)
                identifiers = {key: candidate[key] for key in ('annotation_id', 'evidence_event_id')
                               if candidate.get(key)}
                if identifiers or records:
                    identity_method = 'same_scene_exact_provenance'
                    matches = [
                        (ann_id, annotation)
                        for ann_id, annotation in by_scene.get(scene_id, [])
                        if all(annotation.get(key) == value for key, value in identifiers.items())
                        and (not records or annotation_record_ids(annotation) == records)
                    ]
                else:
                    identity_method = 'same_scene_exact_type_text_time'
                    observed = finite_annotation_time(candidate.get('timestamp_sec'))
                    text = candidate.get('target_content')
                    annotation_type = candidate.get('annotation_type')
                    if observed is None or not isinstance(text, str) or not text.strip() or not annotation_type:
                        continue
                    matches = [
                        (ann_id, annotation)
                        for ann_id, annotation in by_scene.get(scene_id, [])
                        if annotation.get('type') == annotation_type
                        and annotation.get('target_content') == text
                        and finite_annotation_time(annotation.get('timestamp_sec')) == observed
                        and (not candidate.get('bbox') or candidate['bbox'] == (
                            annotation.get('target_bbox') or annotation.get('annotation_bbox') or annotation.get('bbox')
                        ))
                    ]
                # Unknown, conflicting, or non-unique IDs stay properties, not guessed edges.
                if len(matches) != 1:
                    continue
                ann_id, annotation = matches[0]
                ref = target.get("grounded_referent") or {}
                corroboration = {}
                if ref.get("annotation_id") == candidate.get("annotation_id") and ref.get("supporting_speech"):
                    witnesses = ref["supporting_speech"]
                    if all((witness := self.pre.segment_data.get(w.get("segment_id"))) and
                           witness.get("scene_id")==scene_id and w["segment_id"]!=seg_id and
                           w.get("quote") and w["quote"] in witness["text"] for w in witnesses):
                        corroboration = {"inference_basis":ref["basis"],
                                         "support_segment_ids":[w["segment_id"] for w in witnesses]}
                self.c.add(seg_id, 'DEICTIC_CANDIDATE', ann_id, {
                    **corroboration,
                    'match_method': candidate.get('match_method') or target.get('match_method') or 'provided_candidate',
                    **({'deixis_policy': target['policy'],
                        'evidence_time_sec': candidate.get('evidence_time_sec'),
                        'new_stroke_during_speech': candidate.get('new_stroke_during_speech'),
                        'lexical_support': candidate.get('lexical_support')}
                       if target.get('policy') else {}),
                    'identity_match_method': identity_method,
                    'confidence': candidate.get('confidence'),
                    'confidence_basis': 'annotation_detection_not_reference_resolution',
                    'semantic_alignment': 'unverified',
                    'resolution_status': ('inferred' if (target.get('grounded_referent') or {}).get('annotation_id')
                                          and target['grounded_referent']['annotation_id'] == candidate.get('annotation_id')
                                          else 'candidate'),
                    'candidate_rank': rank,
                    'scene_id': scene_id,
                    'annotation_id': annotation.get('annotation_id'),
                    'evidence_event_id': annotation.get('evidence_event_id'),
                    'record_ids': annotation_record_ids(annotation),
                    'annotation_observed_sec': finite_annotation_time(annotation.get('timestamp_sec')),
                })

# ============================================================================
#  개념 레이어 빌더 (Gemini)
# ============================================================================

class ConceptLayerBuilder:

    def __init__(self, pre: Preprocessor, collector: TripleCollector, config: Config):
        self.pre        = pre
        self.c          = collector
        self.cfg        = config
        self.normalizer = ConceptNormalizer()

    def build(self):
        content = self._build_full_content()
        if not content.strip():
            logger.warning("전체 콘텐츠가 비어있음")
            return

        domain, subdomain = self.resolve_domain(content)
        logger.info(f"  도메인: {domain} / {subdomain}")

        # ── 1. 엔티티 추출 ───────────────────────────────────────────────────
        logger.info("엔티티 레이어 추출 중...")
        result = self._call_gemini(EXTRACTION_PROMPT.format(
            domain=domain, subdomain=subdomain, content=content
        ))
        if not result:
            return

        entities_raw: List[Dict]          = result.get('entities', [])
        relations_raw: List[Dict]         = result.get('relations', [])
        mentions_raw: Dict[str, List[str]] = result.get('mentions', {})

        logger.info(f"  모델 반환: entities={len(entities_raw)}, "
                    f"relations={len(relations_raw)}, "
                    f"mentions_entries={len(mentions_raw)}")

        # ── 2. Entity 노드 ───────────────────────────────────────────────────
        registered: Dict[str, str] = {}  # raw_name → slug
        for entry in entities_raw:
            name      = entry.get('name', '') if isinstance(entry, dict) else entry
            ent_type  = entry.get('type', 'concept') if isinstance(entry, dict) else 'concept'
            if ent_type not in ENTITY_TYPES:
                ent_type = 'concept'
            norm  = self.normalizer.normalize(name)
            slug  = ConceptNormalizer.to_slug(norm)
            if not slug:
                continue
            registered[name] = slug
            display = ConceptNormalizer.to_display_name(norm)
            self.c.add(f'concept/{slug}', 'type', 'Concept', {
                'name':        display,
                'entity_type': ent_type,
            })

        slug_set = set(registered.values())

        # ── 3. MENTIONS / APPEARS_IN 트리플 ─────────────────────────────────
        for entity_name, source_ids in mentions_raw.items():
            norm = self.normalizer.normalize(entity_name)
            slug = ConceptNormalizer.to_slug(norm)
            if slug not in slug_set:
                continue
            for source_id in source_ids:
                if source_id.startswith('segment/'):
                    seg_data = self.pre.segment_data.get(source_id)
                    if not seg_data:
                        continue
                    self.c.add(source_id, 'MENTIONS', f'concept/{slug}', {
                        'stressed': seg_data.get('stressed', False),
                        'start':    seg_data['start'],
                        'end':      seg_data['end'],
                    })
                elif source_id.startswith('slide_'):
                    if source_id in self.pre.slide_map:
                        self.c.add(source_id, 'APPEARS_IN', f'concept/{slug}')

        # ── 4. entity↔entity 관계 ────────────────────────────────────────────
        for rel in relations_raw:
            from_raw = rel.get('from', '')
            to_raw   = rel.get('to', '')
            rel_type = rel.get('type', '')
            if rel_type not in RELATION_TYPES:
                continue
            from_slug = ConceptNormalizer.to_slug(self.normalizer.normalize(from_raw))
            to_slug   = ConceptNormalizer.to_slug(self.normalizer.normalize(to_raw))
            if not from_slug or not to_slug or from_slug == to_slug:
                continue
            if from_slug not in slug_set or to_slug not in slug_set:
                continue
            self.c.add(f'concept/{from_slug}', rel_type, f'concept/{to_slug}')

        logger.info(f"✓ 엔티티 레이어 완료: entity {len(slug_set)}개")

    def _build_full_content(self) -> str:
        """
        fused.json → [source_id] 태그 포함 전체 텍스트 조합
        슬라이드 제목([slide_XXX]) + 세그먼트([segment/NNNN])
        """
        lines = []
        seg_idx = 0

        for slide in self.pre.slides:
            sid   = slide['slide_id']
            title = slide.get('title', '')
            lines.append(f'\n--- {sid}: {title} ---')
            lines.append(f'[{sid}] {title}')
            slide_text = str(slide.get('slide_text') or '').strip()
            if slide_text:
                lines.append(f'[{sid}] {slide_text}')

            # 강조 키워드도 슬라이드 소스로 추가
            for kw_entry in slide.get('emphasized_keywords', []):
                kw = kw_entry.get('keyword', '')
                if kw:
                    lines.append(f'[{sid}] {kw}')

            # 세그먼트 (오디오 전사)
            for ctx in slide.get('contexts', []):
                for seg in ctx.get('segments', []):
                    seg_id = f'segment/{seg_idx:04d}'
                    lines.append(f'[{seg_id}] {seg["text"]}')
                    seg_idx += 1

        return '\n'.join(lines)

    def _call_gemini(self, prompt: str) -> Optional[Dict]:
        try:
            from .config import get_openai_client
            client = get_openai_client()
            if client is None:
                raise RuntimeError("OPENAI_API_KEY is required for graph extraction")
            model = os.getenv("GRAPHLEC_GRAPH_EXTRACTION_MODEL", "gpt-6-luna")
            response = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}, max_completion_tokens=16384,
            )
            try:
                from .cost_report import record_model_call

                record_model_call(
                    stage="stage6_graph_triples",
                    provider="openai",
                    model=model,
                    response=response,
                    prompt_chars=len(prompt),
                )
            except Exception:
                pass
            text = response.choices[0].message.content or ""
            if '```json' in text:
                text = text.split('```json')[1].split('```')[0]
            elif '```' in text:
                text = text.split('```')[1].split('```')[0]

            # 탭·개행을 제외한 제어 문자 제거 (JSON 파싱 실패 방지)
            text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', text)

            return json.loads(text.strip())

        except json.JSONDecodeError as e:
            logger.error(f"  ✗ JSON 파싱 실패: {e}")
            try:
                logger.error(
                    f"  ✗ 실패 지점 전후: {text[max(0, e.pos-100):e.pos+100]!r}"
                )
            except Exception:
                pass
            raise
        except Exception as e:
            logger.error(f"  ✗ Graph extraction model call failed: {e}")
            raise

    def resolve_domain(self, content: str) -> Tuple[str, str]:
        if self.cfg.domain:
            return self.cfg.domain, self.cfg.subdomain
        # 토큰 절약: 앞 3000자만 사용
        domain_result = self._call_gemini(DOMAIN_PROMPT.format(content=content[:3000]))
        domain, subdomain = resolve_domain_from_api(domain_result)
        self.cfg.domain = domain
        self.cfg.subdomain = subdomain
        return domain, subdomain


# ============================================================================
#  파이프라인
# ============================================================================

class GraphPipeline:

    def __init__(self, config: Config = None):
        self.config = config or Config()

    @staticmethod
    def _slide_level_keywords(slide: Dict) -> list[Dict]:
        def as_float(value) -> float:
            try:
                return float(value or 0.0)
            except (TypeError, ValueError):
                return 0.0

        keywords: list[Dict] = []
        for entry in slide.get('emphasized_keywords', []) or []:
            if not isinstance(entry, dict):
                continue
            sources = [s for s in entry.get('sources', []) if s == 'visual']
            visual_score = as_float(entry.get('visual_score'))
            slide_text_score = as_float(entry.get('slide_text_score'))
            if not sources and visual_score == 0.0 and slide_text_score == 0.0:
                continue
            keywords.append({
                'keyword': entry.get('keyword') or entry.get('text') or entry.get('name'),
                'sources': sources,
                'visual_score': visual_score,
                'slide_text_score': slide_text_score,
            })
        return [kw for kw in keywords if kw.get('keyword')]

    @staticmethod
    def _merge_slide_level_fields(fused: Dict) -> list[Dict]:
        from .fused_to_graphrag_text import BASELINES, comparison_document
        if fused.get("evidence_profile") in BASELINES:
            comparison_document(fused)
            return []
        if not fused.get('scenes') and fused.get('slides'):
            slides = []
            for slide in fused.get('slides') or []:
                merged = dict(slide)
                merged['slide_node_emphasis_score'] = slide.get('emphasis_score', {})
                merged['slide_node_emphasized_keywords'] = GraphPipeline._slide_level_keywords(slide)
                slides.append(merged)
            return slides
        slide_by_id = {
            str(slide.get('slide_id') or '').strip(): slide
            for slide in fused.get('slides', []) or []
            if str(slide.get('slide_id') or '').strip()
        }
        slide_level_fields = (
            'emphasized_keywords',
            'annotation_highlights_summary',
            'annotations_summary',
            'slide_topic_keywords',
            'slide_topic_keyword_scores',
            'slide_topic_keyword_score',
        )
        merged_scenes = []
        for scene in fused.get('scenes', []) or []:
            merged = dict(scene)
            slide = slide_by_id.get(str(scene.get('slide_id') or '').strip())
            if slide:
                if slide.get('emphasis_score'):
                    merged['slide_node_emphasis_score'] = slide.get('emphasis_score')
                if slide.get('emphasized_keywords'):
                    merged['slide_node_emphasized_keywords'] = GraphPipeline._slide_level_keywords(slide)
                for field in slide_level_fields:
                    if not merged.get(field) and slide.get(field):
                        merged[field] = slide.get(field)
                if not merged.get('emphasis_score') and slide.get('emphasis_score'):
                    merged['emphasis_score'] = slide.get('emphasis_score')
            merged_scenes.append(merged)
        return merged_scenes

    def run(self):
        start = time.time()
        cfg = self.config

        print('\n' + '='*70)
        print('📐 그래프 트리플 생성 파이프라인')
        print('='*70)
        print(f'  fused      : {cfg.fused_path}')
        print(f'  output     : {cfg.output_triples_parquet} (+ nodes/edges parquet)')

        # ── 데이터 로드 ──────────────────────────────────────────────────────
        print('\n[Step 1] 데이터 로드')
        with open(cfg.fused_path, encoding='utf-8') as f:
            fused = json.load(f)
        from .fused_to_graphrag_text import BASELINES, comparison_document
        if fused.get("evidence_profile") in BASELINES:
            comparison_document(fused)
            return
        slides = self._merge_slide_level_fields(fused)
        logical_slide_count = len({
            slide.get('slide_number')
            for slide in slides
            if slide.get('slide_number') is not None
        })
        logger.info(f"✓ scene {len(slides)}개 / slide {logical_slide_count}개")

        # ── 전처리 ───────────────────────────────────────────────────────────
        print('\n[Step 2] 전처리')
        pre = Preprocessor(slides)
        collector = TripleCollector()
        # In a comparison, Microsoft GraphRAG is the sole concept engine at every level.
        concept_builder = None if fused.get("evidence_profile") == "L4" else ConceptLayerBuilder(pre, collector, cfg)
        domain_content = concept_builder._build_full_content() if concept_builder else ""
        if domain_content.strip():
            domain, subdomain = concept_builder.resolve_domain(domain_content)
            logger.info(f"✓ 도메인 확정: {domain} / {subdomain}")

        # ── 구조 레이어 ───────────────────────────────────────────────────────
        print('\n[Step 3] 구조 레이어 생성')
        struct_builder = StructureLayerBuilder(pre, collector, cfg)
        struct_builder.build()
        struct_count = len(collector.triples)
        logger.info(f"✓ 구조 트리플: {struct_count}개")

        # ── 개념 레이어 ───────────────────────────────────────────────────────
        if concept_builder:
            print('\n[Step 4] 개념 레이어 생성 (OpenAI)')
            concept_builder.build()
        concept_count = len(collector.triples) - struct_count
        logger.info(f"✓ 개념 트리플: {concept_count}개")

        # ── 후처리: abstracts 방향 교정 ──────────────────────────────────────
        print('\n[Step 4.5] abstracts 방향 후처리')
        collector.postprocess_abstracts()

        # ── Parquet 출력 (triples + nodes + edges) ───────────────────────────
        print('\n[Step 5] Parquet 출력')
        pq_paths = collector.write_parquet_outputs(cfg.stem, cfg.output_dir)

        elapsed = time.time() - start
        print('\n' + '='*70)
        print('✅ 완료')
        print('='*70)
        print(f'  구조 트리플 : {struct_count}개')
        print(f'  개념 트리플 : {concept_count}개')
        print(f'  전체 트리플 : {len(collector.triples)}개')
        print(f'  처리 시간   : {elapsed:.2f}초')
        print(f'  출력 파일   :')
        print(f'    triples : {pq_paths["triples"]}')
        print(f'    nodes   : {pq_paths["nodes"]}')
        print(f'    edges   : {pq_paths["edges"]}')


# ============================================================================
#  메인
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='멀티모달 강의 그래프 트리플 생성')
    parser.add_argument('--stem',       required=True,              help='강의 파일 stem (예: os1-1)')
    parser.add_argument('--output_dir', default='output',           help='출력 디렉토리 (기본: output)')
    parser.add_argument('--slides_dir', default='output_slides',    help='슬라이드 디렉토리')
    parser.add_argument('--title',      default='강의',              help='강의 제목')
    parser.add_argument('--model',      default=GEMINI_GENERATIVE_MODEL)
    parser.add_argument('--domain', default='', help='Use a fixed lecture domain instead of inferring it')
    parser.add_argument('--subdomain', default='', help='Use a fixed lecture subdomain')
    args = parser.parse_args()

    cfg = Config(
        stem          = args.stem,
        output_dir    = Path(args.output_dir),
        slides_dir    = Path(args.slides_dir),
        lecture_title = args.title,
        gemini_model  = args.model,
        domain        = args.domain,
        subdomain     = args.subdomain,
    )

    if not cfg.fused_path.exists():
        print(f'❌ fused 파일 없음: {cfg.fused_path}')
        return
    if not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY 환경변수가 설정되지 않았습니다')

    GraphPipeline(cfg).run()


if __name__ == '__main__':
    main()
