"""
GraphLEC 질의 전용 FastAPI 서비스.

UI(React) 또는 내부 서비스로부터 stem + question 을 전달받아 처리한다.

/internal/query: 질문 유형에 따라
  - 구조(structural): LLM이 Cypher 생성 → Neo4j 조회(읽기 전용 검증, $stem 필수)
  - 내용(content): 의도 추론(LLM JSON) → Neo4j 광범위 조회 → 임베딩 재순위·MMR → Lance 2-pass → Gemini 답변
  그래프 근거가 없으면 답변 거부.

/internal/query_graph_evidence: 키워드 기반 엣지 근거(디버그·경량 조회용, 기존 유지).
"""

from __future__ import annotations

import json
import base64
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from pipeline.lance_ingest import default_lance_root, lance_search  # noqa: E402

from .content_retrieval import (  # noqa: E402
    EvidenceItem,
    comparison_question,
    _prompt_ordered_items,
    build_prompt_contexts,
    build_sectioned_context,
    infer_intents_json,
    run_enhanced_content_pipeline,
    _structured_to_items,
    _has_lecture_overview_scope as _retrieval_overview_scope,
    _is_visual_query as _retrieval_visual_query,
)
from .temporal_retrieval import requested_time_seconds
from .screen_evidence import SCREEN_QUERY, jointly_cited, paired_answer_guidance, render_paired_answer, screen_context, screen_prompt, select_screen_evidence
from .temporal_citations import temporal_citations
from .utterance_ink import speech_scoped, SCOPE_NOTE
from .mark_lookup import mark_types
from .ink_position import comparison_axis, lookup_pair, pair_context
from .evidence_metadata import evidence_catalog, load_annotation_frames, load_slides, metadata_context
from .numbered_slide_retrieval import numbered_slide_context, requested_slide_numbers, run_numbered_slide_queries
from .answer_grounding import GROUNDING_COMPLETENESS_RULES
from .answer_review import check_uncited, review_answer, shown_sources
from .lecture_focus import focus_instruction, lecture_focus_mode
from . import comparison_plan as paired
from . import reviewed_retrieval as reviewed
from . import query_paths
app = FastAPI(title="GraphLEC Query Service", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY_2") or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
GEMINI_ANSWER_MODEL = os.getenv("GEMINI_ANSWER_MODEL", "gemini-2.5-flash")
QUERY_LLM_PROVIDER = os.getenv("QUERY_SERVICE_LLM_PROVIDER", "gemini").strip().lower()
QUERY_OPENAI_MODEL = os.getenv("QUERY_SERVICE_OPENAI_MODEL", "gpt-5.4").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
TOP_K = int(os.getenv("GRAPHLEC_TOP_K", "8"))
GRAPH_TOP_K = int(os.getenv("GRAPHLEC_GRAPH_TOP_K", "12"))
RETRY_DELAYS = [0, 5, 15, 30]
NEO4J_URI = os.getenv("NEO4J_URI", "").strip()
NEO4J_USER = os.getenv("NEO4J_USER", "").strip()
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

GRAPH_SCHEMA = """
노드 타입과 주요 프로퍼티:
- Video          : id, stem, title, domain, subdomain
- Slide          : id, stem, slide_number, title, slide_text, t1_structure, visual_asset_text, slide_type, emphasis_total, emphasis_score, emphasis_keywords_text
- VisualAsset    : id, stem, asset_type, description, raw_text, slide_number, scene_number, title, image_path
- Scene          : id, stem, source_slide_id, scene_number, slide_number, start_sec, end_sec, role, emphasis_total
- Context        : id, stem, slide_id, scene_id, context_index, start, end, stressed, text
- Segment        : id, stem, start, end, text, stressed
- AnnotationEmphasis : id, stem, type, target_content, handwritten_content, speech_interpretation, speech_alignment, score, confidence, timestamp_sec
- GraphRAGEntity : id, stem, title, type, description, degree, frequency
- GraphRAGTextUnit : id, stem, text, n_tokens
- GraphRAGCommunity : id, stem, title, summary, rank, size

관계 (방향 중요):
- (Video)-[:HAS_SCENE]->(Scene)
- (Video)-[:HAS_SLIDE]->(Slide)
- (Slide)-[:HAS_VISUAL_ASSET]->(VisualAsset)
- (Scene)-[:USES_SLIDE]->(Slide)
- (Scene)-[:HAS_CONTEXT]->(Context)
- (Context)-[:HAS_SEGMENT]->(Segment)
- (Scene)-[:HAS_ANNOTATION]->(AnnotationEmphasis)
- (Segment)-[:TEMPORALLY_OVERLAPS]->(AnnotationEmphasis): 같은 장면의 관측 시각 겹침이며 의미 일치는 미검증
- (Segment)-[:REFERS_TO]->(AnnotationEmphasis)
- (GraphRAGEntity)-[:GRAPHRAG_RELATES_TO]->(GraphRAGEntity)
- (GraphRAGEntity)-[:GRAPHRAG_SUPPORTED_BY]->(GraphRAGTextUnit)
- (GraphRAGTextUnit)-[:GRAPHRAG_MENTIONS_SLIDE]->(Slide)
- (GraphRAGTextUnit)-[:GRAPHRAG_MENTIONS_SCENE]->(Scene)
- (GraphRAGEntity)-[:GRAPHRAG_APPEARS_IN]->(Slide)
- (GraphRAGEntity)-[:GRAPHRAG_APPEARS_IN_SCENE]->(Scene)
- (GraphRAGCommunity)-[:GRAPHRAG_HAS_ENTITY]->(GraphRAGEntity)

금지 패턴:
- Concept 라벨은 사용하지 않는다. 개념 레이어는 GraphRAGEntity가 담당한다.
- (Segment)-[:APPEARS_IN]->(...)
- (...)-[:MENTIONS]->(Slide)

모든 노드 패턴에는 반드시 {{stem: $stem}} 를 포함한다. 쿼리 실행 시 stem 파라미터가 전달된다.
"""

CYPHER_SYSTEM_PROMPT = f"""
너는 강의 영상 분석 그래프 DB를 조회하는 Cypher 전문가다.
아래 스키마를 기반으로 사용자 질문에 맞는 Cypher만 생성한다.

{GRAPH_SCHEMA}

규칙:
1. 읽기 전용: MATCH / OPTIONAL MATCH / WITH / WHERE / RETURN / ORDER BY / LIMIT / SKIP 만 사용한다. CREATE, MERGE, DELETE, SET, REMOVE, LOAD CSV, FOREACH, CALL 은 쓰지 않는다.
2. 모든 노드는 반드시 {{stem: $stem}} 조건을 포함한다. 예: MATCH (s:Slide {{stem: $stem}})
3. 파라미터는 $stem 만 외부에서 넣는다. 사용자 입력 문자열을 쿼리 문자열에 직접 이어붙이지 않는다. 검색은 $needle 등 추가 파라미터를 쓸 수 있다.
4. Cypher만 출력한다. 코드 블록(```cypher ... ```) 안에 작성한다.
5. RETURN에 필요한 필드만 명시한다. LIMIT는 30 이하로 둔다.
6. 타임스탬프가 필요하면 Segment.start/end 또는 Scene.start_sec/end_sec을 활용한다. Slide에는 시간 정보가 없습니다.
"""

ANSWER_SYSTEM_PROMPT = """
너는 강의 영상 분석 지식 그래프(및 선택적 보강 텍스트)를 바탕으로 질문에 답하는 어시스턴트다.

[근거 규칙]
- 답변의 사실·관계·용어는 반드시 제공된 "근거" 안에 있을 때만 쓴다.
- 근거에 없으면 추측하지 말고 짧게 "제공된 근거만으로는 답변하기 어렵습니다."라고 한다.
- 근거에 "[질문 의도(모델 추론)]"가 있으면 참고만 하되, 답의 내용은 반드시 그 아래 실제 인용 근거에만 기대어라.
- 의미 검색(보조)로 표시된 텍스트은 그래프 근거와 모순 없을 때만 보강에 사용한다.
- 밑줄·동그라미·필기·표시의 존재와 대상은 실제 표시 기록으로 확인한다. 질문의 전제나 일반 설명만으로 표시를 보았다고 답하지 않는다.
- 연결 묶음은 슬라이드·발화·표시의 출처 관계를 제공한다. 시간 겹침이나 지시어 후보를 검증된 의미 일치로 단정하지 않는다.
- 지시 표현을 설명할 때 실제 필기 원본과 발화가 함께 있으면, 화면에서 확인한 대상과 발화에서 추론한 뜻을 구별해 설명한다. 둘을 결합해 설명한 문장에 두 출처를 인용한다. 같은 시각이었다는 사실만으로 대상을 확정하지 않는다.
- '문맥상 …의 추정 대상'은 발화와 실제 필기가 함께 뒷받침하는 해석이다. 그 해석으로 지시 대상을 설명한 문장에는 실제로 사용한 발화와 필기를 인용한다. 같은 문장에서 이름을 생략했다는 이유만으로 답을 유보하지 않는다. 발화나 슬라이드만으로 답한 문장에 필기 인용을 덧붙이지 않는다. 자료가 충돌하거나 여러 대상이 가능하면 그 모호성을 설명한다.

[복합 질문]
- 질문이 정의와 예시·사례 등을 동시에 요구하면, 근거에서 가능한 범위로 각 요구를 모두 다룬다.
- 특정 요구에 해당하는 근거가 없으면 그 한 가지만 정중하게 짧게 밝힌다.

[답변 스타일]
1. 질문에 직접 필요한 내용만 답한다. 근거가 많아도 전부 나열하지 말고 핵심만 추린다.
2. 기본 답변은 1문장 요약 + 최대 4개 항목으로 작성한다. 각 항목은 한 문장으로 짧게 쓴다.
3. 사용자가 "자세히", "구체적으로", "전부", "비교표"처럼 확장을 요청한 경우에만 더 길게 답한다.
4. 내용 설명 질문에서는 초 단위 시간·구간·슬라이드 번호를 불필요하게 본문에 쓰지 않는다.
5. 사용자가 "어디", "어느 슬라이드", "장면", "구간", "언제"처럼 위치를 물으면 슬라이드 번호와 시간 정보를 본문에 직접 답한다. 시간은 가능하면 "24분 57초"처럼 분·초 형식으로 쓴다.
6. 위치 질문이 아닐 때는 "장면 4:", "슬라이드 8:"처럼 출처 위치를 항목 제목으로 쓰지 않는다. 위치 질문일 때는 필요한 위치 정보를 짧게 쓴다.
7. "(GraphRAG 개념)", "(GraphRAG 개념 관계)" 같은 내부 근거 종류명은 사용자에게 노출하지 않는다.
8. 질문에 사례·예시·예를 들어 등이 있으면 근거에서 1개 사례만 넣고, 없으면 "제공된 근거만으로는 사례를 확인하기 어렵습니다."라고 말한다.
9. "정의:", "음성 발췌:" 같은 인위적 소제목 블록을 만들지 않는다.
10. 한국어로 답한다.
""" + GROUNDING_COMPLETENESS_RULES


class InternalQueryRequest(BaseModel):
    stem: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    current_scene_number: Optional[int] = None
    current_slide_number: Optional[int] = None
    conversation_history: list[dict[str, str]] = Field(default_factory=list)


class InternalGraphQueryRequest(BaseModel):
    stem: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=GRAPH_TOP_K, ge=1, le=100)


class RetrievedChunk(BaseModel):
    chunk_id: str = ""
    stem: str = ""
    chunk_type: str = ""
    text: str = ""
    score: Optional[float] = None
    slide_number: Optional[int] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    linked_node_id: Optional[str] = None
    score_breakdown: Optional[dict[str, Any]] = None


class QueryResponse(BaseModel):
    answer: str
    raw_answer: Optional[str] = None  # Model text before presentation; paired-screen answers are JSON.
    timestamps: list[dict]
    graph: dict
    core_graph: dict = Field(default_factory=lambda: {"nodes": [], "edges": []})
    retrieved_chunks: list[RetrievedChunk]
    prompt_contexts: list[str] = Field(default_factory=list)
    evidence_metadata: dict = Field(default_factory=dict)
    screen_evidence: list[dict] = Field(default_factory=list)
    reviewed_evidence: dict = Field(default_factory=dict)
    related_slides: list[dict] = Field(default_factory=list)
    source_mode: str = "default"


class GraphEvidence(BaseModel):
    src_id: str
    src_labels: list[str]
    rel_type: str
    tgt_id: str
    tgt_labels: list[str]
    src_text: str = ""
    tgt_text: str = ""


class GraphEvidenceResponse(BaseModel):
    stem: str
    question: str
    keywords: list[str]
    evidence: list[GraphEvidence]
    count: int


def _to_float_or_none(v: Any) -> Optional[float]:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _to_int_or_none(v: Any) -> Optional[int]:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


STRUCTURAL_KEYWORDS = [
    "몇 번",
    "슬라이드",
    "언제",
    "어디서",
    "강조",
    "몇 초",
    "구간",
    "몇 분",
]

STOPWORDS = {
    "무엇",
    "무슨",
    "어떤",
    "왜",
    "어떻게",
    "언제",
    "어디",
    "누가",
    "몇",
    "이유",
    "방법",
    "설명",
    "의미",
    "개념",
    "차이",
    "관계",
    "있나요",
    "있어요",
    "인가요",
    "인지",
    "하는",
    "하나요",
    "해줘",
    "알려줘",
    "대해",
    "대한",
    "위한",
    "위해",
    "그리고",
    "또는",
    "하지만",
    "그러나",
    "교수",
    "내용",
    "지금",
    "강의",
    "강의에서",
    "가장",
    "가지",
    "슬라이드",
    "뭐야",
    "거야",
    "어디있지",
    "설명해줘",
    "소개하",
    "알려줘",
}

_CYPHER_FORBIDDEN = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|LOAD\s+CSV|FOREACH|DROP|INSERT|CALL)\b",
    re.IGNORECASE,
)


def _is_emphasis_content_question(question: str) -> bool:
    return "강조" in question and any(
        k in question
        for k in ("내용", "뭐", "무엇", "어떤", "핵심", "중요", "키워드", "개념", "정리", "요약")
    )


def classify_question(question: str) -> str:
    if requested_time_seconds(question) is not None:
        return "content"
    if _is_visual_question(question):
        return "content"
    if _is_emphasis_content_question(question):
        return "content"
    if any(k in question for k in ("설명", "내용", "기능", "역할", "정의", "차이", "이유", "의미", "개념")) and any(
        k in question for k in ("구간", "어디", "어디서", "언제", "장면", "씬")
    ):
        return "content"
    if "슬라이드" in question and any(
        k in question
        for k in ("뭐", "무엇", "어떤", "어느", "찾", "알려", "소개", "관련", "다루", "중요", "핵심", "강조", "비중", "순위", "랭킹")
    ):
        return "content"
    if re.search(r"(?<!\w)(?:씬|장면|scene\b|타임(?:스탬프|라인|코드))|"
                 r"(?:재생|시작|종료|강의|영상|소요)\s*시간|시간(?:대|순|코드|표시)", question, re.I):
        return "structural"
    for kw in STRUCTURAL_KEYWORDS:
        if kw in question:
            return "structural"
    return "content"


def extract_keywords_from_question(question: str) -> list[str]:
    keywords: list[str] = []
    quoted = re.findall(
        r"['\u2018\u2019\u201c\u201d\u300c\u300d]"
        r"([^'\u2018\u2019\u201c\u201d\u300c\u300d]+)"
        r"['\u2018\u2019\u201c\u201d\u300c\u300d]",
        question,
    )
    keywords.extend(quoted)
    keywords.extend(re.findall(r'(?:좁은|넓은)\s*의미', question))

    clean = re.sub(r"['\u2018\u2019\u201c\u201d\u300c\u300d]", " ", question)
    clean = re.sub(r"[?？!！.,，。·]", " ", clean)
    tokens = clean.split()
    for tok in tokens:
        original_tok = tok
        tok = re.sub(
            r"(은|는|이|가|을|를|의|에|에서|에게|로|으로|와|과|도|만|까지|부터|처럼|이란|란|으로서|로서)$",
            "",
            tok,
        )
        if len(tok) < 2 and len(original_tok) >= 2:
            tok = original_tok
        tok = tok.strip()
        if tok in {"중요한", "중요하게", "중요도"}:
            tok = "중요"
        elif tok in {"핵심적인", "핵심적"}:
            tok = "핵심"
        elif tok.startswith("비교"):
            tok = "비교"
        elif tok.startswith("강조"):
            tok = "강조"
        if (len(tok) >= 2 or tok in {"표", "그림"}) and tok not in STOPWORDS and tok not in keywords:
            keywords.append(tok)
            if tok == "응용프로그램" and "응용소프트웨어" not in keywords:
                keywords.append("응용소프트웨어")

    seen: set[str] = set()
    out: list[str] = []
    for k in keywords:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _validate_readonly_cypher(cypher: str) -> None:
    if not cypher or not cypher.strip():
        raise ValueError("빈 Cypher")
    if _CYPHER_FORBIDDEN.search(cypher):
        raise ValueError("허용되지 않는 Cypher 키워드가 포함되어 있습니다.")
    if "$stem" not in cypher:
        raise ValueError("Cypher에 $stem 파라미터가 필요합니다.")


def _gemini_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GOOGLE_API_KEY 환경 변수가 없습니다.")
    return genai.Client(api_key=GEMINI_API_KEY)


def _openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY 환경 변수가 없습니다.")
    return OpenAI(api_key=OPENAI_API_KEY)


def _is_retryable_llm_error(error: Exception) -> bool:
    err_s = str(error)
    return any(k in err_s for k in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "high demand", "overloaded"))


def _call_llm_raw(contents: str, system_instruction: str, *, temperature: float = 0.0, max_tokens: int = 2048,
                  json_output: bool = False, source_images: dict[str, bytes] | None = None) -> str:
    last_err: Optional[Exception] = None
    for delay in RETRY_DELAYS:
        if delay:
            time.sleep(delay)
        try:
            if QUERY_LLM_PROVIDER == "openai":
                body = contents
                if source_images:
                    body = [{"type":"text","text":contents}]
                    for sid,image in source_images.items():
                        body.extend([{"type":"text","text":"원본 관측 프레임: "+sid},{"type":"image_url",
                            "image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(image).decode("ascii")}}])
                params = {
                    "model": QUERY_OPENAI_MODEL,
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": body},
                    ],
                    "max_completion_tokens": max_tokens,
                }
                if QUERY_OPENAI_MODEL != "gpt-6-luna":
                    params["temperature"] = temperature
                if json_output:
                    params["response_format"] = {"type":"json_object"}
                r = _openai_client().chat.completions.create(**params)
                return (r.choices[0].message.content or "").strip()
            client = _gemini_client()
            parts = contents
            if source_images:
                from google.genai import types
                parts=[contents]
                for sid,image in source_images.items():
                    parts.extend(["원본 관측 프레임: "+sid, types.Part.from_bytes(data=image,mime_type="image/jpeg")])
            r = client.models.generate_content(
                model=GEMINI_ANSWER_MODEL,
                contents=parts,
                config={
                    "system_instruction": system_instruction,
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                    **({"response_mime_type": "application/json"} if json_output else {}),
                },
            )
            return (r.text or "").strip()
        except Exception as e:
            last_err = e
            if not _is_retryable_llm_error(e):
                raise
    assert last_err is not None
    raise last_err


def _call_gemini_raw(contents: str, system_instruction: str) -> str:
    return _call_llm_raw(contents, system_instruction, temperature=0.0, max_tokens=2048)


def _format_conversation_history(history: list[dict[str, str]], max_chars: int = 1600) -> str:
    lines: list[str] = []
    for turn in history[-12:]:
        role = "사용자" if turn.get("role") == "user" else "답변"
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        content = re.sub(r"\s+", " ", content)
        lines.append(f"{role}: {content[:300]}")
    text = "\n".join(lines)
    return text[-max_chars:]


FOLLOWUP_RESOLUTION_SYSTEM_PROMPT = """
너는 강의 질의응답 시스템의 후속질문 판별기다. 현재 질문이 이전 대화 문맥 없이는 대상을 알 수 없는지 판단하고,
검색에 사용할 독립형 질문을 만든다.

출력은 JSON만 사용한다.
{
  "is_followup": true/false,
  "standalone_question": "검색에 사용할 한국어 질문",
  "reason": "짧은 이유"
}

판단 기준:
- 질문 안에 주어, 대상, 슬라이드 번호, 장면, 개념명이 명시되어 있으면 독립 질문이다.
- "그 그림", "이 내용", "방금 말한 것", "그럼 예시는?"처럼 지시어나 생략된 주어가 이전 대화를 가리키면 후속 질문이다.
- "슬라이드 3에 나온 그림 설명해줘"처럼 질문 안에서 대상이 특정되면 후속 질문이 아니다.
- "운영체제의 예시는 무엇인가?"처럼 "예시"가 있어도 대상이 명시되어 있으면 후속 질문이 아니다.
- 후속 질문이면 이전 대화의 대상과 현재 질문의 요구를 합쳐 standalone_question을 만든다.
- 후속 질문이 아니면 standalone_question은 현재 질문을 그대로 둔다.
"""


def _resolve_followup_question(question: str, conversation_history: Optional[list[dict[str, str]]] = None) -> str:
    question = (question or "").strip()
    if not question or not conversation_history:
        return question

    history = _format_conversation_history(conversation_history, max_chars=1800)
    if not history:
        return question
    contents = f"이전 대화:\n{history}\n\n현재 질문:\n{question}\n"
    try:
        raw = _call_llm_raw(
            contents,
            FOLLOWUP_RESOLUTION_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=512,
        )
    except Exception:
        return question
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        return question
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return question
    standalone = re.sub(r"\s+", " ", str(obj.get("standalone_question") or "")).strip()
    if not standalone:
        return question
    return standalone[:500]


def _call_gemini_answer(
    context: str,
    question: str,
    conversation_history: Optional[list[dict[str, str]]] = None,
    resolved_question: Optional[str] = None,
    paired_screen: Optional[dict] = None,
    position_ids: tuple[str, ...] = (),
    source_images: dict[str, bytes] | None = None,
) -> str:
    history = _format_conversation_history(conversation_history or [])
    history_block = f"이전 대화:\n{history}\n\n" if history else ""
    resolved_block = ""
    if resolved_question and resolved_question.strip() and resolved_question.strip() != question.strip():
        resolved_block = f"이전 대화를 반영한 검색 질문: {resolved_question.strip()}\n\n"
    contents = f"{history_block}현재 질문: {question}\n\n{resolved_block}근거:\n{context}"
    system = ANSWER_SYSTEM_PROMPT
    image_options = {"source_images":source_images} if source_images else {}
    if position_ids:
        system += ("\n서로 다른 필기의 위치를 비교할 수 있는 좌표가 있다. 실제로 그 좌표를 근거로 "
                   "비교했다면 해당 설명에 사용한 출처만 인용한다. 발화만 쓰거나 판단을 보류해도 된다. 후보 출처: "
                   + ", ".join(position_ids))
    if paired_screen:
        system += paired_answer_guidance(paired_screen)
        return _call_llm_raw(contents, system, temperature=0.2, max_tokens=2048, json_output=True, **image_options)
    return _call_llm_raw(contents, system, temperature=0.2, max_tokens=2048, **image_options)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _clean_answer_text(text: str, *, preserve_citations: bool = False) -> str:
    if preserve_citations:
        # A parenthesis may contain both a source-kind label and an actual source ID.
        text = re.sub(r"\(GraphRAG\s+(?:개념(?:\s+관계)?|관계)\)", "", text)
    else:
        prev = None
        while prev != text:
            prev = text
            text = re.sub(r"\([^()]*GraphRAG[^()]*\)", "", text)
    text = re.sub(r"\(음성 발췌\)", "", text)
    text = re.sub(r"\s*,\s*(?=[),])", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _first_sentence(text: str, max_chars: int = 95) -> str:
    text = _clean_answer_text(text)
    if not text:
        return ""
    m = re.search(r"(.+?[.!?。]|.+?입니다\.|.+?합니다\.|.+?합니다)", text)
    sent = (m.group(1) if m else text).strip()
    if len(sent) <= max_chars:
        return sent
    return sent[:max_chars].rsplit(" ", 1)[0].rstrip(" ,.") + "."


def _source_labels_from_chunks(chunks: list[RetrievedChunk]) -> list[str]:
    def sort_key(c: RetrievedChunk) -> tuple[float, float]:
        score = c.score if c.score is not None else float("-inf")
        start = c.start_sec if c.start_sec is not None else float("inf")
        return (-score, start)

    labels: list[str] = []
    seen: set[str] = set()
    for c in sorted(chunks, key=sort_key):
        if c.start_sec is not None:
            key = f"t:{round(c.start_sec)}"
        elif c.slide_number is not None:
            key = f"s:{c.slide_number}"
        else:
            continue
        if key in seen:
            continue
        seen.add(key)
        if c.slide_number is not None:
            labels.append(f"슬라이드 {c.slide_number}")
        if c.start_sec is not None:
            labels.append(f"약 {c.start_sec:.0f}초")
        if len(seen) >= 3:
            break
    return labels


def _format_time_label(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"


def _format_seconds_ko(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes = total // 60
    secs = total % 60
    if minutes:
        return f"{minutes}분 {secs}초"
    return f"{secs}초"


def _convert_second_mentions_to_min_sec(text: str) -> str:
    def repl(match: re.Match) -> str:
        number = match.group(1)
        if "." in number:
            return match.group(0)  # Never round a fractional playback citation.
        try:
            return _format_seconds_ko(float(number))
        except (TypeError, ValueError):
            return match.group(0)

    return re.sub(r"(?<!분\s)(?<!\d)(\d+(?:\.\d+)?)\s*초", repl, text)


def _format_source_block(sources: list[str]) -> str:
    slides: list[str] = []
    times: list[str] = []
    for src in sources:
        slide_match = re.search(r"슬라이드\s*(\d+)", src)
        if slide_match:
            slides.append(slide_match.group(1))
            continue
        sec_match = re.search(r"약\s*(\d+(?:\.\d+)?)초", src)
        if sec_match:
            times.append(_format_time_label(float(sec_match.group(1))))

    lines = ["출처"]
    if slides:
        lines.append(f"- 슬라이드: {', '.join(_dedupe_preserve_order(slides)[:3])}")
    if times:
        lines.append(f"- 시간: {', '.join(_dedupe_preserve_order(times)[:3])}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _is_refusal_answer(text: str) -> bool:
    cleaned = _clean_answer_text(text or "")
    refusal_patterns = (
        "제공된 근거만으로는 답변하기 어렵습니다",
        "제공된 그래프 근거만으로는 답변하기 어렵습니다",
        "근거가 없어 답변할 수 없습니다",
        "답할 수 없습니다",
    )
    return any(p in cleaned for p in refusal_patterns)


def _concise_bullet_body(title: str, body: str) -> str:
    t = title.replace(" ", "")
    if "프로세스" in t or "스레드" in t:
        return "프로그램 실행과 스케줄링을 관리합니다."
    if "메모리" in t:
        return "메모리를 할당하고 보호합니다."
    if "파일" in t or "저장" in t:
        return "파일과 저장장치를 관리합니다."
    if "입출력" in t or "장치" in t:
        return "하드웨어 장치 입출력을 관리합니다."
    if "네트워크" in t:
        return "네트워크 입출력을 관리합니다."
    if "보안" in t or "계정" in t:
        return "사용자 계정과 시스템 보안을 관리합니다."
    if "오류" in t:
        return "오류를 탐지하고 대응합니다."
    return _first_sentence(body, max_chars=45)


def _compact_answer(
    answer: str,
    question: str,
    chunks: Optional[list[RetrievedChunk]] = None,
    source_mode: str = "default",
) -> str:
    """Clean presentation-only noise without truncating or summarizing model content."""
    raw = answer.strip()
    if not raw:
        return raw

    cleaned = _clean_answer_text(raw, preserve_citations=True)
    cleaned = cleaned.replace("**", "")
    preserve_location_text = source_mode in {"visual_location", "scene_location"} or _is_location_question(question)

    cleaned = re.sub(r"[ \t]+[*-]\s+([^:：\n]{1,40})[:：]\s*", r"\n- \1: ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if not preserve_location_text:
        cleaned = re.sub(
            r"\s*\(?\s*관련\s*영상\s*구간에서\s*확인할\s*수\s*있습니다\.?\s*\)?",
            "",
            cleaned,
        )
        cleaned = re.sub(
            r"\n?\s*관련\s*영상\s*구간에서\s*확인할\s*수\s*있습니다\.?\s*",
            "\n",
            cleaned,
        )
        cleaned = re.sub(
            r"\s*\(?\s*관련\s*(?:장면|구간|출처)에서\s*확인할\s*수\s*있습니다\.?\s*\)?",
            "",
            cleaned,
        )
    elif source_mode == "visual_location":
        cleaned = _compact_visual_location_answer(cleaned, preserve_location=True)

    if _is_refusal_answer(cleaned):
        return cleaned

    if preserve_location_text:
        cleaned = _convert_second_mentions_to_min_sec(cleaned)

    return cleaned.strip()


def generate_cypher(question: str, stem: str, intent_hint: str = "") -> str:
    extra = ""
    if intent_hint.strip():
        extra = f"\n질문 의도 힌트(참고): {intent_hint.strip()}\n"
    text = _call_gemini_raw(
        f"stem 파라미터 값은 실행 시 전달된다.{extra}질문: {question}\n\n위 질문에 맞는 Cypher만 생성하라.",
        CYPHER_SYSTEM_PROMPT,
    )
    m = re.search(r"```(?:cypher)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _run_cypher_dicts(session, cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    result = session.run(cypher, **params)
    return [dict(record) for record in result]


def run_cypher_structural(session, cypher: str, stem: str) -> list[dict[str, Any]]:
    _validate_readonly_cypher(cypher)
    return _run_cypher_dicts(session, cypher, {"stem": stem})


def run_cypher_safe_structural(
    session, question: str, stem: str, intent_hint: str = ""
) -> tuple[list[dict[str, Any]], str]:
    cypher = generate_cypher(question, stem, intent_hint=intent_hint)
    try:
        return run_cypher_structural(session, cypher, stem), cypher
    except Exception as e:
        fix_prompt = (
            f"다음 Cypher 실행 또는 검증에 실패했다:\n```cypher\n{cypher}\n```\n"
            f"오류: {e}\n\n읽기 전용만 사용하고 모든 노드에 {{stem: $stem}} 를 포함하라. "
            f"수정된 Cypher만 코드 블록(```cypher```)으로 출력하라."
        )
        fixed_text = _call_gemini_raw(fix_prompt, CYPHER_SYSTEM_PROMPT)
        m = re.search(r"```(?:cypher)?\s*(.*?)```", fixed_text, re.DOTALL)
        fixed_cypher = m.group(1).strip() if m else fixed_text.strip()
        return run_cypher_structural(session, fixed_cypher, stem), fixed_cypher


STRUCTURAL_PROMPT_ROWS = 25


def _build_structural_context(question: str, raw_rows: list[dict[str, Any]], cypher: str) -> str:
    lines = [
        f"질문: {question}",
        "",
        "[지식 그래프 조회 결과 — 구조 질문]",
        f"실행 Cypher:\n{cypher[:2000]}",
        "",
        f"결과(JSON, 상위 {STRUCTURAL_PROMPT_ROWS}행):",
        json.dumps(raw_rows[:STRUCTURAL_PROMPT_ROWS], ensure_ascii=False, default=str),
    ]
    return "\n".join(lines)


def _collect_ids_from_content(structured: dict[str, list[dict[str, Any]]]) -> set[str]:
    ids: set[str] = set()
    for key in ("sub_concepts", "segments", "slides"):
        for r in structured.get(key, []):
            for fld in ("sub_id", "concept_id", "slide_id", "segment_id"):
                v = r.get(fld)
                if v:
                    ids.add(str(v).strip())
    return {x for x in ids if x}


def _collect_ids_from_raw_rows(rows: list[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    id_like = re.compile(r"^(slide_|segment/|annotation/|graphrag/)")

    def walk(v: Any) -> None:
        if isinstance(v, str) and id_like.match(v):
            ids.add(v)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    for row in rows:
        walk(row)
    return ids


def _timestamps_from_content(structured: dict[str, list[dict[str, Any]]]) -> list[dict]:
    ts: list[dict] = []
    for r in structured.get("segments", []):
        start = r.get("start")
        if start is None:
            continue
        try:
            s = float(start)
        except (TypeError, ValueError):
            continue
        end = r.get("end")
        try:
            e = float(end) if end is not None else s
        except (TypeError, ValueError):
            e = s
        label = str(r.get("segment_text", ""))[:50]
        ts.append({"label": label, "start": s, "end": e})
    ts.sort(key=lambda x: x["start"])
    return ts[:20]


def _timestamps_from_structural_rows(rows: list[dict[str, Any]]) -> list[dict]:
    ts: list[dict] = []
    for row in rows:
        for key, val in row.items():
            if key in ("start", "start_sec") and val is not None:
                try:
                    s = float(val)
                except (TypeError, ValueError):
                    continue
                end_val = row.get("end") or row.get("end_sec") or s
                try:
                    e = float(end_val)
                except (TypeError, ValueError):
                    e = s
                label = str(row.get("text") or row.get("title") or row.get("name") or "구간")[:50]
                ts.append({"label": label, "start": s, "end": e})
    seen: set[tuple[float, float]] = set()
    out: list[dict] = []
    for t in sorted(ts, key=lambda x: x["start"]):
        k = (t["start"], t["end"])
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out[:20]


def _graph_from_content_structured(structured: dict[str, list[dict[str, Any]]]) -> dict:
    nodes: dict[str, dict] = {}
    edges: list[dict] = []

    def add_node(nid: str, label: str, ntype: str, title: str = "") -> None:
        if nid and nid not in nodes:
            color_map = {
                "GraphRAGEntity": "#FF6B6B",
                "GraphRAGCommunity": "#FF9F43",
                "Slide": "#4ECDC4",
                "Scene": "#A29BFE",
                "Context": "#81ECEC",
                "Segment": "#45B7D1",
                "VisualAsset": "#F59E0B",
                "AnnotationEmphasis": "#F2994A",
            }
            nodes[nid] = {
                "id": nid,
                "label": (label or nid)[:30],
                "color": color_map.get(ntype, "#4ECDC4"),
                "title": title[:300],
                "type": ntype,
            }

    for r in structured.get("annotations", []):
        aid, scene_id = str(r.get("annotation_id") or ""), str(r.get("scene_id") or "")
        if scene_id:
            add_node(scene_id, "scene", "Scene")
        if aid:
            add_node(aid, str(r.get("target_content") or r.get("handwritten_content") or r.get("annotation_type") or "표시"),
                     "AnnotationEmphasis", str(r.get("target_content") or r.get("handwritten_content") or ""))
        if scene_id and aid:
            edges.append({"from": scene_id, "to": aid, "label": "HAS_ANNOTATION"})

    for r in structured.get("segments", []):
        slid = str(r.get("slide_id", ""))
        scene_id = str(r.get("scene_id", ""))
        ctx_id = str(r.get("context_id", ""))
        segid = str(r.get("segment_id", ""))
        if slid:
            add_node(slid, f"S{r.get('slide_number')}", "Slide", str(r.get("segment_text", ""))[:200])
        if scene_id:
            add_node(scene_id, "scene", "Scene", str(r.get("segment_text", ""))[:200])
        if ctx_id:
            add_node(ctx_id, "ctx", "Context", str(r.get("segment_text", ""))[:200])
        if segid:
            add_node(segid, "seg", "Segment", str(r.get("segment_text", ""))[:200])
        if scene_id and slid:
            edges.append({"from": scene_id, "to": slid, "label": "USES_SLIDE"})
        if scene_id and ctx_id:
            edges.append({"from": scene_id, "to": ctx_id, "label": "HAS_CONTEXT"})
        if ctx_id and segid:
            edges.append({"from": ctx_id, "to": segid, "label": "HAS_SEGMENT"})

    for r in structured.get("temporal_links", []):
        sid, aid = str(r.get("segment_id") or ""), str(r.get("annotation_id") or "")
        if sid in nodes and aid in nodes:
            label = {"new_during_speech":"NEW_INK_DURING","ink_before_named_speech":"INK_BEFORE_NAMED_SPEECH",
                     "growth_during_utterance":"INK_GROWS_DURING",
                     "previous_mark_explicitly_named":"DEICTIC_CANDIDATE",
                     "named_observation_only":"DEICTIC_CANDIDATE"}.get(r.get("match_method"),"TEMPORALLY_OVERLAPS")
            edges.append({"from": sid, "to": aid, "label": label})
    for r in structured.get('deictic_links', []):
        sid, aid = str(r.get('segment_id') or ''), str(r.get('annotation_id') or '')
        if sid in nodes and aid in nodes:
            edges.append({'from': sid, 'to': aid, 'label': 'DEICTIC_CANDIDATE'})

    for r in structured.get("slides", []):
        slid = str(r.get("slide_id", ""))
        if slid:
            add_node(
                slid,
                f"S{r.get('slide_number')}",
                "Slide",
                str(r.get("slide_text", ""))[:200],
            )

    for r in structured.get("visual_assets", []):
        aid = str(r.get("visual_asset_id", ""))
        slid = str(r.get("slide_id", ""))
        if slid:
            add_node(slid, f"S{r.get('slide_number')}", "Slide")
        if aid:
            add_node(
                aid,
                str(r.get("asset_type", "visual")),
                "VisualAsset",
                (str(r.get("description", "")) + "\n" + str(r.get("raw_text", ""))).strip()[:300],
            )
        if slid and aid:
            edges.append({"from": slid, "to": aid, "label": "HAS_VISUAL_ASSET"})

    for r in structured.get("graphrag_entities", []):
        eid = str(r.get("graphrag_entity_id", ""))
        if eid:
            add_node(
                eid,
                str(r.get("graphrag_title", eid)),
                "GraphRAGEntity",
                str(r.get("graphrag_description", ""))[:300],
            )
        for sid, sn in zip(r.get("slide_ids") or [], r.get("slide_numbers") or []):
            sid = str(sid or "")
            if sid:
                add_node(sid, f"S{sn}", "Slide")
                edges.append({"from": eid, "to": sid, "label": "GRAPHRAG_APPEARS_IN"})
        for scene_id in r.get("scene_ids") or []:
            scene_id = str(scene_id or "")
            if scene_id:
                add_node(scene_id, "scene", "Scene")
                edges.append({"from": eid, "to": scene_id, "label": "GRAPHRAG_APPEARS_IN_SCENE"})

    for r in structured.get("graphrag_relationships", []):
        sid, tid = str(r.get("src_id", "")), str(r.get("tgt_id", ""))
        if sid:
            add_node(sid, str(r.get("src_title", sid)), "GraphRAGEntity")
        if tid:
            add_node(tid, str(r.get("tgt_title", tid)), "GraphRAGEntity")
        if sid and tid:
            edges.append({"from": sid, "to": tid, "label": "GRAPHRAG_RELATES_TO"})

    return {"nodes": list(nodes.values()), "edges": edges}


_GRAPH_COLOR_MAP = {
    "GraphRAGEntity": "#FF6B6B",
    "GraphRAGCommunity": "#FF9F43",
    "Slide": "#4ECDC4",
    "Scene": "#A29BFE",
    "Context": "#81ECEC",
    "Segment": "#45B7D1",
    "VisualAsset": "#F59E0B",
}


def _core_reason_score(reason: str) -> float:
    return {
        "answer_location": 100.0,
        "selected_visual_asset": 96.0,
        "selected_relationship": 92.0,
        "selected_entity": 88.0,
        "source_anchor": 78.0,
        "visual_grounding": 74.0,
        "scene_anchor": 72.0,
        "supporting_concept": 58.0,
        "structural_evidence": 50.0,
    }.get(reason, 10.0)


def _node_payload(
    node_id: str,
    label: str,
    node_type: str,
    title: str = "",
    reason: str = "supporting_concept",
    score: Optional[float] = None,
    evidence: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    payload = {
        "id": node_id,
        "label": (label or node_id)[:48],
        "color": _GRAPH_COLOR_MAP.get(node_type, "#64748b"),
        "title": (title or label or node_id)[:500],
        "type": node_type,
        "reason": reason,
        "score": _core_reason_score(reason) if score is None else score,
    }
    if evidence:
        payload["evidence"] = evidence
    return payload


def _merge_node(nodes: dict[str, dict[str, Any]], node: dict[str, Any]) -> None:
    node_id = str(node.get("id") or "")
    if not node_id:
        return
    prev = nodes.get(node_id)
    if not prev or float(node.get("score") or 0) > float(prev.get("score") or 0):
        nodes[node_id] = node


def _edge_payload(
    src: str,
    tgt: str,
    label: str,
    reason: str = "supporting_concept",
    score: Optional[float] = None,
    evidence: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    payload = {
        "from": src,
        "to": tgt,
        "label": label,
        "reason": reason,
        "score": _core_reason_score(reason) if score is None else score,
    }
    if evidence:
        payload["evidence"] = evidence
    return payload


def _slide_label(slide_number: Any, fallback: str = "slide") -> str:
    n = _to_int_or_none(slide_number)
    return f"S{n}" if n is not None else fallback


def _full_graph_lookup(graph: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    nodes = {str(n.get("id")): n for n in graph.get("nodes", []) if n.get("id")}
    edges = {}
    for e in graph.get("edges", []):
        src = str(e.get("from") or e.get("src_id") or "")
        tgt = str(e.get("to") or e.get("tgt_id") or "")
        label = str(e.get("label") or e.get("rel_type") or "")
        if src and tgt and label:
            edges[(src, label, tgt)] = e
    return nodes, edges


def _build_core_graph(
    *,
    stem: str,
    graph: dict[str, Any],
    source_items: list[EvidenceItem],
    source_mode: str,
    related_slides: list[dict[str, Any]],
    retrieved_chunks: list[RetrievedChunk],
    max_nodes: int = 12,
    max_edges: int = 16,
) -> dict[str, Any]:
    """Build the small graph that actually explains the answer evidence."""
    full_nodes, full_edges = _full_graph_lookup(graph)
    nodes: dict[str, dict[str, Any]] = {}
    edges_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    related_slide_numbers = {
        int(s["slide_number"]) for s in related_slides
        if s.get("slide_number") is not None and _to_int_or_none(s.get("slide_number")) is not None
    }
    for c in retrieved_chunks:
        if c.slide_number is not None:
            related_slide_numbers.add(int(c.slide_number))
    evidence_text = "\n".join(
        [it.text for it in source_items if it.text]
        + [c.text for c in retrieved_chunks if c.text]
    ).lower()

    def item_evidence(item: EvidenceItem, note: str = "") -> dict[str, Any]:
        ev: dict[str, Any] = {
            "source_uid": item.uid,
            "source_kind": item.kind,
        }
        if item.retrieval_score is not None:
            ev["retrieval_score"] = item.retrieval_score
        if item.score_breakdown:
            ev["score_breakdown"] = item.score_breakdown
        if item.slide_number is not None:
            ev["slide_number"] = item.slide_number
        if item.start_sec is not None:
            ev["start_sec"] = item.start_sec
        if note:
            ev["note"] = note
        return ev

    def add_node(
        node_id: str,
        label: str,
        node_type: str,
        title: str = "",
        reason: str = "supporting_concept",
        score: Optional[float] = None,
        evidence: Optional[dict[str, Any]] = None,
    ) -> None:
        node_id = str(node_id or "")
        if not node_id:
            return
        existing = full_nodes.get(node_id, {})
        _merge_node(
            nodes,
            _node_payload(
                node_id=node_id,
                label=str(existing.get("label") or label or node_id),
                node_type=str(existing.get("type") or node_type),
                title=str(existing.get("title") or title or label or node_id),
                reason=reason,
                score=score,
                evidence=evidence,
            ),
        )

    def add_edge(
        src: str,
        tgt: str,
        label: str,
        reason: str = "supporting_concept",
        score: Optional[float] = None,
        evidence: Optional[dict[str, Any]] = None,
    ) -> None:
        src, tgt, label = str(src or ""), str(tgt or ""), str(label or "")
        if not src or not tgt or not label:
            return
        key = (src, label, tgt)
        edge = _edge_payload(src, tgt, label, reason=reason, score=score, evidence=evidence)
        prev = edges_by_key.get(key)
        if not prev or float(edge.get("score") or 0) > float(prev.get("score") or 0):
            edges_by_key[key] = edge

    def add_full_edge_if_exists(
        src: str,
        label: str,
        tgt: str,
        reason: str,
        evidence: Optional[dict[str, Any]] = None,
    ) -> None:
        if (src, label, tgt) in full_edges:
            add_edge(src, tgt, label, reason=reason, evidence=evidence)

    for slide_number in related_slide_numbers:
        slide_id = f"slide_{slide_number:03d}"
        add_node(
            slide_id,
            f"S{slide_number}",
            "Slide",
            reason="answer_location",
            evidence={"note": "selected from related_slides/retrieved_chunks"},
        )

    include_scene = source_mode in {"visual_location", "scene_location"}
    include_segment = source_mode == "scene_location"

    for item in source_items:
        row = item.row or {}
        if item.kind == "visual_asset":
            ev = item_evidence(item, "visual asset selected for answer context")
            aid = str(row.get("visual_asset_id") or "")
            slide_id = str(row.get("slide_id") or "")
            slide_number = row.get("slide_number") or item.slide_number
            if slide_id:
                add_node(slide_id, _slide_label(slide_number), "Slide", reason="answer_location", evidence=ev)
            if aid:
                add_node(
                    aid,
                    str(row.get("asset_type") or "visual"),
                    "VisualAsset",
                    (str(row.get("description") or "") + "\n" + str(row.get("raw_text") or "")).strip(),
                    reason="selected_visual_asset",
                    evidence=ev,
                )
            if slide_id and aid:
                add_edge(slide_id, aid, "HAS_VISUAL_ASSET", reason="visual_grounding", evidence=ev)

        elif item.kind in {"slide_text", "slide_concept"}:
            ev = item_evidence(item, "slide evidence selected for answer context")
            slide_id = str(row.get("slide_id") or "")
            if slide_id:
                add_node(
                    slide_id,
                    _slide_label(row.get("slide_number") or item.slide_number),
                    "Slide",
                    str(row.get("slide_text") or item.text),
                    reason="source_anchor",
                    evidence=ev,
                )

        elif item.kind == "segment":
            ev = item_evidence(item, "segment evidence selected for answer context")
            slide_id = str(row.get("slide_id") or "")
            scene_id = str(row.get("scene_id") or "")
            segment_id = str(row.get("segment_id") or "")
            segment_text = str(row.get("segment_text") or item.text)
            if slide_id:
                add_node(slide_id, _slide_label(row.get("slide_number") or item.slide_number), "Slide", reason="source_anchor", evidence=ev)
            if include_scene and scene_id:
                add_node(scene_id, "scene", "Scene", segment_text, reason="scene_anchor", evidence=ev)
            if include_scene and scene_id and slide_id:
                add_edge(scene_id, slide_id, "USES_SLIDE", reason="scene_anchor", evidence=ev)
            if include_segment and segment_id:
                add_node(segment_id, "segment", "Segment", segment_text, reason="structural_evidence", evidence=ev)

        elif item.kind == "graphrag_entity":
            ev = item_evidence(item, "GraphRAG entity selected for answer context")
            eid = str(row.get("graphrag_entity_id") or "")
            if eid:
                add_node(
                    eid,
                    str(row.get("graphrag_title") or eid),
                    "GraphRAGEntity",
                    str(row.get("graphrag_description") or item.text),
                    reason="selected_entity",
                    score=_core_reason_score("selected_entity") + (_to_float_or_none(row.get("final_weight")) or 0.0),
                    evidence=ev,
                )
                if source_mode in {"visual_location", "scene_location", "overview", "default"}:
                    for sid, sn in zip(row.get("slide_ids") or [], row.get("slide_numbers") or []):
                        if related_slide_numbers and _to_int_or_none(sn) not in related_slide_numbers:
                            continue
                        sid = str(sid or "")
                        if sid:
                            add_node(sid, _slide_label(sn), "Slide", reason="source_anchor", evidence=ev)
                            add_edge(eid, sid, "GRAPHRAG_APPEARS_IN", reason="source_anchor", evidence=ev)

        elif item.kind == "graphrag_relationship":
            ev = item_evidence(item, "GraphRAG relationship selected for answer context")
            src = str(row.get("src_id") or "")
            tgt = str(row.get("tgt_id") or "")
            if src:
                add_node(src, str(row.get("src_title") or src), "GraphRAGEntity", reason="selected_relationship", evidence=ev)
            if tgt:
                add_node(tgt, str(row.get("tgt_title") or tgt), "GraphRAGEntity", reason="selected_relationship", evidence=ev)
            if src and tgt:
                add_edge(src, tgt, "GRAPHRAG_RELATES_TO", reason="selected_relationship", evidence=ev)

    if source_mode in {"visual_location", "scene_location"}:
        # Keep location graphs readable: connect selected concepts to chosen scenes only when already selected.
        selected_scene_ids = [nid for nid, node in nodes.items() if node.get("type") == "Scene"]
        selected_entity_ids = [nid for nid, node in nodes.items() if node.get("type") == "GraphRAGEntity"]
        for eid in selected_entity_ids:
            for scene_id in selected_scene_ids[:2]:
                add_full_edge_if_exists(
                    eid,
                    "GRAPHRAG_APPEARS_IN_SCENE",
                    scene_id,
                    "source_anchor",
                    evidence={"note": "selected concept appears in selected scene"},
                )

    if source_mode == "visual_location" and related_slide_numbers:
        slide_ids = {f"slide_{n:03d}" for n in related_slide_numbers}
        candidate_entities: list[tuple[float, str, dict[str, Any]]] = []
        for eid, node in full_nodes.items():
            if node.get("type") != "GraphRAGEntity":
                continue
            label = str(node.get("label") or "").strip()
            title = str(node.get("title") or "").strip()
            hay_terms = [x.lower() for x in (label, title) if len(x.strip()) >= 2]
            text_hit = any(term and term in evidence_text for term in hay_terms)
            linked_slide = any((eid, "GRAPHRAG_APPEARS_IN", sid) in full_edges for sid in slide_ids)
            if not text_hit and not linked_slide:
                continue
            score = _core_reason_score("supporting_concept")
            if linked_slide:
                score += 12.0
            if text_hit:
                score += 18.0
            score += min(6.0, sum(1 for term in hay_terms if term and term in evidence_text) * 2.0)
            candidate_entities.append((score, eid, node, {"text_hit": text_hit, "linked_slide": linked_slide}))

        already = {nid for nid, node in nodes.items() if node.get("type") == "GraphRAGEntity"}
        for score, eid, node, evidence_flags in sorted(candidate_entities, reverse=True):
            if eid in already:
                continue
            add_node(
                eid,
                str(node.get("label") or eid),
                "GraphRAGEntity",
                str(node.get("title") or node.get("label") or eid),
                reason="supporting_concept",
                score=score,
                evidence={
                    "note": "concept matched selected visual evidence and/or related slide",
                    **evidence_flags,
                },
            )
            for sid in slide_ids:
                add_full_edge_if_exists(
                    eid,
                    "GRAPHRAG_APPEARS_IN",
                    sid,
                    "source_anchor",
                    evidence={
                        "note": "supporting concept appears in selected slide",
                        **evidence_flags,
                    },
                )
            already.add(eid)
            if len(already) >= 5:
                break

        selected_entity_ids = [nid for nid, node in nodes.items() if node.get("type") == "GraphRAGEntity"]
        for i, src in enumerate(selected_entity_ids):
            for tgt in selected_entity_ids[i + 1:]:
                add_full_edge_if_exists(
                    src,
                    "GRAPHRAG_RELATES_TO",
                    tgt,
                    "selected_relationship",
                    evidence={"note": "relationship exists between selected/supporting concepts"},
                )
                add_full_edge_if_exists(
                    tgt,
                    "GRAPHRAG_RELATES_TO",
                    src,
                    "selected_relationship",
                    evidence={"note": "relationship exists between selected/supporting concepts"},
                )

    selected_entity_ids = [nid for nid, node in nodes.items() if node.get("type") == "GraphRAGEntity"]
    selected_slide_ids = [
        nid for nid, node in nodes.items()
        if node.get("type") == "Slide"
    ]
    if stem and selected_entity_ids and selected_slide_ids:
        try:
            driver = _neo4j_driver()
            try:
                with driver.session() as session:
                    rows = session.run(
                        """
                        MATCH (e:GraphRAGEntity {stem: $stem})-[r:GRAPHRAG_APPEARS_IN]->(s:Slide {stem: $stem})
                        WHERE e.id IN $entity_ids AND s.id IN $slide_ids
                        RETURN e.id AS entity_id,
                               s.id AS slide_id,
                               s.slide_number AS slide_number
                        LIMIT 48
                        """,
                        stem=stem,
                        entity_ids=selected_entity_ids,
                        slide_ids=selected_slide_ids,
                    )
                    for row in rows:
                        add_edge(
                            str(row.get("entity_id") or ""),
                            str(row.get("slide_id") or ""),
                            "GRAPHRAG_APPEARS_IN",
                            reason="source_anchor",
                            evidence={
                                "note": "selected core concept appears in selected slide",
                                "slide_number": _to_int_or_none(row.get("slide_number")),
                            },
                        )
            finally:
                driver.close()
        except Exception:
            pass

    for i, src in enumerate(selected_entity_ids):
        for tgt in selected_entity_ids[i + 1:]:
            add_full_edge_if_exists(
                src,
                "GRAPHRAG_RELATES_TO",
                tgt,
                "selected_relationship",
                evidence={"note": "relationship exists between selected core concepts"},
            )
            add_full_edge_if_exists(
                tgt,
                "GRAPHRAG_RELATES_TO",
                src,
                "selected_relationship",
                evidence={"note": "relationship exists between selected core concepts"},
            )

    if stem and selected_entity_ids:
        try:
            driver = _neo4j_driver()
            try:
                with driver.session() as session:
                    rows = session.run(
                        """
                        MATCH (a:GraphRAGEntity {stem: $stem})-[r:GRAPHRAG_RELATES_TO]->(b:GraphRAGEntity {stem: $stem})
                        WHERE a.id IN $ids AND b.id IN $ids
                        RETURN a.id AS src_id, b.id AS tgt_id,
                               coalesce(r.description, '') AS description,
                               coalesce(r.emphasis_edge_weight, r.weight, 0) AS weight
                        ORDER BY weight DESC
                        LIMIT 24
                        """,
                        stem=stem,
                        ids=selected_entity_ids,
                    )
                    for row in rows:
                        add_edge(
                            str(row.get("src_id") or ""),
                            str(row.get("tgt_id") or ""),
                            "GRAPHRAG_RELATES_TO",
                            reason="selected_relationship",
                            score=_core_reason_score("selected_relationship") + (_to_float_or_none(row.get("weight")) or 0.0),
                            evidence={
                                "note": "Neo4j relationship between selected core concepts",
                                "description": str(row.get("description") or "")[:300],
                            },
                        )
            finally:
                driver.close()
        except Exception:
            pass

    sorted_nodes = sorted(nodes.values(), key=lambda n: float(n.get("score") or 0), reverse=True)[:max_nodes]
    node_ids = {str(n["id"]) for n in sorted_nodes}
    sorted_edges = sorted(edges_by_key.values(), key=lambda e: float(e.get("score") or 0), reverse=True)
    sorted_edges = [e for e in sorted_edges if str(e.get("from")) in node_ids and str(e.get("to")) in node_ids][:max_edges]
    connected_ids = {str(e.get("from")) for e in sorted_edges} | {str(e.get("to")) for e in sorted_edges}
    if sorted_edges:
        sorted_nodes = [
            n for n in sorted_nodes
            if str(n.get("id")) in connected_ids or n.get("reason") in {"answer_location", "selected_visual_asset"}
        ]
    return {
        "mode": source_mode,
        "nodes": sorted_nodes,
        "edges": sorted_edges,
        "node_count": len(sorted_nodes),
        "edge_count": len(sorted_edges),
    }


def _graph_from_structural_rows(rows: list[dict[str, Any]]) -> dict:
    """LLM Cypher 결과가 다양해 완전한 그래프는 어렵고, 노드 id 문자열만 수집."""
    nodes: dict[str, dict] = {}
    id_like = re.compile(r"^(slide_|segment/|annotation/|graphrag/)")

    def add_from_val(v: Any) -> None:
        if isinstance(v, str) and id_like.match(v) and v not in nodes:
            nodes[v] = {"id": v, "label": v[:30], "color": "#B0C4DE", "title": "", "type": "node"}

    for row in rows:
        for v in row.values():
            add_from_val(v)
            if isinstance(v, dict):
                for x in v.values():
                    add_from_val(x)
    return {"nodes": list(nodes.values()), "edges": []}


def _distance_to_score(dist: float) -> float:
    if dist is None or math.isnan(dist):
        return 0.0
    return 1.0 / (1.0 + float(dist))


def _rows_to_chunks(df) -> list[RetrievedChunk]:
    out: list[RetrievedChunk] = []
    for _, row in df.iterrows():
        dist = row.get("_distance")
        try:
            d = float(dist) if dist is not None else None
        except (TypeError, ValueError):
            d = None
        text = str(row.get("text", ""))
        out.append(
            RetrievedChunk(
                chunk_id=str(row.get("chunk_id", "")),
                stem=str(row.get("stem", "")),
                chunk_type=str(row.get("chunk_type", "")),
                text=text[:2000],
                score=_distance_to_score(d) if d is not None else None,
                slide_number=row.get("slide_number"),
                start_sec=float(row["start_sec"]) if row.get("start_sec") is not None else None,
                end_sec=float(row["end_sec"]) if row.get("end_sec") is not None else None,
                linked_node_id=str(row["linked_node_id"]) if row.get("linked_node_id") is not None else None,
            )
        )
    return out


def _evidence_to_retrieved_chunks(stem: str, items: list[EvidenceItem]) -> list[RetrievedChunk]:
    """LLM 컨텍스트에 실제로 선택된 근거를 API 출처 청크로 변환한다."""
    out: list[RetrievedChunk] = []
    for it in items:
        if it.start_sec is None and it.slide_number is None and it.chunk_type != "text_unit":
            continue
        cid = it.uid
        if cid.startswith("lance:"):
            cid = cid[6:]
        out.append(
            RetrievedChunk(
                chunk_id=cid[:500],
                stem=stem,
                chunk_type=it.chunk_type or it.kind,
                text=it.text[:2000],
                score=it.retrieval_score if it.retrieval_score is not None else it.lance_score,
                slide_number=it.slide_number,
                start_sec=it.start_sec,
                end_sec=it.end_sec,
                linked_node_id=it.linked_node_id,
                score_breakdown=it.score_breakdown,
            )
        )
    return out


def _chunk_needs_segment_label(chunk: RetrievedChunk) -> bool:
    if chunk.start_sec is None:
        return False
    if chunk.chunk_type == "annotation":
        return False
    text = (chunk.text or "").strip()
    if not text:
        return True
    compact = re.sub(r"\s+", "", text)
    if text.startswith("{") or text.startswith("["):
        return True
    return (
        text.startswith("슬라이드")
        or "슬라이드강조점수" in compact
        or text.startswith("시각자료(")
        or chunk.chunk_type in {"slide", "slide_text", "slide_concept", "visual_asset", "lance_strict", "lance_soft"}
    )


def _hydrate_chunk_segment_labels(
    stem: str,
    chunks: list[RetrievedChunk],
    structured: dict[str, list[dict[str, Any]]],
) -> list[RetrievedChunk]:
    segments: list[dict[str, Any]] = []
    for row in structured.get("segments", []):
        text = str(row.get("segment_text") or "").strip()
        start = _to_float_or_none(row.get("start"))
        if not text or start is None:
            continue
        segments.append(
            {
                "text": text,
                "start": start,
                "end": _to_float_or_none(row.get("end")),
                "slide_number": _to_int_or_none(row.get("slide_number")),
                "segment_id": str(row.get("segment_id") or ""),
            }
        )
    if not segments:
        segments = []

    def nearest_segment(chunk: RetrievedChunk) -> Optional[dict[str, Any]]:
        if chunk.start_sec is None:
            return None
        try:
            chunk_slide = int(chunk.slide_number) if chunk.slide_number is not None else None
        except (TypeError, ValueError):
            chunk_slide = None
        candidates = segments
        if chunk_slide is not None:
            slide_candidates = [s for s in segments if s.get("slide_number") == chunk_slide]
            if slide_candidates:
                candidates = slide_candidates
        best = None
        best_gap = float("inf")
        for seg in candidates:
            start = float(seg["start"])
            end = seg.get("end")
            if end is not None and start <= float(chunk.start_sec) <= float(end):
                gap = 0.0
            else:
                gap = abs(start - float(chunk.start_sec))
            if gap < best_gap:
                best_gap = gap
                best = seg
        return best if best is not None and best_gap <= 45.0 else None

    def neo4j_nearest_segment(chunk: RetrievedChunk) -> Optional[dict[str, Any]]:
        if chunk.start_sec is None:
            return None
        try:
            driver = _neo4j_driver()
            try:
                with driver.session() as session:
                    row = session.run(
                        """
                        MATCH (seg:Segment {stem: $stem})
                        WHERE seg.start IS NOT NULL
                          AND abs(toFloat(seg.start) - $target) <= 75.0
                        OPTIONAL MATCH (ctx:Context {stem: $stem})-[:HAS_SEGMENT]->(seg)
                        OPTIONAL MATCH (scene:Scene {stem: $stem})-[:HAS_CONTEXT]->(ctx)
                        OPTIONAL MATCH (scene)-[:USES_SLIDE]->(slide:Slide {stem: $stem})
                        WITH seg, slide,
                             CASE
                               WHEN $slide_number IS NOT NULL
                                    AND slide.slide_number IS NOT NULL
                                    AND toInteger(slide.slide_number) = $slide_number
                               THEN 0 ELSE 1
                             END AS slide_penalty,
                             abs(toFloat(seg.start) - $target) AS gap
                        RETURN coalesce(seg.text, '') AS text,
                               seg.start AS start,
                               seg.end AS end,
                               coalesce(seg.id, '') AS segment_id,
                               slide.slide_number AS slide_number
                        ORDER BY slide_penalty ASC, gap ASC
                        LIMIT 1
                        """,
                        stem=stem,
                        target=float(chunk.start_sec),
                        slide_number=_to_int_or_none(chunk.slide_number),
                    ).single()
                    if not row:
                        return None
                    text = str(row.get("text") or "").strip()
                    start = _to_float_or_none(row.get("start"))
                    if not text or start is None:
                        return None
                    return {
                        "text": text,
                        "start": start,
                        "end": _to_float_or_none(row.get("end")),
                        "slide_number": _to_int_or_none(row.get("slide_number")),
                        "segment_id": str(row.get("segment_id") or ""),
                    }
            finally:
                driver.close()
        except Exception:
            return None

    hydrated: list[RetrievedChunk] = []
    for chunk in chunks:
        if not _chunk_needs_segment_label(chunk):
            hydrated.append(chunk)
            continue
        seg = nearest_segment(chunk) or neo4j_nearest_segment(chunk)
        if not seg:
            hydrated.append(chunk)
            continue
        data = chunk.model_dump() if hasattr(chunk, "model_dump") else chunk.dict()
        data["text"] = seg["text"]
        data["chunk_type"] = "segment"
        data["chunk_id"] = seg.get("segment_id") or data.get("chunk_id", "")
        data["start_sec"] = seg["start"]
        data["end_sec"] = seg.get("end") if seg.get("end") is not None else chunk.end_sec
        if seg.get("slide_number") is not None:
            data["slide_number"] = seg["slide_number"]
        hydrated.append(RetrievedChunk(**data))
    return hydrated


def _structural_rows_to_retrieved_chunks(stem: str, rows: list[dict[str, Any]]) -> list[RetrievedChunk]:
    out: list[RetrievedChunk] = []
    for i, row in enumerate(rows[:25], start=1):
        start_val = row.get("start") if row.get("start") is not None else row.get("start_sec")
        end_val = row.get("end") if row.get("end") is not None else row.get("end_sec")
        start = _to_float_or_none(start_val)
        end = _to_float_or_none(end_val)
        slide_number = _to_int_or_none(row.get("slide_number"))
        label = row.get("text") or row.get("title") or row.get("name")
        text = str(label).strip() if label else json.dumps(row, ensure_ascii=False, default=str)
        out.append(
            RetrievedChunk(
                chunk_id=f"structural:{i}",
                stem=stem,
                chunk_type="structural_row",
                text=text[:2000],
                slide_number=slide_number,
                start_sec=start,
                end_sec=end if end is not None else start,
            )
        )
    return out


def _chunks_to_timestamps(chunks: list[RetrievedChunk]) -> list[dict]:
    ts: list[dict] = []
    seen: set[tuple[float, float, str]] = set()
    for c in chunks:
        if c.start_sec is None:
            continue
        label = (c.text or "")[:50]
        end = c.end_sec if c.end_sec is not None else c.start_sec
        key = (round(c.start_sec, 2), round(end, 2), label)
        if key in seen:
            continue
        seen.add(key)
        ts.append(
            {
                "label": label,
                "start": c.start_sec,
                "end": end,
            }
        )
    return ts[:20]


def _is_visual_question(question: str) -> bool:
    return _retrieval_visual_query(question)


def _is_visual_interpretation_question(question: str) -> bool:
    if not _is_visual_question(question):
        return False
    q = question.replace(" ", "")
    return any(k in q for k in ("뭘의미", "무엇을의미", "의미해", "의미야", "왜", "이유", "설명해", "나타내", "말하는"))


def _is_visual_list_question(question: str) -> bool:
    if not _is_visual_question(question):
        return False
    q = question.replace(" ", "")
    return (
        any(k in q for k in ("이강의에서", "전체", "모두", "전부"))
        and any(k in q for k in ("나오는", "등장하는", "있는장면", "있는슬라이드", "장면들", "슬라이드들", "슬라이드만"))
    )


def _is_lecture_overview_question(question: str) -> bool:
    return bool(lecture_focus_mode(question)) or _retrieval_overview_scope(question)


def _has_lecture_overview_scope(question: str) -> bool:
    q = question.replace(" ", "")
    overview_terms = (
        "강의내용요약",
        "내용요약",
        "전체요약",
        "전체내용",
        "전체흐름",
        "내용정리",
        "강의정리",
        "수업정리",
        "큰그림",
        "뭘배웠",
        "무엇을배웠",
        "어떤내용",
        "주로뭘",
        "주로무엇",
        "주로다뤄",
        "뭘다뤄",
        "무엇을다뤄",
        "전반적으로",
    )
    scoped_summary = (
        ("요약" in q or "정리" in q or "흐름" in q)
        and any(scope in q for scope in ("강의", "수업", "전체", "내용", "전반"))
    )
    return any(
        k in q
        for k in overview_terms
    ) or scoped_summary


def _is_location_question(question: str) -> bool:
    return any(k in question for k in ("구간", "어디", "어디서", "언제", "장면", "씬"))


def _is_definition_question(question: str) -> bool:
    q = question.replace(" ", "")
    return any(k in q for k in ("뭐야", "무엇", "정의", "개념", "뜻이", "의미"))


def _is_comparison_question(question: str) -> bool:
    q = question.replace(" ", "").lower()
    return any(k in q for k in ("차이", "비교", "다른점", "반면", "vs", "versus"))


def _is_core_content_question(question: str) -> bool:
    q = question.replace(" ", "")
    return (
        any(k in q for k in ("핵심", "중요", "주요", "시험", "출제", "나올것같", "나올만한"))
        and any(k in q for k in ("내용", "개념", "키워드", "용어", "알려줘", "뭐야", "정리"))
    )


def _is_emphasis_overview_question(question: str) -> bool:
    q = question.replace(" ", "")
    return "강조" in q and any(k in q for k in ("내용", "뭐", "무엇", "어떤", "핵심", "중요", "키워드", "개념", "정리"))


def _is_emphasis_location_question(question: str) -> bool:
    return "강조" in question and any(k in question for k in ("장면", "씬", "구간", "어디", "언제"))


def _evidence_slide_numbers(items: list[EvidenceItem], kinds: set[str]) -> set[int]:
    slides: set[int] = set()
    for it in items:
        if it.kind not in kinds or it.slide_number is None:
            continue
        try:
            slides.add(int(it.slide_number))
        except (TypeError, ValueError):
            continue
    return slides


def _chunk_score(item: EvidenceItem) -> float:
    score = item.retrieval_score if item.retrieval_score is not None else item.lance_score
    try:
        return float(score) if score is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _emphasis_score_for_item(item: EvidenceItem) -> float:
    row = item.row or {}
    if item.kind == "annotation":
        return _to_float_or_none(row.get("score")) or 0.0
    if item.kind == "segment":
        return max(
            _to_float_or_none(row.get("scene_emphasis_total")) or 0.0,
            _to_float_or_none(row.get("slide_emphasis_total")) or 0.0,
        )
    return _to_float_or_none(row.get("emphasis_total")) or 0.0


def _is_overview_item(item: EvidenceItem) -> bool:
    text = item.text.replace(" ", "").lower()
    return any(
        k in text
        for k in (
            "강의목표",
            "강의의목표",
            "학습목표",
            "목차",
            "개요",
            "chapter",
            "이장의목적",
            "강의의목적",
            "학습의목적",
        )
    )


def _is_overview_text(text: str) -> bool:
    compact = (text or "").replace(" ", "").lower()
    return any(
        k in compact
        for k in (
            "강의목표",
            "강의의목표",
            "학습목표",
            "목차",
            "개요",
            "chapter",
            "이장의목적",
            "강의의목적",
            "학습의목적",
        )
    )


def _is_title_or_intro_text(text: str) -> bool:
    compact = (text or "").replace(" ", "").lower()
    if _is_overview_text(text):
        return True
    if any(k in compact for k in ("[slide_001]", "운영체제의시작과발전")):
        return True
    intro_markers = (
        "알아보도록하죠",
        "알아보도록하겠습니다",
        "알아보고",
        "보겠습니다",
        "시작하겠습니다",
        "들어보셨을",
        "말을많이들었",
    )
    if any(k in compact for k in intro_markers) and len(compact) < 180:
        return True
    return False


def _is_overview_target_question(question: str) -> bool:
    q = question.replace(" ", "")
    return any(k in q for k in ("강의목표", "학습목표", "목차", "개요", "이장의목적", "강의의목적"))


def _is_low_signal_slide_item(item: EvidenceItem) -> bool:
    if item.kind not in {"slide_text", "slide_concept", "visual_asset"}:
        return False
    return _overview_related_score(item) < 3.0 and _chunk_score(item) < 0.75


def _focus_keywords_for_location(question: str) -> list[str]:
    drop = {
        "설명",
        "설명하는",
        "구간",
        "어디",
        "어디서",
        "언제",
        "장면",
        "장면들",
        "씬",
        "교수",
        "알려줘",
    }
    return [k for k in extract_keywords_from_question(question) if k not in drop]


def _source_items_for_question(question: str, items: list[EvidenceItem]) -> list[EvidenceItem]:
    if requested_time_seconds(question) is not None:
        return items
    if _is_visual_question(question):
        # A visual explanation can require speech, concepts and annotations together.
        # Restrict evidence to assets only for an explicit visual inventory request.
        if not _is_visual_list_question(question):
            return items
        visual_items = [
            it for it in items
            if it.kind == "visual_asset" and it.slide_number is not None
        ]
        if visual_items:
            if _is_visual_list_question(question):
                visual_items.sort(key=lambda it: int(it.slide_number or 10**9))
            else:
                visual_items.sort(key=_chunk_score, reverse=True)
            return visual_items[:8 if _is_visual_list_question(question) else 4]

    # Retrieval already applies relevance, diversity and a common evidence budget.
    # Source kinds must not remove one part of a compound question here.
    return items


def _visual_asset_slide_numbers(items: list[EvidenceItem], question: str = "") -> set[int]:
    visual_items = [
        it for it in items
        if it.kind == "visual_asset" and it.slide_number is not None
    ]
    if not visual_items:
        return set()

    if _is_visual_list_question(question):
        slides: set[int] = set()
        for it in visual_items:
            try:
                slides.add(int(it.slide_number))
            except (TypeError, ValueError):
                continue
        return slides

    def score_of(it: EvidenceItem) -> float:
        score = it.retrieval_score if it.retrieval_score is not None else it.lance_score
        try:
            return float(score) if score is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    best_score = max(score_of(it) for it in visual_items)
    slides: set[int] = set()
    for it in visual_items:
        if score_of(it) < best_score - 1e-9:
            continue
        try:
            slides.add(int(it.slide_number))
        except (TypeError, ValueError):
            continue
    return slides


def _filter_location_question_chunks(
    question: str,
    items: list[EvidenceItem],
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    if not _is_location_question(question):
        return chunks

    evidence_slides = _evidence_slide_numbers(items, {"slide_text", "slide_concept", "visual_asset"})
    if not evidence_slides:
        return chunks

    filtered: list[RetrievedChunk] = []
    for c in chunks:
        try:
            slide_number = int(c.slide_number) if c.slide_number is not None else None
        except (TypeError, ValueError):
            slide_number = None
        if slide_number in evidence_slides:
            filtered.append(c)
    return filtered


def _filter_visual_question_chunks(
    question: str,
    items: list[EvidenceItem],
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    if not (_is_visual_list_question(question) or _is_location_question(question)):
        return chunks
    visual_slides = _visual_asset_slide_numbers(items, question)
    if not visual_slides or not _is_visual_question(question):
        return chunks

    filtered: list[RetrievedChunk] = []
    for c in chunks:
        try:
            slide_number = int(c.slide_number) if c.slide_number is not None else None
        except (TypeError, ValueError):
            slide_number = None
        if slide_number in visual_slides and c.chunk_type in {"slide", "visual_asset"}:
            filtered.append(c)
    return filtered


def _source_mode_for(question: str, items: list[EvidenceItem]) -> str:
    if requested_time_seconds(question) is not None:
        return "default"
    if _is_lecture_overview_question(question):
        return "overview"
    if _is_core_content_question(question) or _is_emphasis_overview_question(question):
        return "overview"
    if (_is_visual_list_question(question) or _is_location_question(question)) and _is_visual_question(question) and _visual_asset_slide_numbers(items, question):
        return "visual_location"
    if _is_emphasis_location_question(question):
        return "scene_location"
    return "default"


def _overview_related_score(item: EvidenceItem) -> float:
    row = item.row or {}
    if item.kind in {"slide_text", "slide_concept"}:
        return (
            (_to_float_or_none(row.get("emphasis_total")) or 0.0)
            + (3.0 if row.get("visual_asset_text") or row.get("t1_structure") else 0.0)
        )
    if item.kind == "visual_asset":
        return 12.0
    if item.kind == "segment":
        return max(
            _to_float_or_none(row.get("scene_emphasis_total")) or 0.0,
            _to_float_or_none(row.get("slide_emphasis_total")) or 0.0,
        )
    if item.kind == "graphrag_entity":
        return (
            (_to_float_or_none(row.get("final_weight")) or 0.0)
            + 0.75 * (_to_float_or_none(row.get("emphasis_boost_local")) or 0.0)
            + 0.20 * (_to_float_or_none(row.get("frequency")) or 0.0)
            + 0.10 * (_to_float_or_none(row.get("degree")) or 0.0)
        )
    if item.kind == "graphrag_relationship":
        return (
            (_to_float_or_none(row.get("emphasis_edge_weight")) or 0.0)
            + 0.10 * (_to_float_or_none(row.get("combined_degree")) or 0.0)
        )
    return 0.0


def _related_slides_from_evidence(
    items: list[EvidenceItem],
    chunks: list[RetrievedChunk],
    max_items: int = 6,
    preserve_item_order: bool = False,
    filter_to_visual_slides: bool = True,
    overview_rank: bool = False,
) -> list[dict]:
    scored: list[dict] = []
    visual_slides = _visual_asset_slide_numbers(items) if filter_to_visual_slides else set()
    order_by_slide: dict[int, int] = {}
    for idx, it in enumerate(items):
        if it.slide_number is None:
            continue
        try:
            order_by_slide.setdefault(int(it.slide_number), idx)
        except (TypeError, ValueError):
            continue
    for it in items:
        if visual_slides and it.kind != "visual_asset" and it.slide_number not in visual_slides:
            continue
        score = it.retrieval_score if it.retrieval_score is not None else it.lance_score
        if it.slide_number is not None:
            if overview_rank:
                score = _overview_related_score(it)
            scored.append(
                {
                    "slide_number": it.slide_number,
                    "start_sec": it.start_sec,
                    "score": score,
                    "label": f"슬라이드 {it.slide_number}",
                    "_order": order_by_slide.get(int(it.slide_number), 10**9),
                }
            )
        elif it.kind == "graphrag_entity":
            row = it.row or {}
            item_score = score if score is not None else _overview_related_score(it)
            # Only an actual scene -> slide edge establishes a playback time.
            starts = {}
            for occurrence in row.get("slide_occurrences") or []:
                number = _to_int_or_none(occurrence.get("slide_number"))
                start = _to_float_or_none(occurrence.get("start_sec"))
                if number is not None and start is not None and start >= 0:
                    starts[number] = min(starts.get(number, start), start)
            for slide_number in row.get("slide_numbers") or []:
                try:
                    sn = int(slide_number)
                except (TypeError, ValueError):
                    continue
                if visual_slides and sn not in visual_slides:
                    continue
                scored.append(
                    {
                        "slide_number": sn,
                        "start_sec": starts.get(sn),
                        "score": item_score,
                        "label": f"슬라이드 {sn}",
                        "_order": order_by_slide.get(sn, 10**9),
                    }
                )

    for c in chunks:
        try:
            chunk_slide_number = int(c.slide_number) if c.slide_number is not None else None
        except (TypeError, ValueError):
            chunk_slide_number = None
        if visual_slides and chunk_slide_number not in visual_slides:
            continue
        if c.slide_number is not None and c.chunk_type == "slide":
            score = c.score
            if overview_rank and chunk_slide_number is not None:
                score = float("-inf")
            scored.append(
                {
                    "slide_number": c.slide_number,
                    "start_sec": c.start_sec,
                    "score": score,
                    "label": f"슬라이드 {c.slide_number}",
                    "_order": order_by_slide.get(int(c.slide_number), 10**9),
                }
            )

    if preserve_item_order:
        def _order_value(row: dict) -> int:
            value = row.get("_order")
            return int(value) if value is not None else 10**9

        scored.sort(
            key=lambda r: (
                _order_value(r),
                int(r.get("slide_number") or 10**9),
            )
        )
    else:
        scored.sort(
            key=lambda r: (
                -(float(r.get("score")) if r.get("score") is not None else float("-inf")),
                float(r.get("start_sec")) if r.get("start_sec") is not None else float("inf"),
                int(r.get("slide_number") or 10**9),
            )
        )
    out: list[dict] = []
    seen: set[int] = set()
    for row in scored:
        slide_number = int(row["slide_number"])
        if slide_number in seen:
            continue
        seen.add(slide_number)
        row.pop("_order", None)
        out.append(row)
        if len(out) >= max_items:
            break
    return out


def _topic_keywords_for_related(question: str) -> list[str]:
    instruction_terms = {
        "요약",
        "요약해서",
        "정리",
        "설명",
        "설명해줘",
        "알려줘",
        "과정",
        "내용",
        "강의",
        "수업",
        "특징",
        "종류",
        "개념",
        "정의",
        "뭐야",
        "무엇",
    }
    out: list[str] = []
    compact_q = question.replace(" ", "").lower()
    for kw in extract_keywords_from_question(question):
        k = kw.strip().lower()
        if not k or k in instruction_terms:
            continue
        if k.startswith("실행"):
            k = "실행"
        elif k.startswith("부팅"):
            k = "부팅"
        elif k.startswith("적재"):
            k = "적재"
        if k not in out:
            out.append(k)
    if "응용" in compact_q and "소프트웨어" in compact_q:
        for k in ("응용소프트웨어", "응용 소프트웨어"):
            if k not in out:
                out.append(k)
    if _is_comparison_question(question) and "운영체제" in compact_q and "운영체제" not in out:
        out.insert(0, "운영체제")
    return out[:8]


def _definition_focus_terms(question: str) -> list[str]:
    if not _is_definition_question(question):
        return []
    terms = _topic_keywords_for_related(question)
    q = question.replace(" ", "")
    if "운영체제" in q and "운영체제" not in terms:
        terms.insert(0, "운영체제")
    return terms[:6]


def _definition_signal_hits(text: str) -> int:
    signals = (
        "정의",
        "개념",
        "시스템소프트웨어",
        "소프트웨어",
        "중개",
        "자원관리",
        "자원을관리",
        "관리하고제어",
        "관리",
        "제어",
        "독점",
        "배타",
        "메모리",
        "부팅",
    )
    compact = re.sub(r"\s+", "", (text or "").lower())
    return sum(1 for s in signals if s in compact)


def _strong_definition_signal_hits(text: str) -> int:
    signals = (
        "정의",
        "시스템소프트웨어",
        "중개",
        "핵심단어",
        "실체가있는소프트웨어",
        "컴퓨터가아닙니다",
        "소프트웨어입니다",
    )
    compact = re.sub(r"\s+", "", (text or "").lower())
    return sum(1 for s in signals if s in compact)


def _filter_chunks_to_topic(question: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    if _is_location_question(question) or _is_lecture_overview_question(question):
        return chunks
    if _is_core_content_question(question) or _is_emphasis_overview_question(question) or _is_visual_question(question):
        return chunks

    non_intro = [c for c in chunks if not _is_title_or_intro_text(c.text or "")]
    if non_intro:
        chunks = non_intro

    definition_terms = _definition_focus_terms(question)
    if definition_terms:
        topic_matched = [c for c in chunks if _chunk_keyword_hits(c.text or "", definition_terms) > 0]
        if topic_matched:
            strong_signal = [c for c in topic_matched if _strong_definition_signal_hits(c.text or "") > 0]
            if strong_signal:
                return strong_signal
            with_signal = [c for c in topic_matched if _definition_signal_hits(c.text or "") > 0]
            return with_signal or topic_matched

    keywords = _topic_keywords_for_related(question)
    if not keywords:
        return chunks

    filtered = [c for c in chunks if _chunk_keyword_hits(c.text or "", keywords) > 0]
    if _is_comparison_question(question) and filtered:
        max_hits = max(_chunk_keyword_hits(c.text or "", keywords) for c in filtered)
        if max_hits >= 2:
            focused = [c for c in filtered if _chunk_keyword_hits(c.text or "", keywords) >= 2]
            if focused:
                return focused
    return filtered or chunks


def _chunk_keyword_hits(text: str, keywords: list[str]) -> int:
    if not keywords:
        return 0
    compact = re.sub(r"\s+", "", (text or "").lower())
    hits = 0
    for kw in keywords:
        k = kw.lower()
        if k in compact or k in (text or "").lower():
            hits += 1
    return hits


def _related_slides_from_chunks_for_topic(
    question: str,
    chunks: list[RetrievedChunk],
    max_items: int = 4,
) -> list[dict]:
    keywords = _topic_keywords_for_related(question)
    candidates: list[dict] = []
    for c in chunks:
        if c.slide_number is None:
            continue
        try:
            slide_number = int(c.slide_number)
        except (TypeError, ValueError):
            continue
        text = c.text or ""
        hits = _chunk_keyword_hits(text, keywords)
        base = _to_float_or_none(c.score) or 0.0
        type_bonus = 0.0
        if c.chunk_type in {"segment", "audio", "structural_row"}:
            type_bonus = 0.18
        elif c.chunk_type in {"slide", "slide_text", "slide_concept"}:
            type_bonus = 0.08
        score = base + 0.28 * hits + type_bonus
        candidates.append(
            {
                "slide_number": slide_number,
                "start_sec": c.start_sec,
                "score": score,
                "label": f"슬라이드 {slide_number}",
                "_hits": hits,
            }
        )

    if not candidates:
        return []

    max_hits = max(int(r.get("_hits") or 0) for r in candidates)
    if keywords and max_hits > 0:
        candidates = [r for r in candidates if int(r.get("_hits") or 0) > 0]
    if _is_comparison_question(question) and max_hits >= 2:
        focused = [r for r in candidates if int(r.get("_hits") or 0) >= 2]
        if focused:
            candidates = focused

    candidates.sort(
        key=lambda r: (
            -(float(r.get("score")) if r.get("score") is not None else float("-inf")),
            float(r.get("start_sec")) if r.get("start_sec") is not None else float("inf"),
            int(r.get("slide_number") or 10**9),
        )
    )

    out: list[dict] = []
    seen: set[int] = set()
    for row in candidates:
        slide_number = int(row["slide_number"])
        if slide_number in seen:
            continue
        seen.add(slide_number)
        row.pop("_hits", None)
        out.append(row)
        if len(out) >= max_items:
            break
    return out


def _compact_visual_location_answer(answer: str, preserve_location: bool = False) -> str:
    lines = [ln.strip() for ln in answer.splitlines()]
    kept: list[str] = []
    for ln in lines:
        if not ln:
            if kept and kept[-1]:
                kept.append("")
            continue
        line = re.sub(r"^\d+\.\s*", "- ", ln)
        line = re.sub(r"^[*-]\s*", "- ", line)
        if not preserve_location:
            line = re.sub(r"^-\s*(?:장면|씬|Scene)\s*\d+\s*[:：]\s*", "- ", line, flags=re.IGNORECASE)
            line = re.sub(r"^-\s*슬라이드\s*\d+\s*[:：]\s*", "- ", line)
            line = re.sub(r"^(?:장면|씬|Scene)\s*\d+\s*[:：]\s*", "", line, flags=re.IGNORECASE)
            line = re.sub(r"^슬라이드\s*\d+\s*[:：]\s*", "", line)
        kept.append(line)

    text = "\n".join(kept).strip()
    if not preserve_location:
        text = re.sub(r"\b(?:장면|씬|Scene)\s*\d+\b", "해당 장면", text, flags=re.IGNORECASE)
        text = re.sub(r"\b슬라이드\s*\d+\b", "해당 슬라이드", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _visual_asset_label(asset_type: str) -> str:
    t = (asset_type or "").lower()
    if t == "diagram":
        return "다이어그램"
    if t == "table":
        return "표"
    if t == "chart":
        return "차트"
    if t in {"figure", "image"}:
        return "그림"
    if t == "list":
        return "목록"
    return "시각자료"


def _short_visual_description(text: str) -> str:
    body = re.sub(r"^시각자료\([^)]*\)\s*-\s*슬라이드\s*\d+\s*[^\n]*\n?", "", text or "").strip()
    body = re.sub(r"^이\s*슬라이드는\s*", "", body)
    body = re.sub(r"\s+", " ", body)
    if not body:
        return ""
    m = re.search(r"(.+?(?:다\.|요\.|[.!?。]))(?:\s+|$)", body)
    first = (m.group(1) if m else body).strip()
    return _first_sentence(first, max_chars=72)


def _visual_list_answer(items: list[EvidenceItem]) -> str:
    visual_items = [it for it in items if it.kind == "visual_asset" and it.slide_number is not None]
    if not visual_items:
        return ""

    asset_label = _visual_asset_label(str((visual_items[0].row or {}).get("asset_type", "")))
    lines = [f"이 강의에서 {asset_label}은 총 {len(visual_items)}곳에 나옵니다.", ""]
    for it in visual_items:
        row = it.row or {}
        title = str(row.get("title") or "").strip()
        desc = _short_visual_description(it.text)
        label = f"슬라이드 {it.slide_number}"
        if title:
            label += f": {title}"
        if desc:
            label += f" - {desc}"
        lines.append(f"- {label}")
    return "\n".join(lines).strip()


def _slides_explicitly_mentioned_in_answer(answer: str) -> set[int]:
    slides: set[int] = set()
    for m in re.finditer(r"슬라이드\s*(\d+)", answer or ""):
        try:
            slides.add(int(m.group(1)))
        except (TypeError, ValueError):
            continue
    return slides


def _filter_related_slides_to_answer(
    related_slides: list[dict],
    answer: str,
    question: str,
) -> list[dict]:
    if not related_slides or not _is_visual_question(question):
        return related_slides
    if _is_visual_interpretation_question(question):
        return related_slides
    mentioned = _slides_explicitly_mentioned_in_answer(answer)
    if len(mentioned) != 1:
        return related_slides
    target = next(iter(mentioned))
    filtered = [
        row for row in related_slides
        if int(row.get("slide_number") or -1) == target
    ]
    return filtered or related_slides


def _ensure_visual_asset_related_slides(
    related_slides: list[dict],
    source_items: list[EvidenceItem],
    question: str,
) -> list[dict]:
    if not _is_visual_question(question):
        return related_slides
    out = list(related_slides or [])
    seen = {
        int(row["slide_number"]) for row in out
        if row.get("slide_number") is not None and _to_int_or_none(row.get("slide_number")) is not None
    }
    visual_rows: list[dict] = []
    for idx, it in enumerate(source_items):
        if it.kind != "visual_asset" or it.slide_number is None:
            continue
        try:
            slide_number = int(it.slide_number)
        except (TypeError, ValueError):
            continue
        if slide_number in seen:
            continue
        seen.add(slide_number)
        visual_rows.append(
            {
                "slide_number": slide_number,
                "start_sec": it.start_sec,
                "score": it.retrieval_score if it.retrieval_score is not None else it.lance_score,
                "label": f"슬라이드 {slide_number}",
                "_visual_order": idx,
            }
        )
    if not visual_rows:
        return related_slides
    visual_rows.sort(key=lambda row: (row.get("_visual_order", 10**9), int(row.get("slide_number") or 10**9)))
    merged = out + visual_rows
    for row in merged:
        row.pop("_visual_order", None)
    return merged[:6]


def _align_chunks_to_related_slides(
    chunks: list[RetrievedChunk],
    related_slides: list[dict],
    question: str,
) -> list[RetrievedChunk]:
    if not chunks or not related_slides:
        return chunks
    slide_numbers = {
        int(row["slide_number"]) for row in related_slides
        if row.get("slide_number") is not None and _to_int_or_none(row.get("slide_number")) is not None
    }
    if not slide_numbers:
        return chunks

    def chunk_slide(c: RetrievedChunk) -> Optional[int]:
        try:
            return int(c.slide_number) if c.slide_number is not None else None
        except (TypeError, ValueError):
            return None

    aligned = [c for c in chunks if chunk_slide(c) in slide_numbers]
    if not aligned:
        return chunks
    if _is_comparison_question(question) or len(slide_numbers) <= 3:
        return aligned
    return chunks


def _prune_related_slides(
    related_slides: list[dict],
    chunks: list[RetrievedChunk],
    question: str,
    max_items: int = 2,
) -> list[dict]:
    if not related_slides:
        return related_slides
    if _is_lecture_overview_question(question) or _is_visual_list_question(question):
        return related_slides

    keywords = _topic_keywords_for_related(question)
    chunk_by_slide: dict[int, list[RetrievedChunk]] = {}
    for c in chunks:
        if c.slide_number is None:
            continue
        try:
            sn = int(c.slide_number)
        except (TypeError, ValueError):
            continue
        chunk_by_slide.setdefault(sn, []).append(c)

    scored: list[tuple[float, dict]] = []
    for idx, row in enumerate(related_slides):
        try:
            sn = int(row.get("slide_number"))
        except (TypeError, ValueError):
            continue
        row_chunks = chunk_by_slide.get(sn, [])
        chunk_text = " ".join(c.text or "" for c in row_chunks)
        if _is_title_or_intro_text(chunk_text or str(row.get("label") or "")):
            continue
        keyword_hits = _chunk_keyword_hits(chunk_text, keywords)
        chunk_score = max((_to_float_or_none(c.score) or 0.0) for c in row_chunks) if row_chunks else 0.0
        base = _to_float_or_none(row.get("score")) or 0.0
        has_timed_chunk = any(c.start_sec is not None for c in row_chunks)
        score = base + chunk_score + 0.45 * keyword_hits + (0.35 if has_timed_chunk else 0.0) - 0.03 * idx
        scored.append((score, row))

    if not scored:
        return related_slides[:max_items]

    if keywords:
        max_hits = max(
            _chunk_keyword_hits(" ".join(c.text or "" for c in chunk_by_slide.get(int(row.get("slide_number")), [])), keywords)
            for _, row in scored
            if row.get("slide_number") is not None
        )
        if max_hits > 0:
            focused = [
                (score, row) for score, row in scored
                if _chunk_keyword_hits(
                    " ".join(c.text or "" for c in chunk_by_slide.get(int(row.get("slide_number")), [])),
                    keywords,
                ) > 0
            ]
            if focused:
                scored = focused

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in scored[:max_items]]


def _extract_keywords(question: str) -> list[str]:
    parts = re.split(r"[^0-9A-Za-z가-힣_]+", (question or "").lower())
    out: list[str] = []
    for p in parts:
        if len(p) < 2:
            continue
        if p not in out:
            out.append(p)
    return out[:8]


def _select_lance_supporting_chunks(
    chunks: list[RetrievedChunk], allowed_node_ids: set[str], max_items: int = 4
) -> list[RetrievedChunk]:
    if not chunks or not allowed_node_ids:
        return []
    selected: list[RetrievedChunk] = []
    for c in chunks:
        linked = (c.linked_node_id or "").strip()
        if linked and linked in allowed_node_ids:
            selected.append(c)
            if len(selected) >= max_items:
                break
    return selected


def _build_hybrid_context_base(graph_context: str, supporting_chunks: list[RetrievedChunk]) -> str:
    lines = [graph_context]
    if supporting_chunks:
        lines.extend(["", "[Lance 보강 텍스트]"])
        for i, c in enumerate(supporting_chunks, start=1):
            meta = f"(슬라이드 {c.slide_number}" if c.slide_number is not None else "(출처"
            if c.start_sec is not None:
                meta += f", {c.start_sec:.1f}초"
            meta += ")"
            lines.append(f"{i}. {meta} {c.text[:500]}")
        lines.append("Lance 텍스트는 그래프 근거를 보강하는 범위에서만 사용한다.")
    return "\n".join(lines)


def _augment_answer_context_for_question(context: str, question: str) -> str:
    if not _is_visual_interpretation_question(question):
        return context
    return (
        context
        + "\n\n[답변 지시]\n"
        + "- 이 질문은 시각자료의 위치를 묻는 것이 아니라, 그림/화살표/표현이 의미하는 관계를 묻는 시각 해석 질문이다.\n"
        + "- 본문 첫 문장에 핵심 의미를 답하고, 이어서 근거에 있는 시각 관계를 바탕으로 2~4개 항목으로 설명한다.\n"
        + "- 위치 정보는 본문에 쓰지 말고 UI의 확인 위치 버튼으로만 제공한다.\n"
    )


def _neo4j_driver():
    if not NEO4J_URI or not NEO4J_USER:
        raise HTTPException(
            status_code=503,
            detail="Neo4j 설정이 없습니다. NEO4J_URI/NEO4J_USER/NEO4J_PASSWORD를 확인하세요.",
        )
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        return driver
    except (ServiceUnavailable, Neo4jError) as e:
        raise HTTPException(status_code=503, detail=f"Neo4j 연결 실패: {e}") from e


def graph_search_by_stem_question(stem: str, question: str, top_k: int = GRAPH_TOP_K) -> list[GraphEvidence]:
    keywords = _extract_keywords(question)
    if not keywords:
        return []

    driver = _neo4j_driver()
    try:
        with driver.session() as session:
            rows = session.run(
                """
                MATCH (a {stem: $stem})-[r]->(b {stem: $stem})
                WITH a, r, b,
                     toLower(
                        coalesce(a.id, '') + ' ' +
                        coalesce(a.title, '') + ' ' +
                        coalesce(a.text, '') + ' ' +
                        coalesce(a.name, '') + ' ' +
                        coalesce(b.id, '') + ' ' +
                        coalesce(b.title, '') + ' ' +
                        coalesce(b.text, '') + ' ' +
                        coalesce(b.name, '')
                     ) AS haystack
                WITH a, r, b, haystack, [kw IN $keywords WHERE haystack CONTAINS kw] AS hits
                WHERE size(hits) > 0
                RETURN
                    coalesce(a.id, '') AS src_id,
                    labels(a) AS src_labels,
                    type(r) AS rel_type,
                    coalesce(b.id, '') AS tgt_id,
                    labels(b) AS tgt_labels,
                    coalesce(a.text, a.title, a.name, '') AS src_text,
                    coalesce(b.text, b.title, b.name, '') AS tgt_text,
                    size(hits) AS score
                ORDER BY score DESC, rel_type ASC
                LIMIT $top_k
                """,
                stem=stem,
                keywords=keywords,
                top_k=int(top_k),
            )
            out: list[GraphEvidence] = []
            for row in rows:
                out.append(
                    GraphEvidence(
                        src_id=str(row.get("src_id", "")),
                        src_labels=[str(x) for x in (row.get("src_labels") or [])],
                        rel_type=str(row.get("rel_type", "")),
                        tgt_id=str(row.get("tgt_id", "")),
                        tgt_labels=[str(x) for x in (row.get("tgt_labels") or [])],
                        src_text=str(row.get("src_text", "") or "")[:800],
                        tgt_text=str(row.get("tgt_text", "") or "")[:800],
                    )
                )
            return out
    finally:
        driver.close()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/internal/query_graph_evidence", response_model=GraphEvidenceResponse)
async def internal_query_graph_evidence(req: InternalGraphQueryRequest) -> GraphEvidenceResponse:
    stem = req.stem.strip()
    question = req.question.strip()
    if not stem or not question:
        raise HTTPException(status_code=400, detail="stem/question은 비어 있을 수 없습니다.")

    evidence = graph_search_by_stem_question(stem=stem, question=question, top_k=req.top_k)
    return GraphEvidenceResponse(
        stem=stem,
        question=question,
        keywords=_extract_keywords(question),
        evidence=evidence,
        count=len(evidence),
    )


def _empty_query_response(answer: str = "제공된 그래프 근거만으로는 답변하기 어렵습니다. 질문을 더 구체화하거나 강의 그래프 생성/적재 상태를 확인해주세요.", *, raw_answer: Optional[str] = None) -> QueryResponse:
    return QueryResponse(
        answer=answer,
        raw_answer=raw_answer,
        timestamps=[],
        graph={"nodes": [], "edges": []},
        core_graph={"nodes": [], "edges": []},
        retrieved_chunks=[],
        related_slides=[],
        source_mode="default",
    )


def _deliver_reviewed(lookup, anchors, context, prompts, catalog, audit=None):
    sources, images, skipped = reviewed.pack_sources(lookup, anchors)
    ranking = {r["id"]:(i,r["score"]) for i,r in enumerate((audit or {}).get("candidate_ranking",[]), 1)}
    trace = {"search_candidates": [dict(r, rank=ranking.get(r["id"],(None,None))[0],
                                         score=ranking.get(r["id"],(None,None))[1])
                                   for r in (audit or {}).get("reviewed_search_candidates", [])],
             "selected_anchors": [a["segment_id"] for a in anchors],
             "sources": sources, "image_ids": list(images), "skipped": skipped}
    if sources:
        notes = [reviewed.source_note(s) for s in sources]
        notes.append("첨부 출처는 해당 발화의 지시 위치에 관한 보조 자료다. 자동 추정은 확정이 아니며 "
                     "위치만 관측된 경우 대상의 의미는 발화와 원본을 함께 보고 판단한다. "
                     "답에 실제로 사용한 출처만 인용한다. 발화 자체로 충분하면 화면이나 필기를 인용할 필요는 없다.")
        prompts.extend(notes)
        context += "\n" + "\n".join(notes)
        by_id = {i["id"]:i for i in catalog["items"]}
        for s in sources:
            if s["id"] not in by_id:
                item=dict(id=s["id"],kind=s["kind"],slide_numbers=[s["slide_number"]],start_sec=s["observed_sec"],
                          text=reviewed.source_note(s),extra={})
                by_id[s["id"]]=item
                catalog["items"].append(item)
            item=by_id[s["id"]]
            if not item.get("reviewed_occurrences") and item.get("playback_sec") is None:
                item["playback_sec"]=s["observed_sec"]
            item.setdefault("reviewed_occurrences",[]).append(dict(anchor=s["anchor"],sec=s["observed_sec"],
                phrase=s["phrase"],bbox=s["bbox"],frame_index=s["frame_index"]))
    return context, trace, ({"source_images":images} if images else {})


def _review_chunks(stem,chunks,trace):
    known={c.linked_node_id for c in chunks}
    for s in trace.get("sources",()):
        if s["id"] not in known:
            chunks.append(RetrievedChunk(stem=stem,chunk_id=s["id"],linked_node_id=s["id"],chunk_type=s["kind"],
                text=reviewed.source_note(s),slide_number=s["slide_number"],start_sec=s["observed_sec"]))
            known.add(s["id"])


def _answer_numbered_slides(req: InternalQueryRequest, question: str, numbers: tuple[int, ...]) -> QueryResponse:
    stem = req.stem.strip()
    with _neo4j_driver() as driver, driver.session(default_access_mode='READ') as session:
        structured = run_numbered_slide_queries(session, stem, numbers, extract_keywords_from_question(question),
                                               at_time=requested_time_seconds(question))
        slide_metrics = load_slides(session, stem) if structured['slides'] else {}
        annotation_frames = load_annotation_frames(session, stem, (r['annotation_id'] for r in structured['annotations']))
        lookup = reviewed.source_rows(session,stem,[r["segment_id"] for r in structured["segments"] if reviewed.valid_refs(r)])
    slides = structured['slides']
    missing = [str(n) for n in numbers if not any(s['slide_number'] == n for s in slides)]
    if not slides:
        return _empty_query_response(f"제공된 자료에서 요청한 슬라이드({', '.join(missing)}번)의 근거를 확인할 수 없습니다.")

    context = numbered_slide_context(question, structured)
    if missing:
        context += f"\n확인할 수 없는 슬라이드 번호: {', '.join(missing)}. 이 슬라이드의 내용은 추측하지 않는다."
    refs = [{'slide_number': s['slide_number'], 'start_sec': s['start_sec'],
             'score': 1 - i / len(slides), 'label': f"슬라이드 {s['slide_number']}"} for i, s in enumerate(slides)]
    chunks = [RetrievedChunk(stem=stem, chunk_id=s['slide_id'], linked_node_id=s['slide_id'], chunk_type='slide',
                             text=str(s['slide_text'] or s['t1_structure'] or s['title'] or '')[:2000],
                             slide_number=s['slide_number'], start_sec=s['start_sec'], end_sec=s['end_sec']) for s in slides]
    for row in structured['segments']:
        chunks.append(RetrievedChunk(stem=stem, chunk_id=row['segment_id'], linked_node_id=row['segment_id'],
            chunk_type='segment', text=str(row['segment_text'] or '')[:600], slide_number=row['slide_number'],
            start_sec=row['start'], end_sec=row['end'], score_breakdown={
                'original_start_sec': row['original_start'], 'original_end_sec': row['original_end'],
                'source': 'slide_interval_overlap'}))
    for row in structured['visual_assets']:
        chunks.append(RetrievedChunk(stem=stem, chunk_id=row['visual_asset_id'], linked_node_id=row['visual_asset_id'],
            chunk_type='slide', text=str(row['description'] or row['raw_text'] or '')[:1200],
            slide_number=row['slide_number'], start_sec=row['start_sec'], end_sec=row['end_sec']))
    for row in structured['annotations']:
        chunks.append(RetrievedChunk(stem=stem, chunk_id=row['annotation_id'], linked_node_id=row['annotation_id'],
            chunk_type='annotation', text=' / '.join(str(row.get(k) or '') for k in ('target_content', 'handwritten_content'))[:700],
            slide_number=row['slide_number'], start_sec=row['timestamp_sec'], end_sec=row['timestamp_sec']))
    catalog = evidence_catalog(slide_metrics, annotation_frames=annotation_frames, chunks=chunks, rows=[
        row for key in ('slides','segments','visual_assets','annotations') for row in structured[key]])
    context += '\n' + metadata_context(catalog)
    prompts=[context]
    context,trace,options=_deliver_reviewed(lookup,structured["segments"],context,prompts,catalog)
    try:
        raw_answer = _call_gemini_answer(context, req.question.strip(), req.conversation_history, resolved_question=question, **options)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM 답변 생성 실패: {exc}") from exc
    answer = _compact_answer(raw_answer, question, chunks)
    if _is_refusal_answer(answer):
        empty=_empty_query_response(answer, raw_answer=raw_answer)
        empty.reviewed_evidence,empty.prompt_contexts,empty.evidence_metadata=trace,prompts,catalog
        return empty
    _review_chunks(stem,chunks,trace)
    graph = _graph_from_content_structured(structured)
    return QueryResponse(answer=answer, raw_answer=raw_answer, timestamps=_chunks_to_timestamps(chunks),
        graph=graph, core_graph=graph, retrieved_chunks=chunks,
        prompt_contexts=prompts, related_slides=refs, evidence_metadata=catalog, reviewed_evidence=trace)


@app.post("/internal/query", response_model=QueryResponse)
async def internal_query(req: InternalQueryRequest) -> QueryResponse:
    stem = req.stem.strip()
    raw_question = req.question.strip()
    question = _resolve_followup_question(raw_question, req.conversation_history)
    if not stem or not raw_question:
        raise HTTPException(status_code=400, detail="stem/question은 비어 있을 수 없습니다.")

    audit = {}
    plan = None
    if paired.is_comparison_stem(stem):
        model = QUERY_OPENAI_MODEL if QUERY_LLM_PROVIDER == "openai" else GEMINI_ANSWER_MODEL
        plan = comparison_question(question, extract_keywords_from_question, _call_gemini_raw,
                                   [QUERY_LLM_PROVIDER, model], req.current_slide_number, req.current_scene_number)
        audit.update(plan_id=plan["plan_id"], plan=plan["info"], writer_ids=[])
    result = _execute_query(req, question, plan, audit)
    if plan:
        result.evidence_metadata["search_audit"] = audit
    return result


def _execute_query(req, question, plan, audit):
    stem, raw_question = req.stem.strip(), req.question.strip()
    info = plan["info"] if plan else None
    numbers = tuple(info["numbers"]) if info else requested_slide_numbers(question)
    requested_marks = info["marks"] if info else mark_types(question)
    axis = info["axis"] if info else comparison_axis(question)
    if not plan and numbers and not requested_marks and not axis:
        return _answer_numbered_slides(req, question, numbers)

    driver = _neo4j_driver()
    use_content = (axis or requested_marks or lecture_focus_mode(question)
                   or (requested_time_seconds(question) is not None and speech_scoped(question)))
    # Paired experiments use parameterized graph reads, not fresh model-written Cypher.
    q_type = "content" if plan or use_content else classify_question(question)
    graph_context = ""
    allowed_ids: set[str] = set()
    timestamps: list[dict] = []
    graph: dict = {"nodes": [], "edges": []}
    selected_items: list[EvidenceItem] = []
    answer_contract = {}
    raw_rows: list[dict[str, Any]] = []
    screen_refs = []
    position_pair = ()
    slide_metrics = {}
    intent_weights_for_context: dict[str, float] = {"general": 1.0}

    try:
        with driver.session() as session:
            if q_type == "content":
                graph_context, intent_weights_for_context, allowed_ids, structured, selected_items = run_enhanced_content_pipeline(
                    session,
                    stem,
                    question,
                    extract_keywords_from_question,
                    _call_gemini_raw,
                    current_slide_number=req.current_slide_number,
                    answer_contract=answer_contract,
                    **({"plan": plan} if plan else {}),
                )
                if plan:
                    audit.update(structured.get("_retrieval_audit", {}))
                    audit.setdefault("template", "temporal" if info["time"] is not None else
                                     "focus" if answer_contract.get("lecture_focus") else
                                     "mark" if structured.get("_mark_lookup") else "content")
                    audit["retrieved_ids"] = [it.linked_node_id or it.uid for it in selected_items]
                    if audit["template"] == "slide_visits":
                        numbers = tuple(audit["resolved_slides"])
                if axis and (graph_context.strip() or not (structured.get('_utterance_scope') or structured.get('_mark_lookup'))):
                    position_pair = lookup_pair(session, stem, axis, selected_items,
                        list(numbers) or ([req.current_slide_number] if req.current_slide_number is not None else []),
                        requested_time_seconds(question))
                if not graph_context.strip() and not position_pair:
                    scope = structured.get('_utterance_scope') or {}
                    if scope.get('unresolved_quote'):
                        return _empty_query_response(f"요청 시각 전후 {scope['speech_radius_sec']}초 안에서 "
                                                     "인용한 말과 일치하는 발화를 하나로 특정할 수 없습니다.")
                    if structured.get('_mark_lookup'):
                        return _empty_query_response("요청한 범위에서 해당 종류와 대상에 맞는 표시 기록을 찾지 못했습니다. "
                                                     "화면에 표시가 없었다는 뜻은 아닙니다.")
                    return _empty_query_response()
                if position_pair:
                    ids = {row["annotation_id"] for row in position_pair}
                    structured["annotations"] = list(position_pair) + [
                        r for r in structured.get("annotations", []) if r.get("annotation_id") not in ids]
                    selected_items = _structured_to_items({"annotations": position_pair}) + [
                        i for i in selected_items if i.linked_node_id not in ids]
                timestamps = _timestamps_from_content(structured)
                graph = _graph_from_content_structured(structured)
                if (not structured.get('_utterance_scope')
                        and (not requested_marks or {'circle', 'underline', 'arrow'}.intersection(requested_marks))):
                    anchors = {it.linked_node_id for it in selected_items if it.linked_node_id and
                               it.linked_node_id.startswith(('segment/', 'annotation/'))}
                    if anchors:
                        rows = session.run(SCREEN_QUERY, stem=stem, ids=sorted(anchors), slides=[
                            f'slide_{int(number):03d}' for number in numbers])
                        screen_refs = select_screen_evidence(rows, question, anchors,
                            at=requested_time_seconds(question), slide=None if numbers else req.current_slide_number,
                            mark_types=requested_marks)
            else:
                try:
                    iw, _ = infer_intents_json(question, _call_gemini_raw)
                    intent_hint = ", ".join(
                        f"{k}:{v:.2f}" for k, v in sorted(iw.items(), key=lambda x: -x[1]) if v >= 0.04
                    )
                except Exception:
                    intent_hint = ""
                try:
                    raw_rows, cypher_used = run_cypher_safe_structural(
                        session, question, stem, intent_hint=intent_hint
                    )
                except Exception:
                    return _empty_query_response()
                if not raw_rows:
                    return _empty_query_response()
                graph_context = _build_structural_context(question, raw_rows, cypher_used)
                allowed_ids = _collect_ids_from_raw_rows(raw_rows)
                timestamps = _timestamps_from_structural_rows(raw_rows)
                graph = _graph_from_structural_rows(raw_rows)
            review_lookup = reviewed.source_rows(session,stem, [it.linked_node_id for it in selected_items]
                if q_type=="content" else [r.get("segment_id") for r in raw_rows[:STRUCTURAL_PROMPT_ROWS]])
            slide_metrics = load_slides(session, stem)
            annotation_frames = load_annotation_frames(session, stem,
                [it.linked_node_id for it in selected_items] + [r.get('annotation_id') for r in raw_rows]
                + [k for ref in screen_refs for k in ref['annotation_ids']])
    finally:
        driver.close()

    retrieved_chunks: list[RetrievedChunk] = []
    supporting_chunks: list[RetrievedChunk] = []
    mark_lookup = structured.get('_mark_lookup') if q_type == "content" else None
    source_items = selected_items if mark_lookup else _source_items_for_question(question, selected_items)
    prompt_contexts: list[str] = []
    if q_type == "content" and (position_pair or source_items != selected_items):
        graph_context = build_sectioned_context(
            question,
            intent_weights_for_context,
            source_items,
            max_chars=900,
        )
    if q_type == "content":
        prompt_contexts = build_prompt_contexts(
            intent_weights_for_context,
            source_items,
            max_chars=900,
            question=question,
        )
        if mark_lookup:
            prompt_contexts.append(mark_lookup['note'])
        if requested_time_seconds(question) is not None and structured.get("temporal_links"):
            prefix = ("기준 발화와 필기의 관측 관계(새 획의 시작과 진행은 match_method로 구분; 의미 일치 미검증): " if "_utterance_scope" in structured
                      else "필기와 발화 관계(의미 일치 미검증). new_during_speech는 발화 중 시작, "
                           "onset_order는 그 발화에서 시작이 확인된 획의 순서다. 단순 관측 시각이나 자료 번호는 획 순서가 아니다: ")
            prompt_contexts.append(prefix +
                                   json.dumps(structured["temporal_links"], ensure_ascii=False))
    timed_content = q_type == "content" and requested_time_seconds(question) is not None
    if q_type == "content":
        try:
            retrieved_chunks = _evidence_to_retrieved_chunks(stem, source_items)
            if not (timed_content or mark_lookup or position_pair):
                retrieved_chunks = _filter_location_question_chunks(question, source_items, retrieved_chunks)
                retrieved_chunks = _filter_visual_question_chunks(question, source_items, retrieved_chunks)
                retrieved_chunks = _filter_chunks_to_topic(question, retrieved_chunks)
        except Exception:
            retrieved_chunks = []
    else:
        retrieved_chunks = _structural_rows_to_retrieved_chunks(stem, raw_rows)
        try:
            lance_root = query_paths.index("lancedb") or default_lance_root()
            if lance_root.exists() and allowed_ids:
                df = lance_search(
                    stem=stem,
                    query=question,
                    lance_root=lance_root,
                    top_k=TOP_K,
                )
                if df is not None and len(df) > 0:
                    supporting_chunks = _select_lance_supporting_chunks(
                        _rows_to_chunks(df),
                        allowed_node_ids=allowed_ids,
                        max_items=4,
                    )
                    retrieved_chunks.extend(supporting_chunks)
        except Exception:
            supporting_chunks = []

    context = (
        graph_context
        if q_type == "content"
        else _build_hybrid_context_base(graph_context, supporting_chunks)
    )
    if q_type != "content":
        prompt_contexts = [context] if context.strip() else []
    context = _augment_answer_context_for_question(context, question)
    for ref in screen_refs:
        note = screen_prompt(ref)
        context += '\n' + note
        prompt_contexts.append(note)
    if position_pair:
        note = pair_context(position_pair, axis)
        context += "\n" + note
        prompt_contexts.append(note)
    utterance_scope = structured.get("_utterance_scope") if q_type == "content" else None
    if utterance_scope:
        if SCOPE_NOTE not in context:
            context += "\n" + SCOPE_NOTE
        prompt_contexts.append(SCOPE_NOTE)
    catalog = evidence_catalog(slide_metrics, items=source_items, annotation_frames=annotation_frames,
        question=question if q_type=="content" else None,
        chunks=retrieved_chunks if q_type!='content' else (), rows=raw_rows, screen_refs=screen_refs)
    # Keep search metrics in the UI, not as pseudo-evidence in the paired writer.
    metadata = "" if plan else metadata_context(catalog)
    if metadata:
        context += '\n' + metadata
        prompt_contexts.append(metadata)
    source_mode = 'default' if mark_lookup else _source_mode_for(question, source_items)
    raw_answer = None
    trace = {}
    if _is_visual_list_question(question) and not mark_lookup:
        answer = _visual_list_answer(source_items)
    else:
        try:
            paired_screen = next((r for r in screen_refs if r['paired_utterance']),None)
            answer_options = {'paired_screen': paired_screen} if paired_screen else {}
            if position_pair:
                answer_options['position_ids'] = tuple(r['annotation_id'] for r in position_pair)
            if answer_contract.get("lecture_focus"):
                note = focus_instruction(answer_contract["lecture_focus"])
                context += "\n" + note
                prompt_contexts.append(note)
            # Importance affects retrieval, not which sources the writer may read.
            # A missing rank cue must not erase the retrieved context.
            anchors=[]
            if q_type=="content":
                for it in source_items:
                    sid=it.linked_node_id
                    if sid not in review_lookup or utterance_scope and sid!=utterance_scope.get("segment_id"):
                        continue
                    a=dict(segment_id=sid,types=requested_marks,mark_ids=(mark_lookup or {}).get("ids",[]))
                    if utterance_scope:
                        a["permitted"]={r["source_frame_sha256"] for r in reviewed.valid_refs(it.row or {})}
                    elif timed_content:
                        sec=requested_time_seconds(question)
                        a.update(start=sec-30,end=sec+30)
                    anchors.append(a)
            else:
                anchors=[dict(segment_id=r["segment_id"]) for r in raw_rows[:STRUCTURAL_PROMPT_ROWS]
                         if r.get("segment_id") in review_lookup]
                for a in anchors:
                    row=review_lookup[a["segment_id"]]
                    spoken=row.get("segment_text") or ""
                    if spoken and spoken not in context:
                        note=f"[음성 구간] 출처 {a['segment_id']}\n{spoken}"
                        context+="\n"+note
                        prompt_contexts.append(note)
            context,trace,images=_deliver_reviewed(review_lookup,anchors,context,prompt_contexts,catalog,
                structured.get("_retrieval_audit") if q_type=="content" else None)
            answer_options.update(images)
            if plan:
                instruction = ("각 설명에 실제 사용한 출처 ID를 자료에 적힌 그대로 괄호에 넣는다. "
                               "시간 범위나 추정한 번호로 ID를 만들지 않는다. 질문의 전제가 근거와 다르면 "
                               "그 차이를 설명한다. 특정 사례나 장면을 묻는다면 같은 예시인지 맥락을 확인하라. "
                               "단어나 순서 표현만 같은 다른 예시를 근거로 연결하지 않는다.")
                if audit.get("slides_at_time"):
                    instruction += (" 요청 시각에 표시된 화면은 " + ", ".join(audit["slides_at_time"]) +
                                    "이다. 질문의 제목 표현은 약칭일 수 있다. 화면 내용과 발화를 대조하고 "
                                    "앞뒤 다른 화면을 그 시각의 화면으로 혼동하지 않는다.")
                elif info["title_hint"] and not audit.get("resolved_slides"):
                    instruction += (" 질문 속 제목과 일치하는 화면은 확인되지 않았다. "
                                    "그 화면을 보았다고 단정하지 말고, 동일한 사례임을 확인할 수 있는 범위만 답한다.")
                context += "\n" + instruction
                prompt_contexts.append(instruction)
                audit["writer_ids"] = [it.linked_node_id or it.uid
                                       for it in _prompt_ordered_items(intent_weights_for_context, source_items)]
                direct = audit.get("direct_speech", {})
                quotes = {r["id"]: r["quote"] for r in direct.get("matches", [])}
                for part in direct.get("parts", []):
                    sid = part["winner"]
                    part["delivered"] = (sid in audit["writer_ids"] and f"출처 {sid}" in context
                                         and f"직접 답변 원문: {quotes[sid]}" in context)
                    if not part["delivered"]:
                        part.setdefault("excluded", "writer_filter" if sid in audit["retrieved_ids"] else "retrieval_filter")
                audit["writer_context_sha256"] = paired.fingerprint(context)
                audit["frame_ids"] = sorted((images.get("source_images") or {}).keys())
            raw_answer = _call_gemini_answer(context, raw_question, req.conversation_history, resolved_question=question,
                                             **answer_options)
            answer = render_paired_answer(raw_answer, context) if paired_screen else raw_answer
            # Review only ordinary text answers. Image, rank and time-bound answers
            # require their existing specialized scope and validation.
            if (q_type == "content" and not (paired_screen or position_pair or timed_content or
                    images.get("source_images") or mark_lookup or answer_contract.get("choose_top_member")
                    or answer_contract.get("lecture_focus") or screen_refs or req.conversation_history)):
                check = {}
                if plan:
                    audit["coverage_review"] = check
                else:
                    catalog["coverage_review"] = check
                try:
                    passages = shown_sources(context, source_items, question)
                    def review_call(payload, guide):
                        return _call_llm_raw(payload, guide, max_tokens=2048, json_output=True)
                    answer = review_answer(question, answer, passages, review_call, check)
                    answer = check_uncited(question, answer, passages, review_call, check)
                except Exception as exc:
                    # A failed ancillary request must not erase a valid initial answer.
                    check.update(status="review_error", error=type(exc).__name__)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"LLM 답변 생성 실패: {e}") from e
        answer = _compact_answer(answer, question, retrieved_chunks, source_mode=source_mode)
    if _is_refusal_answer(answer) and not mark_lookup:
        retrieved_chunks = []
        timestamps = []
        graph = {"nodes": [], "edges": []}
    if mark_lookup:
        # Point the playback button at the observed mark, not the start of a nearby slide or speech.
        anchors = [c for c in retrieved_chunks if c.linked_node_id in mark_lookup['ids']]
        _, related_slides = temporal_citations(anchors, '')
    elif timed_content:
        retrieved_chunks, related_slides = temporal_citations(
            retrieved_chunks, answer, anchor=(utterance_scope or {}).get("segment_id"),
            direct={r["annotation_id"] for r in structured.get("temporal_links", [])})
    elif (
        q_type == "content"
        and source_mode == "default"
        and not _is_location_question(question)
        and not _is_lecture_overview_question(question)
        and not _is_core_content_question(question)
        and not _is_emphasis_overview_question(question)
    ):
        related_slides = _related_slides_from_evidence(source_items, [], max_items=4, filter_to_visual_slides=False)
        if not related_slides:
            related_slides = _related_slides_from_chunks_for_topic(question, retrieved_chunks, max_items=4)
        elif _is_comparison_question(question):
            focused = _related_slides_from_chunks_for_topic(question, retrieved_chunks, max_items=4)
            focused_slides = {int(r.get("slide_number")) for r in focused if r.get("slide_number") is not None}
            if focused_slides:
                related_slides = [r for r in related_slides if int(r.get("slide_number") or -1) in focused_slides] or focused
    else:
        related_slides = _related_slides_from_evidence(
            source_items,
            retrieved_chunks,
            max_items=6 if (_is_lecture_overview_question(question) or _is_core_content_question(question) or _is_emphasis_overview_question(question)) else (3 if _is_location_question(question) else 6),
            preserve_item_order=_is_visual_list_question(question),
            filter_to_visual_slides=not (
                _is_lecture_overview_question(question)
                or _is_core_content_question(question)
                or _is_emphasis_overview_question(question)
            ) and _is_visual_question(question),
            overview_rank=_is_lecture_overview_question(question) or _is_core_content_question(question) or _is_emphasis_overview_question(question),
        )
    if not (timed_content or mark_lookup or position_pair):
        related_slides = _filter_related_slides_to_answer(related_slides, answer, question)
        related_slides = _ensure_visual_asset_related_slides(related_slides, source_items, question)
        retrieved_chunks = _align_chunks_to_related_slides(retrieved_chunks, related_slides, question)
        related_slides = _prune_related_slides(related_slides, retrieved_chunks, question)
        related_slides = _ensure_visual_asset_related_slides(related_slides, source_items, question)
        retrieved_chunks = _align_chunks_to_related_slides(retrieved_chunks, related_slides, question)
        if q_type == "content":
            retrieved_chunks = _hydrate_chunk_segment_labels(stem, retrieved_chunks, structured)
    if (q_type == "content" and source_items and (source_items[0].row or {}).get('direct_answer_quote')
            and not _is_refusal_answer(answer)):
        # Topic/slide filters must not replace the verified lead with a slide-start timestamp.
        first = _evidence_to_retrieved_chunks(stem, source_items[:1])
        if first:
            lead = first[0]
            retrieved_chunks = first + [c for c in retrieved_chunks if c.linked_node_id != lead.linked_node_id]
            if lead.slide_number is not None and lead.start_sec is not None:
                related_slides = [dict(slide_number=lead.slide_number, start_sec=lead.start_sec,
                                       score=lead.score, label=f"슬라이드 {lead.slide_number}")] + [
                    r for r in related_slides if r.get('slide_number') != lead.slide_number]
    core_source_items = list(source_items)
    if q_type == "content" and source_mode in {"visual_location", "scene_location", "overview"}:
        seen_uids = {it.uid for it in core_source_items}
        for it in selected_items:
            if it.uid in seen_uids or it.kind not in {"graphrag_entity", "graphrag_relationship"}:
                continue
            core_source_items.append(it)
            seen_uids.add(it.uid)
            if len([x for x in core_source_items if x.kind in {"graphrag_entity", "graphrag_relationship"}]) >= 8:
                break
    core_graph = (
        {"nodes": [], "edges": []}
        if _is_refusal_answer(answer) and not mark_lookup
        else _build_core_graph(
            stem=stem,
            graph=graph,
            source_items=core_source_items if q_type == "content" else [],
            source_mode=source_mode,
            related_slides=related_slides,
            retrieved_chunks=retrieved_chunks,
        )
    )

    if plan:
        # Presentation filters must not replace the writer's actual sources with
        # neighbouring speech or drop an explicit citation in a partial answer.
        retrieved_chunks = _evidence_to_retrieved_chunks(stem, source_items)
    if _is_refusal_answer(answer) and not plan:
        screen_refs = []
    else:
        _review_chunks(stem,retrieved_chunks,trace)
    for ref in screen_refs:
        # Do not append an uncited observation to the model's answer or imply that it used it.
        ref['jointly_cited'] = jointly_cited(ref, answer)
        if ref['jointly_cited']:
            utterance = ref['paired_utterance']
            if not any(c.linked_node_id == utterance['id'] for c in retrieved_chunks):
                retrieved_chunks.append(RetrievedChunk(stem=stem, chunk_id=utterance['id'],
                    linked_node_id=utterance['id'], chunk_type='segment', text=utterance['text'],
                    start_sec=utterance['start'], end_sec=utterance['end'], slide_number=ref['slide_number']))
        arrow = ref['annotation_ids'][-1]
        if not any(c.linked_node_id == arrow for c in retrieved_chunks):
            retrieved_chunks.append(RetrievedChunk(stem=stem, chunk_id=arrow, linked_node_id=arrow,
                chunk_type='annotation', text=screen_context(ref), slide_number=ref['slide_number'],
                start_sec=ref['snapshot_sec']))
    return QueryResponse(
        answer=answer,
        screen_evidence=screen_refs,
        reviewed_evidence=trace,
        raw_answer=raw_answer,
        evidence_metadata=catalog,
        timestamps=(
            []
            if source_mode in {"visual_location", "scene_location", "overview"} or _is_visual_question(question)
            else (_chunks_to_timestamps(retrieved_chunks) or ([] if _is_location_question(question) else timestamps))
        ),
        graph=graph,
        core_graph=core_graph,
        retrieved_chunks=retrieved_chunks,
        prompt_contexts=prompt_contexts,
        related_slides=related_slides,
        source_mode=source_mode,
    )
