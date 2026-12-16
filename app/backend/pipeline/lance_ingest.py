"""
fused.json → 청크 생성 → 임베딩 → Parquet 백업 + LanceDB 적재.

단일 LanceDB 테이블 `chunks` 에 stem 컬럼으로 강의를 구분한다.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import lancedb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .embedding_utils import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_PROVIDER,
    default_embedding_model,
    embed_documents,
    embed_query,
    get_embedding_client,
    normalize_embedding_provider,
)
from .fused_to_graphrag_text import BASELINES, _format_visual_assets, comparison_document
from .utils import resolve_backend_root

CHUNKS_TABLE = "chunks"
BATCH_SIZE = 16


def safe_index_label(label: Optional[str]) -> Optional[str]:
    if not label:
        return None
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in label.strip().lower())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or None


def default_lance_root() -> Path:
    env = os.getenv("GRAPHLEC_LANCE_ROOT")
    if env:
        return Path(env).resolve()
    # 레포 루트 기준 (CWD와 무관)
    repo_root = resolve_backend_root()
    return (repo_root / "data" / "lancedb").resolve()


def build_chunks_from_fused(fused: Dict[str, Any], stem: str, *, include_annotations: bool = False) -> List[Dict[str, Any]]:
    """슬라이드 본문 + 세그먼트 전사를 검색용 청크로 만든다."""
    slides = fused.get("scenes") or []
    profile = fused.get("evidence_profile")
    if profile in BASELINES:
        comparison_document(fused)
        return []  # No synthetic evidence. Use GraphRAG's own document units after indexing.
    if profile:
        include_annotations = profile == "L4"
    chunks: List[Dict[str, Any]] = []
    seg_idx = 0
    from .annotation_graph_ids import annotation_ids
    from .ink_before_speech import precise_onset
    ids = annotation_ids(slides)

    for slide in slides:
        sid = slide.get("slide_id", "")
        scene_id = slide.get("scene_id") or f"scene/{int(slide.get('scene_number', 0) or 0):04d}"
        sn = slide.get("slide_number")
        title = (slide.get("title") or "").strip()
        stext = (slide.get("slide_text") or "").strip()
        structure = _format_visual_assets(slide)
        body_parts = [f"[{sid}] {title}".strip()]
        if stext:
            body_parts.append("슬라이드 원문:\n" + stext)
        if structure:
            body_parts.append("시각자료 설명:\n" + structure)
        body = "\n".join(part for part in body_parts if part).strip()
        if body:
            chunks.append(
                {
                    "chunk_id": f"{scene_id}_slide_body",
                    "stem": stem,
                    "chunk_type": "slide",
                    "text": body[:12000],
                    "slide_id": sid,
                    "scene_id": scene_id,
                    "slide_number": sn,
                    "start_sec": slide.get("start_sec"),
                    "end_sec": slide.get("end_sec"),
                    "linked_node_id": sid,
                }
            )

        for ctx in slide.get("contexts") or []:
            for seg in ctx.get("segments") or []:
                seg_id = seg.get("segment_id") or f"segment/{seg_idx:04d}"
                seg_idx += 1
                t = (seg.get("text") or "").strip()
                if not t:
                    continue
                chunks.append(
                    {
                        "chunk_id": seg_id,
                        "stem": stem,
                        "chunk_type": "segment",
                        "text": f"[{seg_id}] [{sid}] {t}"[:12000],
                        "slide_id": sid,
                        "scene_id": scene_id,
                        "slide_number": sn,
                        "start_sec": seg.get("start"),
                        "end_sec": seg.get("end"),
                        "linked_node_id": seg_id,
                    }
                )

        if include_annotations:
            for ann in slide.get("annotations_summary") or []:
                ann_id = next(ids)
                content = {key: ann.get(key) for key in
                           ("type", "target_content", "handwritten_content", "speech_interpretation")
                           if ann.get(key)}
                if not content:
                    continue
                bounds = precise_onset(ann)
                timestamp = bounds[1] if bounds else ann.get("timestamp_sec")
                chunks.append({"chunk_id": ann_id, "stem": stem, "chunk_type": "annotation",
                               "text": json.dumps(content, ensure_ascii=False),
                               "slide_id": sid, "scene_id": scene_id, "slide_number": sn,
                               "start_sec": timestamp, "end_sec": timestamp,
                               "linked_node_id": ann_id})

    return chunks


def _index_chunks(fused_path, stem, include_annotations):
    data = json.loads(fused_path.read_bytes())
    if data.get("evidence_profile") not in BASELINES:
        return build_chunks_from_fused(data, stem, include_annotations=include_annotations)
    return _document_chunks(fused_path, stem, data)


def _document_chunks(fused_path, stem, data):
    from .graphrag_neo4j_ingest import checked_document, find_graphrag_output_dir

    directory = find_graphrag_output_dir(stem, fused_path.parent)
    if directory is None:
        raise FileNotFoundError(f"{stem}: build the independent GraphRAG document index before LanceDB")
    corpus, _, _ = checked_document(stem, directory, data)
    units = pq.read_table(directory / "text_units.parquet", columns=["id", "text"])
    chunks = []
    for unit in units.to_pylist():
        text = (unit["text"] or "").strip().strip("\ufffd").strip()
        if not unit["id"] or not text or text not in corpus:
            raise ValueError(f"{stem}: GraphRAG text unit does not match the plain input")
        uid = f"graphrag/text_unit/{unit['id']}"
        chunks.append({"chunk_id": uid, "stem": stem, "chunk_type": "text_unit",
                       "linked_node_id": uid, "text": text})
    return chunks


def index_l4_document_vectors(*, fused_path: Path, stem: str, cache_path: Path,
                              target: Path, model: str, provider: str, dimensions: int) -> int:
    """Build an isolated text-unit index; use only identical, verified cached vectors."""
    data = json.loads(fused_path.read_bytes())
    if data.get("evidence_profile") != "L4" or not stem.endswith("-L4"):
        raise ValueError("Document supplement requires a native L4 profile")
    chunks = _document_chunks(fused_path, stem, data)
    cached = pq.read_table(cache_path)
    vectors = {}
    for row in cached.to_pylist():
        if (row["chunk_type"] != "text_unit" or row["embedding_provider"] != provider
                or row["embedding_model"] != model or row["embedding_dimensions"] != dimensions):
            raise ValueError("Incompatible text unit cache")
        vector = np.asarray(row["vector"], dtype=np.float32)
        if vector.shape != (dimensions,) or not np.isfinite(vector).all() or not vector.any():
            raise ValueError("Invalid text unit vector")
        vectors[(row["chunk_id"], row["text"])] = vector.tolist()
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("Expected exactly the L4 document units")
    for c in chunks:
        key = (c["chunk_id"], c["text"])
        if key not in vectors:
            raise ValueError("Text unit missing or content changed")
        c.update(vector=vectors.pop(key), embedding_provider=provider,
                 embedding_model=model, embedding_dimensions=dimensions)
    # Never replace the active scene/segment index, even on a mistaken target path.
    target.mkdir(parents=True, exist_ok=False)
    schema = cached.schema.set(cached.schema.get_field_index("vector"),
                               pa.field("vector", pa.list_(pa.float32(), dimensions)))
    table = pa.Table.from_pylist(chunks, schema=schema.remove_metadata())
    lancedb.connect(str(target)).create_table(CHUNKS_TABLE, data=table)
    return len(chunks)


def verify_cached_index(
    *, stem: str, fused_path: Path, parquet_path: Path, lance_root: Path,
    embedding_provider: str, embedding_model: Optional[str], embedding_dimensions: Optional[int],
    include_annotations: bool,
) -> dict[str, int]:
    """Do not accept an old speech-only backup or a missing live index as complete."""
    provider = normalize_embedding_provider(embedding_provider)
    model = embedding_model or default_embedding_model(provider)
    chunks = _index_chunks(fused_path, stem, include_annotations)
    fields = ["stem", "chunk_id", "chunk_type", "linked_node_id", "scene_id", "slide_id",
              "slide_number", "start_sec", "end_sec", "text"]
    columns = fields + ["embedding_provider", "embedding_model", "embedding_dimensions"]
    expected = Counter(tuple(c.get(k) for k in fields) for c in chunks)

    def check(rows, source):
        if (not expected or Counter(tuple(r[k] for k in fields) for r in rows) != expected
                or any(r["embedding_provider"] != provider or r["embedding_model"] != model
                       or (embedding_dimensions and r["embedding_dimensions"] != int(embedding_dimensions))
                       for r in rows)):
            raise RuntimeError(f"{stem}: {source} does not match the fused evidence or model. Rebuild G4.")

    check(pq.read_table(parquet_path, columns=columns).to_pylist(), "Parquet")
    if not lance_root.is_dir():
        raise RuntimeError(f"{stem}: missing LanceDB at {lance_root}. Rebuild G4.")
    table = lancedb.connect(str(lance_root)).open_table(CHUNKS_TABLE)
    predicate = "stem = '" + stem.replace("'", "''") + "'"
    rows = table.search().where(predicate).select(columns).limit(len(chunks) + 1).to_arrow()
    check(rows.to_pylist(), "LanceDB")
    return dict(Counter(c["chunk_type"] for c in chunks))


def ingest_stem_to_lance(
    *,
    stem: str,
    fused_path: Path,
    output_dir: Path,
    lance_root: Optional[Path] = None,
    embedding_provider: str = DEFAULT_EMBEDDING_PROVIDER,
    embedding_model: Optional[str] = None,
    embedding_dimensions: Optional[int] = None,
    index_label: Optional[str] = None,
    include_annotations: bool = True,
) -> Dict[str, Any]:
    """
    fused_path의 강의를 임베딩해 LanceDB에 넣는다.
    동일 stem의 청크만 교체한다.
    """
    embedding_provider = normalize_embedding_provider(embedding_provider)
    embedding_model = embedding_model or default_embedding_model(embedding_provider)
    label = safe_index_label(index_label)
    lance_root = lance_root or default_lance_root()
    lance_root.mkdir(parents=True, exist_ok=True)

    if not fused_path.exists():
        raise FileNotFoundError(f"fused 파일 없음: {fused_path}")

    chunks = _index_chunks(fused_path, stem, include_annotations)
    if not chunks:
        return {"ok": False, "reason": "no chunks", "count": 0}

    client = get_embedding_client(embedding_provider)
    texts = [c["text"] for c in chunks]
    vectors: List[List[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        vectors.extend(
            embed_documents(
                client,
                batch,
                model=embedding_model,
                provider=embedding_provider,
                dimensions=embedding_dimensions,
            )
        )

    if len(vectors) != len(chunks):
        raise ValueError(f"{stem}: {len(vectors)} embeddings for {len(chunks)} chunks")
    rows: List[Dict[str, Any]] = []
    for c, vec in zip(chunks, vectors):
        rows.append(
            {
                **c,
                "vector": vec,
                "embedding_provider": embedding_provider,
                "embedding_model": embedding_model,
                "embedding_dimensions": int(embedding_dimensions) if embedding_dimensions else len(vec),
            }
        )

    df = pd.DataFrame(rows)
    if chunks[0]["chunk_type"] == "text_unit":
        # Nullable columns maintain the shared Lance table schema, never a playback location.
        for col, dtype in (("slide_id", "string"), ("scene_id", "string"),
                           ("slide_number", "Int64"), ("start_sec", "Float64"), ("end_sec", "Float64")):
            df[col] = pd.Series(pd.NA, index=df.index, dtype=dtype)
    suffix = f"_{label}" if label else ""
    parquet_path = output_dir / f"{stem}_chunks_lance{suffix}.parquet"
    output_dir.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(lance_root))
    if CHUNKS_TABLE in db.table_names():
        table = db.open_table(CHUNKS_TABLE)
        # Lance requires the exact target column order and types for scoped replacement.
        incoming = pa.Table.from_pandas(df, schema=table.schema, preserve_index=False)
        stem_sql = stem.replace("'", "''")
        (table.merge_insert(["stem", "chunk_id"])
         .when_matched_update_all()
         .when_not_matched_insert_all()
         .when_not_matched_by_source_delete(f"stem = '{stem_sql}'")
         .execute(incoming))
    else:
        db.create_table(CHUNKS_TABLE, data=df)

    df.to_parquet(parquet_path, index=False)
    chunk_counts = dict(Counter(c["chunk_type"] for c in chunks))
    manifest_path: Optional[Path] = None
    if label:
        manifest_path = output_dir / f"{stem}_lance_{label}_manifest.json"
        manifest = {
            "stem": stem,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "provider": embedding_provider,
            "model": embedding_model,
            "dimensions": int(embedding_dimensions) if embedding_dimensions else (len(vectors[0]) if vectors else None),
            "index_label": label,
            "chunk_count": len(rows),
            "chunk_counts": chunk_counts,
            "fused_path": str(fused_path),
            "parquet_path": str(parquet_path),
            "lance_root": str(lance_root),
            "table": CHUNKS_TABLE,
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "stem": stem,
        "count": len(rows),
        "chunk_counts": chunk_counts,
        "parquet_path": str(parquet_path),
        "lance_root": str(lance_root),
        "table": CHUNKS_TABLE,
        "embedding_provider": embedding_provider,
        "embedding_model": embedding_model,
        "embedding_dimensions": int(embedding_dimensions) if embedding_dimensions else (len(vectors[0]) if vectors else None),
        "index_label": label,
        "manifest_path": str(manifest_path) if manifest_path else None,
    }


def lance_search(
    *,
    stem: str,
    query: str,
    lance_root: Optional[Path] = None,
    top_k: int = 8,
    embedding_provider: str = DEFAULT_EMBEDDING_PROVIDER,
    embedding_model: Optional[str] = None,
    embedding_dimensions: Optional[int] = None,
    query_vector: Optional[list[float]] = None,
) -> pd.DataFrame:
    """질의 벡터로 stem 범위 내 top-k 검색."""
    embedding_provider = normalize_embedding_provider(embedding_provider)
    embedding_model = embedding_model or default_embedding_model(embedding_provider)
    lance_root = lance_root or default_lance_root()
    if not lance_root.exists():
        raise FileNotFoundError(f"LanceDB 경로 없음: {lance_root}")

    db = lancedb.connect(str(lance_root))
    if CHUNKS_TABLE not in db.table_names():
        raise FileNotFoundError(f"LanceDB에 '{CHUNKS_TABLE}' 테이블이 없습니다. 먼저 파이프라인 Stage 7을 실행하세요.")

    supplied = query_vector is not None
    if not supplied:
        query_vector = embed_query(
            get_embedding_client(embedding_provider),
            query,
            model=embedding_model,
            provider=embedding_provider,
            dimensions=embedding_dimensions,
        )
    qv = np.asarray(query_vector, dtype=np.float32)
    table = db.open_table(CHUNKS_TABLE)
    if supplied and (qv.shape != (table.schema.field("vector").type.list_size,) or not np.isfinite(qv).all()):
        raise ValueError("Query embedding incompatible with this index")
    stem_sql = stem.replace("'", "''")
    results = (
        table.search(qv)
        .where(f"stem = '{stem_sql}'", prefilter=True)
        .limit(top_k)
        .to_pandas()
    )
    if not results.empty and (results["chunk_type"] == "text_unit").all():
        results = results.drop(columns=["slide_id", "scene_id", "slide_number", "start_sec", "end_sec"])
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="fused.json → Parquet + LanceDB 적재 (단일 강의)")
    p.add_argument("--stem", required=True, help="강의 stem (파일명과 동일)")
    p.add_argument("--output-dir", default="output", type=Path, help="분석 출력 디렉터리")
    p.add_argument("--slides-dir", default="output_slides", type=Path, help="슬라이드 디렉터리")
    p.add_argument("--lance-root", default=None, type=Path, help="LanceDB 루트 (기본: 레포 data/lancedb)")
    p.add_argument("--embedding-provider", choices=["gemini", "openai"], default=DEFAULT_EMBEDDING_PROVIDER)
    p.add_argument("--embedding-model", default=None, help="임베딩 모델 (기본: provider별 기본값)")
    p.add_argument("--embedding-dimensions", default=None, type=int, help="OpenAI 임베딩 차원 축소 옵션")
    p.add_argument("--index-label", default=None, help="별도 실험 인덱스 label. parquet/manifest suffix로 사용")
    args = p.parse_args()
    try:
        from .config import output_paths
    except ImportError:
        output_paths = None  # type: ignore

    if output_paths:
        paths = output_paths(args.stem, args.output_dir, args.slides_dir)
        fused = paths["fused"]
    else:
        fused = args.output_dir / f"{args.stem}_fused.json"

    lr = args.lance_root
    r = ingest_stem_to_lance(
        stem=args.stem,
        fused_path=fused,
        output_dir=args.output_dir,
        lance_root=lr,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        embedding_dimensions=args.embedding_dimensions,
        index_label=args.index_label,
    )
    print(r)
