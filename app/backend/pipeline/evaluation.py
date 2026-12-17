"""GraphLec evaluation: isolated builds and request-scoped query inputs."""
import argparse
import asyncio
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

LEVELS = ("L1", "L2", "L3", "L4")
STAGES = {
    "preprocess_extract_media": "영상·음성 추출",
    "preprocess_textualize_transcribe": "슬라이드 분석·전사",
    "preprocess_enrich_audio_annotation": "필기·강조 분석",
    "graph_classify_scene": "장면 분류",
    "graph_fusion": "발화·화면 연결",
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, ensure_ascii=False, allow_nan=False)
    Path(tmp.name).replace(path)


def configure():
    model = os.getenv("GRAPHLEC_EVALUATION_MODEL", "gpt-6-luna")
    embedding = "text-embedding-3-large"
    os.environ.update(
        GRAPHLEC_EVALUATION_MODE="1", GRAPHLEC_GESTURE_DEIXIS="1",
        GRAPHLEC_MOTION_MEANING="annotation", GRAPHLEC_PREPROCESS_MODEL=model,
        ANNOTATION_VLM_MODEL=model, GRAPHLEC_SLIDE_TEXTUALIZER_PROVIDER="openai",
        GRAPHLEC_SLIDE_TEXTUALIZER_MODEL=model,
        GRAPHLEC_GRAPH_EXTRACTION_MODEL=model, GRAPHLEC_GRAPHRAG_MODEL=model,
        VLVERIFIER_VLM_PROVIDER="openai", VLVERIFIER_OPENAI_MODEL=model,
        QUERY_SERVICE_LLM_PROVIDER="openai", QUERY_SERVICE_OPENAI_MODEL=model,
        GRAPHLEC_EMBEDDING_PROVIDER="openai", OPENAI_EMBEDDING_MODEL=embedding,
        GRAPHLEC_GRAPHRAG_EMBEDDING_MODEL=embedding, GRAPHLEC_LANCE_MODE="context",
        TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
    )
    os.environ.setdefault("GRAPHLEC_TRANSCRIPT_LANGUAGE", "ko")
    os.environ.setdefault("GRAPHLEC_ANNOT_WORKERS", "4")
    os.environ.setdefault("GRAPHLEC_GRAPHRAG_CONCURRENT_REQUESTS", "12")
    for name in ("GRAPHLEC_REPLAY_PLAN_DIR", "GRAPHLEC_L4_CONTEXT_ROOT",
                 "GRAPHLEC_REVIEW_ONLY_CACHED_PRINT", "GRAPHLEC_REVIEWED_FRAME_ROOT"):
        os.environ.pop(name, None)


def driver():
    from neo4j import GraphDatabase
    return GraphDatabase.driver(os.environ["NEO4J_URI"],
                                auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))


def prepare(root, report):
    from . import main
    args = main.get_parser().parse_args([
        "--job-type", "direct_upload", "--input", str(root / (root.name + ".mp4")),
        "--slides", str(root / "slides"), "--output", str(root / "native"),
        "--transcript-source", "raw", "--comparison-inputs", str(root / "levels"),
        "--skip-graph-triples", "--skip-lance-index", "--skip-graphrag-index",
        "--skip-metadata", "--skip-analyzer", "--skip-neo4j", "--skip-recommender-index",
    ])

    def notify(stage, status):
        if stage in STAGES and status == "run":
            report(STAGES[stage])

    main.run_pipeline(args, progress_callback=notify)


def profiles_for(root):
    payload = (root / "levels/manifest.json").read_bytes()
    manifest = json.loads(payload)
    profiles = manifest["profiles"]
    if (set(profiles) != set(LEVELS)
            or profiles["L3"]["concept_sha256"] != profiles["L4"]["concept_sha256"]):
        raise ValueError("Incomplete comparison inputs")
    # Imported indexes retain their original Neo4j and LanceDB keys. Bind the
    # public id to the exact manifest instead of rewriting evidence ids.
    job = read(root / "job.json") if (root / "job.json").is_file() else {}
    prefix = root.name
    restricted = bool(manifest.get("review_only") or manifest.get("withheld_print"))
    if "import_sha256" in job:
        digest = hashlib.sha256(payload).hexdigest()
        prefix = profiles["L1"]["stem"].removesuffix("-L1")
        if (job["import_sha256"] != digest or job["id"] != root.name
                or root.name != "ev-" + digest[:32]
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", prefix)
                or prefix.startswith("ev-") or job.get("review_only") is not restricted):
            raise ValueError("Wrong imported comparison bundle")
        if restricted and (not manifest.get("review_only") or not manifest.get("withheld_print")
                           or not job["title"].startswith("[검토용")):
            raise ValueError("Review copies must be labelled separately")
    elif restricted or job.get("review_only"):
        raise ValueError("Incomplete comparison inputs")
    for lv, profile in profiles.items():
        if profile["stem"] != f"{prefix}-{lv}" or profile["structure"] != (lv == "L4"):
            raise ValueError("Mismatched lecture or level")
    return profiles


def verify(session, profile):
    stem = profile["stem"]
    row = session.run("""
        MATCH (n {stem:$stem})
        WITH count(CASE WHEN n:GraphRAGEntity THEN 1 END) AS entities,
             count(CASE WHEN n:GraphRAGTextUnit THEN 1 END) AS units,
             count(CASE WHEN NOT n:ConceptGraph THEN 1 END) AS structural,
             count(CASE WHEN (n:GraphRAGEntity OR n:GraphRAGTextUnit)
                AND n.corpus_sha256=$digest AND n.evidence_profile=$level THEN 1 END) AS matched
        RETURN entities, units, structural, matched,
            EXISTS { MATCH (:Segment {stem:$stem})<-[:HAS_SEGMENT]-(:Context {stem:$stem})
                <-[:HAS_CONTEXT]-(:Scene {stem:$stem})-[:USES_SLIDE]->(:Slide {stem:$stem}) } AS linked,
            EXISTS { MATCH (a {stem:$stem})-[]-(b) WHERE b.stem IS NULL OR b.stem <> $stem } AS mixed
    """, stem=stem, digest=profile["concept_sha256"], level=stem[-2:]).single()
    if (not row or not row["entities"] or not row["units"] or row["mixed"]
            or row["matched"] != row["entities"] + row["units"]
            or bool(row["structural"]) != profile["structure"] or row["linked"] != profile["structure"]):
        raise ValueError(f"Graph verification failed: {stem}")
    return {"concepts": row["entities"], "text_units": row["units"]}


def install(session, folder, profile):
    from .graphrag_emphasis import compute_graph_emphasis
    from .graphrag_neo4j_ingest import load_graphrag_layer_tx
    from .neo4j_ingest import ingest_parquet_to_neo4j
    stem = profile["stem"]
    fused = folder / f"{stem}_fused.json"
    if hashlib.sha256(fused.read_bytes()).hexdigest() != profile["fused_sha256"]:
        raise ValueError("Changed input")
    if profile["structure"]:
        ingest_parquet_to_neo4j(stem=stem, output_dir=folder)
    counts = session.execute_write(
        lambda tx: load_graphrag_layer_tx(tx, stem, folder / "graphrag/output", comparison=read(fused))
    )
    compute_graph_emphasis(session, stem, fused)
    result = verify(session, profile)
    if counts["entities"] != result["concepts"] or counts["text_units"] != result["text_units"]:
        raise ValueError("Imported node counts differ")
    return result


def verify_indexes(folder, profile):
    from .lance_ingest import verify_cached_index
    from .embedding_utils import default_embedding_model
    from query_service.concept_vectors import _index
    stem = profile["stem"]
    fused = folder / f"{stem}_fused.json"
    if hashlib.sha256(fused.read_bytes()).hexdigest() != profile["fused_sha256"]:
        raise ValueError("Changed evidence document")
    if hashlib.sha256((folder / "concept_input.txt").read_bytes()).hexdigest() != profile["concept_sha256"]:
        raise ValueError("Changed concept input")
    root = folder / "lancedb"
    model = default_embedding_model("openai")
    if not _index(stem, root, model):
        raise ValueError("Missing GraphRAG entity index")
    return verify_cached_index(
        stem=stem, fused_path=fused, parquet_path=folder / f"{stem}_chunks_lance.parquet",
        lance_root=root, embedding_provider="openai", embedding_model=model,
        embedding_dimensions=None, include_annotations=True)


def build(root):
    from .evidence_profiles import index_profile
    state = read(root / "job.json")
    checking = state["status"] == "checking" or "import_sha256" in state

    def report(stage):
        state.update(stage=stage, status="checking" if checking else "running")
        save(root / "job.json", state)

    with driver() as db, db.session() as session:
        report("DB 연결 확인")
        db.verify_connectivity()
        if not (root / (root.name + ".mp4")).is_file():
            raise FileNotFoundError("Missing original video")
        if not checking and not (root / "levels/manifest.json").is_file():
            report("전처리")
            prepare(root, report)
        profiles = profiles_for(root)
        for lv in LEVELS:
            folder = root / "levels" / lv
            profile = profiles[lv]
            if not checking:
                report(f"{lv} 그래프 생성·인덱싱")
                index_profile(folder, paired=True)
            report(f"{lv} DB 등록·검증")
            chunks = verify_indexes(folder, profile)
            exists = session.run("MATCH (:GraphRAGEntity {stem:$stem}) RETURN 1 LIMIT 1",
                                 stem=profile["stem"]).single()
            if exists and lv in state["levels"]:
                info = verify(session, profile)
            else:
                info = install(session, folder, profile)
            state["levels"][lv] = dict(info, indexed=sum(chunks.values()))
            save(root / "job.json", state)
    stage = "검토 전용" if state.get("review_only") else "비교 준비 완료"
    state.update(stage=stage, status="ready")
    save(root / "job.json", state)


def ask(root, lv, question):
    profile = profiles_for(root)[lv]
    from query_service import main, query_paths
    with driver() as db, db.session(default_access_mode="READ") as session:
        verify(session, profile)
    req = main.InternalQueryRequest(stem=profile["stem"], question=question)
    with query_paths.for_level(root / "levels" / lv):
        response = asyncio.run(main.internal_query(req)).model_dump(mode="json")
    if any(c.get("stem") not in (None, "", profile["stem"]) for c in response["retrieved_chunks"]):
        raise ValueError("Wrong lecture in query result")
    audit = response["evidence_metadata"]["search_audit"]
    if not audit.get("plan_id") or audit["plan"]["question"] != question:
        raise ValueError("Wrong comparison question")
    return dict(stem=profile["stem"], **{k: response.get(k) for k in (
        "answer", "retrieved_chunks", "evidence_metadata", "screen_evidence")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--ask", choices=LEVELS)
    args = parser.parse_args()
    configure()
    os.environ["GRAPHLEC_REVIEWED_FRAME_ROOT"] = str(args.root / "frames")
    if args.ask:
        with redirect_stdout(sys.stderr):
            result = ask(args.root, args.ask, sys.stdin.read())
        print(json.dumps(result, ensure_ascii=False))
    else:
        build(args.root)
