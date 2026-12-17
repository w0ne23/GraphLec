"""Search an existing GraphRAG entity index, then read evidence from the requested graph."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import lancedb
import numpy as np

from . import query_paths
from .neo4j_content_queries import vector_entity_rows


def _legacy_shared_index(session, folder, installed, model):
    """Older paired imports share L3's entity space without a workspace symlink."""
    stem = installed["stem"]
    source = folder.parent / "L3"
    if (session is None or folder.name != "L4" or not stem.endswith("-L4")
            or installed.get("verified_live") or installed.get("input_sha256")
            or not (source / "installed.json").is_file()):
        return None
    base_stem = stem[:-1] + "3"
    base = json.loads((source / "installed.json").read_bytes())
    if base.get("stem") != base_stem or base.get("verified_live"):
        return None
    expected = installed.get("concept_layer", {}).get("entities")
    if not expected or expected != base.get("concept_layer", {}).get("entities"):
        return None
    # Same counts alone are not sufficient. Check every binding and description.
    def entities(graph):
        return {r["id"]: (r["aliases"], r["title"], r["description"]) for r in session.run("""
            MATCH (ge:GraphRAGEntity {stem:$stem})
            RETURN ge.id AS id, ge.graphrag_ids AS aliases,
                   ge.title AS title, ge.description AS description
        """, stem=graph)}

    current = entities(stem)
    if len(current) != expected or current != entities(base_stem):
        return None
    return _index(base_stem, source / "lancedb", model)


def _index(stem: str, lance_root: Path, model: str, *, session=None) -> Path | None:
    folder = lance_root.parent
    corpus = folder / "concept_input.txt"
    if corpus.is_file():
        workspace = folder / "graphrag"
        metrics = json.loads((workspace / "graphrag_index_metrics.json").read_bytes())
        digest = hashlib.sha256(corpus.read_bytes()).hexdigest()
        if (metrics.get("status") != "done" or metrics.get("stem") != stem
                or metrics.get("embedding_model") != model or metrics.get("corpus_sha256") != digest):
            raise ValueError("Native concept index does not match the graph, model or input")
        path = workspace / "output/lancedb"
        if not (path / "entity_description.lance").is_dir():
            raise ValueError("Missing native concept vectors")
        return path

    # Older comparison imports have a separate installation manifest.
    manifest = folder / "installed.json"
    if manifest.is_file():
        installed = json.loads(manifest.read_bytes())
        if installed["stem"] != stem:
            raise ValueError("Concept index belongs to a different graph")
        workspace = folder / "graphrag_concepts"
        verified = workspace / "verified.json"
        if verified.is_file():
            source = json.loads(verified.read_bytes())
            models = source.get("recipe", {}).get("models", [])
            if models and model not in models:
                raise ValueError("GraphRAG entity embedding model mismatch")
            if installed.get("input_sha256") and installed["input_sha256"] != source.get("corpus_sha256"):
                raise ValueError("GraphRAG entity corpus mismatch")
        path = workspace / "output/lancedb"
        if (path / "entity_description.lance").is_dir():
            return path
        if installed.get("verified_live") and installed.get("concept_layer", {}).get("entities"):
            raise ValueError("Missing entity vectors for an installed comparison graph")
        shared = _legacy_shared_index(session, folder, installed, model)
        if shared:
            return shared

    # Other deployments can mount several per-stem GraphRAG workspaces.
    root = query_paths.index("graphrag") or os.getenv("GRAPHLEC_GRAPHRAG_ROOT")
    if root and stem and stem not in {".", ".."} and Path(stem).name == stem:
        path = Path(root) / stem / "output/lancedb"
        if (path / "entity_description.lance").is_dir():
            return path
    return None


def search(session, stem, lance_root, vector, *, model, limit, min_cosine):
    """Return unique canonical entities in cosine order, not raw parquet descriptions."""
    if limit <= 0:
        return [], {"status": "disabled"}
    path = _index(stem, lance_root, model, session=session)
    if path is None:
        return [], {"status": "no_index"}
    table = lancedb.connect(str(path)).open_table("entity_description")
    query = np.asarray(vector, dtype=np.float32)
    if (query.shape != (table.schema.field("vector").type.list_size,)
            or not np.isfinite(query).all() or not query.any()):
        raise ValueError("Invalid query vector for GraphRAG entities")

    # A prebuilt IVF index can return squared L2 even when cosine is requested.
    # Use exact cosine on the lecture-local table and overfetch for merged IDs.
    hits = (table.search(query).bypass_vector_index().distance_type("cosine")
            .select(["id"]).limit(3 * limit).to_list())
    scores = {}
    for hit in hits:
        similarity = 1.0 - float(hit["_distance"])
        if hit["id"] and np.isfinite(similarity) and similarity >= min_cosine:
            scores[hit["id"]] = max(similarity, scores.get(hit["id"], -1.0))
    rows = vector_entity_rows(session, stem, list(scores))
    selected = {}
    for raw in sorted(rows, key=lambda key: (-scores[key], key)):
        row = rows[raw]
        node = row["graphrag_entity_id"]
        if node not in selected:
            selected[node] = dict(row, vector_cosine=scores[raw], vector_source_id=raw)
        if len(selected) >= limit:
            break
    audit = {
        "status": "searched",
        "model": model,
        "min_cosine": min_cosine,
        "limit": limit,
        "unmapped_ids": sorted(scores.keys() - rows.keys()),
        "hits": [{"id": node, "raw_id": row["vector_source_id"], "title": row["graphrag_title"],
                  "cosine": row["vector_cosine"]} for node, row in selected.items()],
    }
    return list(selected.values()), audit
