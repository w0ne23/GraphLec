"""Share only exact GraphRAG model requests, never graphs or retrieval results."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from .evidence_profiles import _file_hash


def _read(path):
    return json.loads(path.read_bytes())


def _entries(directory, model):
    result = {}
    if not directory.is_dir():
        return result
    for f in directory.iterdir():
        if not f.is_file() or not re.fullmatch(r"[a-f0-9]{64}_v4", f.name):
            continue
        response = _read(f)["result"]["response"]
        choice = response["choices"][0]
        if (response["model"] != model or choice["finish_reason"] != "stop"
                or not choice["message"]["content"].strip()):
            raise ValueError(f"Unusable GraphRAG response: {f}")
        result[f.name] = f
    return result


def _check(folder, info, model, prompts):
    from .main import _graph_prompt_hashes
    ws = folder/"graphrag"
    meta = _read(ws/"graphrag_index_metrics.json")
    if (meta.get("status") != "done" or meta.get("method") != "standard"
            or meta.get("prompt_sha256") != prompts or _graph_prompt_hashes(ws) != prompts
            or meta.get("model") != model or meta.get("stem") != info["stem"]
            or not (meta["corpus_sha256"] == info["concept_sha256"] ==
                    _file_hash(folder/"concept_input.txt") ==
                    _file_hash(ws/"input"/(info["stem"]+".txt")))):
        raise ValueError(f"Unverified extraction source: {ws}")


def seed(folder: Path, source: Path | None):
    """Seed the native cache in ascending level order. GraphRAG keys the full
    model request, including the actual chunk, not a page number or a title.
    A reference run restricts seeds to keys previously requested at this level.
    """
    from .main import _lecture_prompts
    bundle = _read(folder.parent/"manifest.json")
    level = folder.name
    order = ("L1","L2","L3","L4")
    profiles = bundle["profiles"]
    info = profiles[level]
    model = os.getenv("GRAPHLEC_GRAPHRAG_MODEL", "gpt-6-luna")
    prompts = {n:hashlib.sha256(v.encode()).hexdigest() for n,v in _lecture_prompts().items()}
    if (bundle.get("review_only") or not info["stem"].endswith("-"+level)
            or _file_hash(folder/(info["stem"]+"_fused.json")) != info["fused_sha256"]
            or _file_hash(folder/"concept_input.txt") != info["concept_sha256"]
            or profiles["L3"]["concept_sha256"] != profiles["L4"]["concept_sha256"]):
        raise ValueError("Incorrect or incomplete comparison bundle")
    inventory = {}
    expected = None
    for earlier in order[:order.index(level)]:
        path = folder.parent/earlier
        _check(path, profiles[earlier], model, prompts)
        receipt = _read(path/"paired-extraction.json")
        entries = _entries(path/"graphrag/cache/extract_graph", model)
        if not entries or receipt["responses"] != {k:_file_hash(p) for k,p in entries.items()}:
            raise ValueError("Earlier extraction responses changed")
        for k,p in entries.items():
            inventory.setdefault(k,p)
    if source:
        original = _read(source/"manifest.json")
        if original.get("review_only") or any(original[k] != bundle[k] for k in (
                "transcript_sha256","printed_sha256","visual_sha256","fusion_sha256")):
            raise ValueError("Different native source bundle")
        old_level = "L3" if level == "L4" else level
        previous = original["profiles"][old_level]
        if previous["concept_sha256"] != info["concept_sha256"]:
            raise ValueError("Extraction inputs changed")
        _check(source/old_level, previous, model, prompts)
        expected = _entries(source/old_level/"graphrag/cache/extract_graph", model)
        if not expected:
            raise ValueError("Empty reference request set")
        inventory = {k:inventory.get(k,p) for k,p in expected.items()}
    if level == "L4":
        # Independent execution, same L3 input. Only identical model prompts
        # can hit the native description-consolidation cache.
        path = folder.parent/"L3"/"graphrag/cache"
        inventory = _entries(path/"extract_graph",model)
        if expected is not None and set(expected)!=set(inventory):
            raise ValueError("L3 and L4 request keys differ")
        _seed_entries(folder/"graphrag/cache/summarize_descriptions",
                      _entries(path/"summarize_descriptions",model))
    ws = folder/"graphrag"
    if (ws/"output/entities.parquet").exists() and not (folder/"paired-seed.json").exists():
        raise ValueError("Independent comparison needs a fresh workspace")
    _seed_entries(ws/"cache/extract_graph", inventory)
    receipt = {"level":level, "model":model, "prompts":prompts,
               "restricted":expected is not None, "seeds":{
                   k:{"sha256":_file_hash(p),"source":str(p)} for k,p in inventory.items()}}
    (folder/"paired-seed.json").write_text(json.dumps(receipt,indent=2))


def _seed_entries(cache, source):
    cache.mkdir(parents=True, exist_ok=True)
    for key, path in source.items():
        dest = cache/key
        if dest.exists():
            if _file_hash(dest) != _file_hash(path):
                raise ValueError(f"Conflicting cached response for {key}")
        else:
            shutil.copyfile(path,dest)


def check(folder):
    receipt = _read(folder/"paired-seed.json")
    files = _entries(folder/"graphrag/cache/extract_graph",receipt["model"])
    hashes = {k:_file_hash(p) for k,p in files.items()}
    if (not hashes or any(hashes.get(k) != v["sha256"] for k,v in receipt["seeds"].items())
            or (receipt["restricted"] and set(hashes) != set(receipt["seeds"]))):
        raise ValueError("GraphRAG did not preserve the paired extraction requests")
    receipt["responses"] = hashes
    (folder/"paired-extraction.json").write_text(json.dumps(receipt,indent=2))
