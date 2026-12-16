"""Build isolated comparison documents from raw modalities. Only L4 consumes Fusion."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def _segments(data):
    return [s for scene in data["scenes"] for ctx in scene["contexts"] for s in ctx["segments"]]


def _check_review_screens(metadata, scenes):
    withheld = metadata.get("withheld_print") or {}
    if withheld and os.getenv("GRAPHLEC_REVIEW_ONLY_CACHED_PRINT") != "1":
        raise ValueError("Review copy is not an evaluation input")
    observed = set()
    for sc in scenes:
        key = str(sc.get("representative_scene_number"))
        if key not in withheld and sc.get("text_source") != "withheld":
            continue
        if (not withheld.get(key) or metadata["base_sha256"].get(key) != withheld[key]
                or sc.get("text_source") != "withheld" or sc.get("base_ink") != "uncertain"
                or any(sc.get(k) for k in ("title", "t1", "slide_text", "t1_structure", "visual_assets",
                                            "slide_emphasis", "annotations_summary", "annotation_events",
                                            "has_teacher_annotation", "text_image_has_annot"))
                or any(seg.get("deictic_screen", {}).get("automatic_references")
                       for ctx in sc.get("contexts", []) for seg in ctx["segments"])):
            raise ValueError("Unverified screen content in review copy")
        observed.add(key)
    if observed != set(withheld):
        raise ValueError("Mismatched review screens")


def _validate(fused, raw):
    from .slide_textualizer import BASE_POLICY
    meta = fused.get("fusion_metadata", {})
    extraction = meta.get("slide_extraction") or {}
    if meta.get("transcript_source") != "raw":
        raise ValueError("Comparison requires --transcript-source raw")
    if extraction.get("source_policy") != BASE_POLICY or not extraction.get("prompt_sha256"):
        raise ValueError("Unverified slide source: run native slide_textualizer first")
    if meta.get("audio_scope") != "context_and_segment":
        raise ValueError("Missing segment-level acoustic measurements")
    speech = _segments(fused)
    def content(items):
        return [(s["start"], s["end"], s["text"].strip()) for s in items]
    if not speech or content(speech) != content(raw["segments"]):
        raise ValueError("Fused speech does not match raw ASR in text, order or timing")
    if any(s.get("segment_id") != f"segment/{i:04d}" or s.get("audio_scope") != "segment"
           or "audio" not in s.get("audio_emphasis", {}) for i, s in enumerate(speech)):
        raise ValueError("Missing or misaligned segment evidence")
    _check_review_screens(extraction, fused["scenes"])
    unsafe = [
        sc["scene_number"] for sc in fused["scenes"] if sc.get("text_source") not in ("video", "withheld") and (
            sc.get("text_source") != "base" or sc.get("base_ink") != "none"
            or str(sc["representative_scene_number"]) not in extraction.get("base_sha256", {})
        )
    ]
    if unsafe:
        raise ValueError(f"Missing or possibly marked slide bases: {unsafe}")
    if any(s.get("deictic_mentions") for s in speech) and any(
            sc.get("annotations_summary") for sc in fused["scenes"]):
        for key in ("contextual_deixis", "motion_meaning"):
            if (meta.get(key) or {}).get("status") not in ("completed", "no_candidates"):
                raise ValueError(f"Deictic validation not run: {key}")


def transcript_text(raw):
    if isinstance(raw, str):
        text = raw.strip()
    else:
        text = " ".join(seg["text"].strip() for seg in raw["segments"] if seg["text"].strip())
    if not text:
        raise ValueError("Missing raw transcript")
    return text


def baseline_input(level, raw, *, printed=None, visuals=None):
    """Build directly from source modalities, without loading a graph or Fusion."""
    if level not in ("L1", "L2", "L3"):
        raise ValueError(level)
    if (printed is not None) != (level != "L1") or (visuals is not None) != (level == "L3"):
        raise ValueError(f"Unexpected or missing source for {level}")
    doc = {"evidence_profile": level, "transcript": transcript_text(raw)}
    if level == "L1":
        return doc

    from .slide_textualizer import BASE_POLICY, PRINT_ONLY_PROMPT, T1_EXTRACTION_PROMPT
    from .fused_to_graphrag_text import _format_visual_assets
    pages = printed.get("pages")
    if (printed.get("source_policy") != BASE_POLICY
            or printed.get("prompt_sha256") != hashlib.sha256(PRINT_ONLY_PROMPT.encode()).hexdigest()
            or not isinstance(pages, dict) or not pages
            or set(pages) != set(printed.get("base_sha256") or {})
            or not all(isinstance(text, str) for text in pages.values())):
        raise ValueError("Expected separate native printed OCR")
    withheld = printed.get("withheld_print") or {}
    if withheld and (os.getenv("GRAPHLEC_REVIEW_ONLY_CACHED_PRINT") != "1"
                     or any(pages.get(k) != "" or not v or printed["base_sha256"].get(k) != v
                            for k, v in withheld.items())):
        raise ValueError("Review copy is not an evaluation input")
    doc["printed_text"] = list(pages.values())
    if level == "L2":
        return doc

    meta = visuals.get("metadata", {})
    if (meta.get("source_policy") != BASE_POLICY or meta.get("base_sha256") != printed["base_sha256"]
            or meta.get("prompt_sha256") != hashlib.sha256(T1_EXTRACTION_PROMPT.encode()).hexdigest()):
        raise ValueError("Visual and OCR sources differ")
    if (meta.get("withheld_print") or {}) != withheld:
        raise ValueError("Visual and OCR exclusions differ")
    _check_review_screens(meta, visuals["scenes"])
    diagrams = {}
    for scene in visuals["scenes"]:
        if scene.get("text_source") == "video":
            continue
        if scene.get("text_source") == "withheld":
            diagrams.setdefault(str(scene["representative_scene_number"]), "")
            continue
        if (scene.get("text_source") != "base" or scene.get("base_ink") != "none"
                or scene.get("text_image_has_annot")):
            raise ValueError("Missing or possibly marked slide bases")
        key = str(scene["representative_scene_number"])
        diagrams.setdefault(key, _format_visual_assets(scene))
    if list(diagrams) != list(pages):
        raise ValueError("Visual and OCR page order differs")
    doc["visual_text"] = list(diagrams.values())
    return doc


def comparison_inputs(fused, raw, *, printed, visuals):
    if (fused.get("fusion_metadata", {}).get("slide_extraction", {}).get("withheld_print")
            != printed.get("withheld_print")):
        raise ValueError("Fusion and OCR exclusions differ")
    yield "L1", baseline_input("L1", raw)
    yield "L2", baseline_input("L2", raw, printed=printed)
    yield "L3", baseline_input("L3", raw, printed=printed, visuals=visuals)
    _validate(fused, raw)
    yield "L4", dict(fused, evidence_profile="L4")


def _write_input(folder, stem, data):
    from .fused_to_graphrag_text import fused_to_graphrag_text

    folder.mkdir(parents=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode()
    corpus = fused_to_graphrag_text(data, stem=stem).encode()
    (folder / f"{stem}_fused.json").write_bytes(payload)
    (folder / "concept_input.txt").write_bytes(corpus)
    info = {"stem": stem, "fused_sha256": hashlib.sha256(payload).hexdigest(),
            "concept_sha256": hashlib.sha256(corpus).hexdigest(),
            "structure": data["evidence_profile"] == "L4"}
    if info["structure"]:
        from .lance_ingest import build_chunks_from_fused
        chunks = build_chunks_from_fused(data, stem, include_annotations=True)
        info["chunks"] = {kind: sum(c["chunk_type"] == kind for c in chunks)
                          for kind in ("segment", "slide", "annotation")}
    return info


def export_inputs(fused_path: Path, raw_path: Path, destination: Path, *,
                  printed_path: Path, visual_path: Path):
    """Publish a complete, new input set only after all checks pass."""
    if destination.exists():
        raise FileExistsError(destination)
    source = fused_path.read_bytes()
    raw = raw_path.read_bytes()
    printed = printed_path.read_bytes()
    visuals = visual_path.read_bytes()
    manifest = {"fusion_sha256": hashlib.sha256(source).hexdigest(),
                "transcript_sha256": hashlib.sha256(raw).hexdigest(),
                "printed_sha256": hashlib.sha256(printed).hexdigest(),
                "visual_sha256": hashlib.sha256(visuals).hexdigest(), "profiles": {}}
    if withheld := json.loads(printed).get("withheld_print"):
        manifest.update(review_only=True, withheld_print=withheld)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "inputs"
        for level, data in comparison_inputs(json.loads(source), json.loads(raw),
                                             printed=json.loads(printed), visuals=json.loads(visuals)):
            stem = fused_path.name.removesuffix("_fused.json") + "-" + level
            manifest["profiles"][level] = _write_input(staging / level, stem, data)
        profiles = manifest["profiles"]
        if profiles["L3"]["concept_sha256"] != profiles["L4"]["concept_sha256"]:
            raise ValueError("L3/L4 concept inputs differ")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(destination)
    return manifest


def _file_hash(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _concept_vectors_hash(workspace: Path) -> str:
    directory = workspace / "output/lancedb/entity_description.lance"
    files = [p for p in sorted(directory.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    if not any(p.parent.name == "data" and p.suffix == ".lance" for p in files):
        raise ValueError(f"{workspace}: missing GraphRAG concept vectors")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(bytes.fromhex(_file_hash(path)))
    return digest.hexdigest()


def _attach_common_graph(folder: Path, stem: str):
    """Only the unweighted L3 GraphRAG artifacts can cross into L4, never the reverse."""
    from .main import _graph_prompt_hashes, _lecture_prompts

    bundle = folder.parent
    profiles = json.loads((bundle / "manifest.json").read_bytes())["profiles"]
    digest = _file_hash(folder / "concept_input.txt")
    source_stem = stem.removesuffix("-L4") + "-L3"
    for level, name in (("L3", source_stem), ("L4", stem)):
        info = profiles[level]
        if (info["stem"] != name or info["concept_sha256"] != digest
                or _file_hash(bundle / level / "concept_input.txt") != digest
                or _file_hash(bundle / level / f"{name}_fused.json") != info["fused_sha256"]):
            raise ValueError(f"{stem}: different L3/L4 inputs")
    src = bundle / "L3" / "graphrag"
    dst = folder / "graphrag"
    metrics = "graphrag_index_metrics.json"
    if not (src / metrics).is_file():
        raise ValueError("Index the paired L3 before L4")
    meta = json.loads((src / metrics).read_bytes())
    expected = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in _lecture_prompts().items()}
    if (meta.get("status") != "done" or meta.get("stem") != source_stem
            or meta.get("corpus_sha256") != digest or meta.get("method") != "standard"
            or _file_hash(src / "input" / f"{source_stem}.txt") != digest
            or meta.get("prompt_sha256") != expected or _graph_prompt_hashes(src) != expected
            or not (src / "output/lancedb").is_dir()):
        raise ValueError(f"{stem}: unverified L3 graph or lecture prompts")
    files = ("entities", "relationships", "text_units", "documents", "communities", "community_reports")
    def hashes(root):
        return {n: _file_hash(root / "output" / f"{n}.parquet") for n in files}
    fingerprint = hashes(src)
    vectors = _concept_vectors_hash(src)
    if dst.exists():
        prior = json.loads((dst / metrics).read_bytes())
        if (prior.get("shared_from") != source_stem or prior.get("graph_sha256") != fingerprint
                or hashes(dst) != fingerprint or prior.get("entity_vectors_sha256", vectors) != vectors
                or _concept_vectors_hash(dst) != vectors):
            raise ValueError(f"{stem}: L4 does not use the paired L3 graph; use a fresh directory")
        return
    # Publish atomically. Never copy credentials, caches, or the L3 retrieval database.
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / "graph"
        (stage / "input").mkdir(parents=True)
        shutil.copyfile(folder / "concept_input.txt", stage / "input" / f"{stem}.txt")
        shutil.copyfile(src / "settings.yaml", stage / "settings.yaml")
        for name in ("prompts", "output"):
            shutil.copytree(src / name, stage / name)
        if hashes(stage) != fingerprint or _concept_vectors_hash(stage) != vectors:
            raise ValueError(f"{stem}: common graph changed while copying")
        meta.update(stem=stem, shared_from=source_stem, graph_sha256=fingerprint, entity_vectors_sha256=vectors,
                    workspace_dir=str(dst), input_path=str(dst / "input" / f"{stem}.txt"),
                    elapsed=0, elapsed_sec=0,
                    entities_parquet=str(dst / "output/entities.parquet"),
                    relationships_parquet=str(dst / "output/relationships.parquet"))
        (stage / metrics).write_text(json.dumps(meta, indent=2))
        stage.rename(dst)


def index_profile(folder: Path, *, paired=False, extraction_source=None):
    """Build independent baselines and add L4 structure to a verified L3 concept graph."""
    from argparse import Namespace
    from .main import build_graphrag_index, build_lance_index, generate_graph_triples
    from .fused_to_graphrag_text import comparison_document

    sources = list(folder.glob("*_fused.json"))
    if len(sources) != 1:
        raise ValueError("Expected one native profile in the input directory")
    data = json.loads(sources[0].read_bytes())
    stem = sources[0].name.removesuffix("_fused.json")
    if (not stem.endswith("-" + data["evidence_profile"])
            or comparison_document(data)[0].encode() != (folder / "concept_input.txt").read_bytes()):
        raise ValueError(f"{stem}: comparison input mismatch")
    run = Namespace(input=stem + ".txt", slides=folder, force=False, lance_root=folder / "lancedb")
    if paired:
        from . import paired_extraction
        paired_extraction.seed(folder, extraction_source)
        run.paired_extraction = True
    elif data["evidence_profile"] == "L4":
        _attach_common_graph(folder, stem)
    generate_graph_triples(run, folder, folder)
    build_graphrag_index(run, folder)
    if paired:
        paired_extraction.check(folder)
    return build_lance_index(run, folder, folder)["chunk_counts"]


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build one independent GraphLec text baseline")
    parser.add_argument("--level", choices=("L1", "L2", "L3"))
    parser.add_argument("--raw", type=Path, help="Native raw ASR JSON or plain UTF-8 text")
    parser.add_argument("--printed", type=Path, help="Native print-only OCR")
    parser.add_argument("--visuals", type=Path, help="Native slide_textualizer result")
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--paired-extraction", action="store_true",
                        help="Build L1 to L4 independently, holding identical extraction calls fixed")
    parser.add_argument("--extraction-source", type=Path, help="Prior native bundle with the same original inputs")
    parser.add_argument("--index", action="store_true",
                        help="Run native GraphRAG and LanceDB in the new directory (model charges apply)")
    args = parser.parse_args()
    if (args.extraction_source and not args.paired_extraction) or (
            args.paired_extraction and (not args.index or any((args.raw,args.level,args.printed,args.visuals)))):
        parser.error("Use --paired-extraction with --index on an exported bundle")
    if args.index and not any((args.raw, args.level, args.printed, args.visuals)):
        print(json.dumps(index_profile(args.output, paired=args.paired_extraction,
                                       extraction_source=args.extraction_source)))
        return
    if not args.raw or not args.level:
        parser.error("Specify --level and --raw, or use --index alone for an exported profile")
    if bool(args.printed) != (args.level != "L1") or bool(args.visuals) != (args.level == "L3"):
        parser.error("L1: raw only; L2: raw + printed; L3: raw + printed + visuals")
    raw = args.raw.read_text(encoding="utf-8")
    doc = baseline_input(args.level, raw if args.raw.suffix.lower() == ".txt" else json.loads(raw),
                         printed=json.loads(args.printed.read_bytes()) if args.printed else None,
                         visuals=json.loads(args.visuals.read_bytes()) if args.visuals else None)
    stem = args.raw.stem.removesuffix("_transcript_raw") + "-" + args.level
    info = _write_input(args.output, stem, doc)
    if args.index:
        info["chunks"] = index_profile(args.output)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
