"""Question-only execution plan for a paired, multi-process lecture comparison."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata

from .ink_position import comparison_axis
from . import query_paths
from .mark_lookup import mark_types
from .numbered_slide_retrieval import requested_slide_numbers
from .temporal_retrieval import requested_time_seconds

VERSION = "paired-v1"


def is_comparison_stem(stem: str) -> bool:
    """Comparison builders tag each index with its terminal level, even across revisions."""
    return re.fullmatch(r".+[-_]L[1-4]", stem, re.IGNORECASE) is not None


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def _once(group, key, build):
    """Lock only the identical input across concurrent levels and processes."""
    import fcntl
    default = Path(__file__).resolve().parents[1] / "outputs" / ".query-plans"
    root = (query_paths.lecture("plans") or Path(os.getenv("GRAPHLEC_PLAN_DIR") or default)) / VERSION / group
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / (key + ".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        value = build()
        with tempfile.NamedTemporaryFile(mode="w", dir=root, encoding="utf-8", delete=False) as tmp:
            try:
                json.dump(value, tmp, ensure_ascii=False, allow_nan=False)
                tmp.flush()
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return value


def question_facets(question):
    return [x.strip() for x in re.split(r'[?？;；]\s*', question) if len(x.strip()) >= 8][:3]


def _title_hint(question):
    # Do not strip a parenthesized part number or reinterpret it as a page.
    match = re.search(r'(.+?)\s*(?:슬라이드|slides?\b)', question, re.I)
    return match[1].strip().rstrip('\'"’”」') if match else ""


def get_plan(question, *, model, embedding, prompt, extract, infer, vectorize,
             current_slide=None, current_scene=None):
    key = fingerprint([VERSION, model, embedding, prompt, question, current_slide, current_scene])

    def create():
        contract = {}
        weights, hints = infer(contract)
        facets = question_facets(question)
        vectors = {}
        for value in dict.fromkeys([question] + (facets if len(facets) > 1 else [])):
            vector = [float(n) for n in vectorize(value)]
            if not any(vector) or not all(map(math.isfinite, vector)):
                raise ValueError("Invalid comparison query vector")
            vectors[value] = vector
        numbers = list(requested_slide_numbers(question))
        info = dict(version=VERSION, key=key, question=question, model=model, embedding=embedding,
                    current_slide=current_slide, current_scene=current_scene,
                    time=requested_time_seconds(question), numbers=numbers,
                    title_hint="" if numbers else _title_hint(question),
                    marks=sorted(mark_types(question)), axis=comparison_axis(question),
                    intent=weights, contract=contract, hints=hints, keywords=extract(question),
                    vector_hash=fingerprint(vectors))
        return dict(info=info, vectors=vectors, plan_id=fingerprint(info))

    # Replays must not silently regenerate a missing question plan or mutate the baseline.
    replay = os.getenv("GRAPHLEC_REPLAY_PLAN_DIR")
    if replay:
        path = Path(replay) / VERSION / "question" / (key + ".json")
        plan = json.loads(path.read_text(encoding="utf-8"))
    else:
        plan = _once("question", key, create)
    if (plan["info"]["key"] != key or plan["info"]["vector_hash"] != fingerprint(plan["vectors"])
            or plan["plan_id"] != fingerprint(plan["info"])
            or plan["info"]["question"] != question or question not in plan["vectors"]):
        raise ValueError("Invalid cached query plan")
    return plan


def stable_selector(plan, stem, call):
    """Freeze auxiliary reranking only for identical evidence in the same graph.

    Never reuse an answer, graph result or a different level's source choices.
    """
    if plan is None:
        return call

    def cached(contents, system):
        key = fingerprint([plan["plan_id"], stem, system, contents])

        def run():
            response = call(contents, system)
            if not response:
                raise ValueError("Empty evidence selection")
            return response
        return _once("selection", key, run)
    return cached


_TITLE_ROWS = """
MATCH (s:Slide {stem:$stem})
WHERE coalesce(s.title,'') <> '' AND NOT coalesce(s.is_synthetic,false)
      AND NOT coalesce(s.synthetic,false)
RETURN s.title AS title, s.slide_number AS number ORDER BY number, s.id
"""


def resolve_title(session, stem, hint):
    """Resolve only within this graph, retaining all visits of the longest exact title."""
    if not hint:
        return ()
    def normalize(text):
        return "".join(unicodedata.normalize("NFKC", text).casefold().split())
    phrase = normalize(hint)
    matches = []
    for row in session.run(_TITLE_ROWS, stem=stem):
        title = normalize(row["title"])
        if len(title) >= 2 and phrase.endswith(title) and row["number"] is not None:
            matches.append((len(title), int(row["number"])))
    longest = max((size for size, _ in matches), default=0)
    return tuple(dict.fromkeys(number for size, number in matches if size == longest))
