"""Configure the isolated VeriLEC capture implementation."""
import hashlib
import json
import os
from pathlib import Path


def configure(*, comparison=False):
    if comparison:
        # Do not inherit the unrelated local preview model in a comparison run.
        os.environ.setdefault("VLVERIFIER_VLM_PROVIDER", "openai")
        os.environ.setdefault("VLVERIFIER_OPENAI_MODEL", "gpt-6-luna")
        os.environ.setdefault("VLVERIFIER_OPENAI_BASE_URL", "https://api.openai.com/v1")
    for key, value in list(os.environ.items()):
        if key.startswith("GRAPHLEC_"):
            os.environ.setdefault("VLVERIFIER_" + key[len("GRAPHLEC_"):], value)
    os.environ.setdefault("VLVERIFIER_VLM_ENABLED", "1")
    os.environ.setdefault("VLVERIFIER_VLM_APPLY", "1")
    os.environ.setdefault("VLVERIFIER_VLM_PROVIDER", "openai")
    os.environ.setdefault("VLVERIFIER_OPENAI_BASE_URL", "https://api.openai.com/v1")
    os.environ.setdefault("VLVERIFIER_OPENAI_MODEL", "gpt-6-luna")
    if os.getenv("OPENAI_API_KEY"):
        os.environ.setdefault("VLVERIFIER_OPENAI_API_KEY", os.environ["OPENAI_API_KEY"])


def signature(input_path, args):
    configure(comparison=bool(getattr(args, "comparison_inputs", None)))
    source = Path(__file__).parent / "verilec_capture"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob("*.py"))}
    stat = Path(input_path).stat()
    settings = {k: v for k, v in os.environ.items() if k.startswith("VLVERIFIER_") and not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    data = {"source": hashes, "input": str(Path(input_path).resolve()), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "settings": settings,
            "decode": getattr(args, "slide_decode_backend", None),
            "workers": getattr(args, "slide_extract_workers", None)}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
