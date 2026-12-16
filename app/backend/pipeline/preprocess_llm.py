"""Shared OpenAI call for preprocessing classification and grouping."""
import os

from .config import get_openai_client


def call_preprocess_llm(prompt: str, *, stage: str, json_output: bool = True) -> str:
    client = get_openai_client()
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is required for preprocessing")
    model = os.getenv("GRAPHLEC_PREPROCESS_MODEL", "gpt-6-luna")
    kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}],
              "max_completion_tokens": 4096}
    if json_output:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    text = (response.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError(f"Empty preprocessing model response: {stage}")
    try:
        from .cost_report import record_model_call
        record_model_call(stage=stage, provider="openai", model=model, response=response,
                          prompt_chars=len(prompt))
    except Exception:
        pass
    return text
