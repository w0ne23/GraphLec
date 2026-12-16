"""Time referring expressions without replacing the transcript or using a QA set."""

import hashlib
import os
from difflib import SequenceMatcher
from pathlib import Path

from .fusion import DEICTIC_PATTERNS


def word_times(video, dest, segments, *, language="ko", model_name="small"):
    """Local forced alignment with Whisper cross-attention and dynamic time warping."""
    import torch
    import whisper
    from whisper.timing import find_alignment
    from whisper.tokenizer import get_tokenizer

    with Path(video).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    # Reuse a staged checkpoint or Whisper's shared cache, not one copy per lecture.
    local = Path(dest) / "models"
    cache = os.getenv("GRAPHLEC_WHISPER_CACHE") or (
        str(local) if (local / (model_name + ".pt")).is_file() else None
    )
    model = whisper.load_model(model_name, device="cpu", download_root=cache)
    tokenizer = get_tokenizer(multilingual=True, language=language, task="transcribe")
    audio = whisper.load_audio(str(video))
    words = []

    # Attend over neighboring continuous speech for context, never force a word
    # in isolation to occupy the full silence on either side of an utterance.
    def align(batch):
        if not any(expressions(s["text"]) for s in batch):
            return
        start = max(0, batch[0]["start"] - 0.18)
        end = batch[-1]["end"] + 0.20
        tokens = tokenizer.encode("".join(" " + s["text"].strip() for s in batch))
        if end - start > 30 or len(tokens) + 8 >= model.dims.n_text_ctx:
            if len(batch) > 1:
                align(batch[: len(batch) // 2])
                align(batch[len(batch) // 2 :])
            return
        wave = audio[round(16000 * start) : round(16000 * end)]
        if len(wave) < 1600:
            return
        mel = whisper.log_mel_spectrogram(
            whisper.pad_or_trim(wave), n_mels=model.dims.n_mels
        )
        for entry in find_alignment(model, tokenizer, tokens, mel, len(wave) // 160):
            if entry.end > entry.start:
                words.append(
                    dict(
                        start=round(float(entry.start + start), 4),
                        end=round(float(entry.end + start), 4),
                        word=entry.word,
                    )
                )

    batch = []
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 4))
        for s in sorted(segments, key=lambda r: r["start"]):
            if batch and s["end"] - batch[0]["start"] > 23:
                align(batch)
                batch = []
            batch.append(s)
        align(batch)
    finally:
        torch.set_num_threads(threads)
    return dict(
        video_sha256=digest, model="whisper-" + model_name + "-local-dtw", words=words
    )


def expressions(text):
    return list(DEICTIC_PATTERNS.finditer(text))


def letters(text):
    return [(i, c.lower()) for i, c in enumerate(text) if c.isalnum()]


def locate(seg, words):
    """Map exact ASR character matches back to their enclosing word intervals.

    The text offsets, not the spelling of a demonstrative, identify its occurrence.
    Repeated words are never resolved by 'first matching word'.
    """
    text = seg["text"]
    lo, hi = seg["start"], seg["end"]
    source = letters(text)
    near = [w for w in words if lo - 1.2 < w["end"] and w["start"] < hi + 1.2]
    target = [(j, c) for j, w in enumerate(near) for _, c in letters(w["word"])]
    seq = SequenceMatcher(
        None,
        "".join(c for _, c in source),
        "".join(c for _, c in target),
        autojunk=False,
    )
    match = {
        source[a + k][0]: target[b + k][0]
        for a, b, n in seq.get_matching_blocks()
        for k in range(n)
    }
    found = []
    for i, m in enumerate(expressions(text)):
        item = dict(index=i, phrase=m.group(), span=[m.start(), m.end()])
        indices = [match.get(j) for j in range(m.start(), m.end()) if text[j].isalnum()]
        if indices and None not in indices and len(match) >= 0.55 * len(source):
            l, r = near[indices[0]]["start"], near[indices[-1]]["end"]
            if max(l, lo) < min(r, hi) and r - l <= max(1.8, 0.45 * len(indices)):
                item.update(
                    word_start=max(lo, l),
                    word_end=min(hi, r),
                    time_basis="aligned_asr_words",
                )
        found.append(item)
    return found
