"""WER: transcribe each speech clip with Whisper large-v3 and score against the transcript with jiwer.

Depends on openai-whisper (Whisper large-v3 ASR) and jiwer (edit-distance WER).
"""
from __future__ import annotations

import re

# audio generators that condition on a fixed voice-reference line can speak that line before the
# target words. It is a conditioning artifact, not model output, so strip it before scoring content.
_REF_LEADIN = "please call stella"


def _norm(s):
    """Lowercase, drop punctuation, collapse whitespace: the surface jiwer compares on."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


def _edit_errors(jiwer, ref, hyp):
    """Substitutions + deletions + insertions. jiwer 4 removed compute_measures, so use
    process_words where it exists and fall back to compute_measures on older releases."""
    if hasattr(jiwer, "process_words"):
        out = jiwer.process_words(ref, hyp)
        return out.substitutions + out.deletions + out.insertions
    m = jiwer.compute_measures(truth=ref, hypothesis=hyp)
    return m["substitutions"] + m["deletions"] + m["insertions"]


def compute(items, clip_path, gold_path=None, model_name="large-v3"):
    """Per-clip WER over the speech stages that set score_wer=true.

    items:      the per-question dataset rows (list of dicts).
    clip_path:  clip_path(test_id, stage) -> wav path or None.
    gold_path:  unused (WER scores against the transcript, not a gold clip); accepted for a uniform
                metric signature.
    model_name: Whisper checkpoint name; large-v3 is what we report.

    Returns the aggregation contract shape:
        {"per_clip": {"<test_id>/s<stage>": [errors, ref_words]}, "agg": "ratio", "lower_better": True}.
    errors is the jiwer edit distance (substitutions + deletions + insertions) and ref_words the
    reference word count, so the scorer forms a corpus-level WER = sum(errors) / sum(ref_words). A
    clip with no decodable speech counts every reference word as an error, the honest score for
    babble. Clips with an empty transcript are skipped.
    """
    import whisper
    import jiwer

    # one clip per (test_id, stage); only stages flagged for WER, with a non-empty transcript
    clips = {}
    for r in items:
        if not r.get("score_wer"):
            continue
        key = (r["test_id"], r["stage"])
        if key in clips:
            continue
        ref = r.get("transcript") or ""
        if _norm(ref):
            clips[key] = ref

    model = whisper.load_model(model_name)
    per_clip = {}
    for (test_id, stage), ref in clips.items():
        path = clip_path(test_id, stage)
        if not path:
            continue
        transcription = model.transcribe(path, language="en", fp16=True)
        hyp = (transcription.get("text") or "").strip()

        ref_n = _norm(ref)
        hyp_n = _norm(hyp)
        if hyp_n.startswith(_REF_LEADIN):
            hyp_n = hyp_n[len(_REF_LEADIN):].strip()

        n_ref = len(ref_n.split())
        if not hyp_n:
            # no speech decoded: every reference word is an error
            per_clip[f"{test_id}/s{stage}"] = [n_ref, n_ref]
            continue
        errors = _edit_errors(jiwer, ref_n, hyp_n)
        per_clip[f"{test_id}/s{stage}"] = [int(errors), int(n_ref)]
    return {"per_clip": per_clip, "agg": "ratio", "lower_better": True}
