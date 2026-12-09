"""KL: PaSST AudioSet-tag KL divergence of each clip vs the matching gold clip, per-pair.

Depends on PaSST (hear21passt) for the per-clip AudioSet-tag distribution; the KL(gold || model)
convention matches AudioCraft's kld_pq (audiocraft.metrics.kld.PasstKLDivergenceMetric).
"""
from __future__ import annotations

import numpy as np

SR = 32_000
MAX_FRAMES = 10 * SR
MIN_FRAMES = int(0.15 * SR)
EPS = 1e-6


def _kl(target_p, pred_p):
    """KL(target || pred) = sum target * log(target / pred), matching AudioCraft kld_pq."""
    return float((target_p * ((target_p + EPS).log() - (pred_p + EPS).log())).sum())


def compute(items, clip_path, gold_path=None):
    """Per-pair KL of each generated clip against its gold counterpart.

    items:     the per-question dataset rows (list of dicts).
    clip_path: clip_path(test_id, stage) -> model wav path or None.
    gold_path: gold_path(test_id, stage) -> gold reference wav path or None (required here).

    Returns the aggregation contract shape:
        {"per_clip": {"<test_id>/s<stage>": kl_float}, "agg": "mean", "lower_better": True}
    for every pair where both the model clip and the gold clip exist. The value is KL(gold || model)
    (lower = closer to the reference). The scorer means these per-pair KLs; keeping them per pair is
    what lets a test-level bootstrap run without re-embedding the clips.
    """
    import torch
    import soundfile as sf
    import librosa
    import contextlib
    import os
    from functools import partial

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        from hear21passt.base import get_basic_model
        model = get_basic_model(mode="logits").eval().to(dev)

    def _clip_probs(path):
        """Per-clip AudioSet-tag distribution: softmax logits per <=10s segment, mean over segments."""
        y, sr = sf.read(path)
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = y.astype(np.float32)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR).astype(np.float32)
        wav = torch.from_numpy(y)
        segs = [s for s in torch.split(wav, MAX_FRAMES) if s.numel() > MIN_FRAMES]
        if not segs:
            segs = [wav]                                    # very short clip: use it whole
        probs = []
        # PaSST needs torch.stft with return_complex=False
        old_stft = torch.stft
        torch.stft = partial(torch.stft, return_complex=False)
        try:
            with torch.no_grad():
                for s in segs:
                    logits = model(s[None].to(dev))
                    probs.append(torch.softmax(logits, dim=-1)[0])
        finally:
            torch.stft = old_stft
        return torch.stack(probs).mean(0).cpu()

    # one clip per (test_id, stage); the reference clip has the same test_id and stage
    clips = {}
    for r in items:
        key = (r["test_id"], r["stage"])
        clips.setdefault(key, r["test_id"])

    per_clip = {}
    for (test_id, stage), _ in clips.items():
        mp = clip_path(test_id, stage)
        gp = gold_path(test_id, stage) if gold_path else None
        if not mp or not gp:
            continue
        model_probs = _clip_probs(mp)
        gold_probs = _clip_probs(gp)
        per_clip[f"{test_id}/s{stage}"] = _kl(gold_probs, model_probs)
    return {"per_clip": per_clip, "agg": "mean", "lower_better": True}
