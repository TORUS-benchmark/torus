"""PQ: audiobox-aesthetics Production Quality (1-10) per generated clip.

Depends on audiobox-aesthetics (Meta's no-reference audio aesthetics model). PQ is the production
quality axis - the fidelity and cleanliness of the recording.
"""
from __future__ import annotations


def compute(items, clip_path, gold_path=None):
    """Per-clip Production Quality over every generated stage.

    items:     the per-question dataset rows (list of dicts).
    clip_path: clip_path(test_id, stage) -> wav path or None.
    gold_path: unused (PQ is no-reference); accepted for a uniform metric signature.

    Returns the aggregation contract shape:
        {"per_clip": {"<test_id>/s<stage>": pq_float}, "agg": "mean", "lower_better": False}.
    Each PQ is on the 1-10 scale; the scorer means over all per-clip values.
    """
    import soundfile as sf
    import torch
    from audiobox_aesthetics.infer import AesPredictor

    predictor = AesPredictor(checkpoint_pth=None)

    def _load_wav(path):
        # soundfile -> (channels, N) float32 tensor; avoids torchaudio.load (needs TorchCodec on 2.11+)
        a, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(a.T), sr

    # one clip per (test_id, stage)
    keys = []
    seen = set()
    for r in items:
        key = (r["test_id"], r["stage"])
        if key not in seen:
            seen.add(key)
            keys.append(key)

    per_clip = {}
    for test_id, stage in keys:
        path = clip_path(test_id, stage)
        if not path:
            continue
        wav, sr = _load_wav(path)
        result = predictor.forward([{"path": wav, "sample_rate": sr}])[0]
        per_clip[f"{test_id}/s{stage}"] = float(result["PQ"])
    return {"per_clip": per_clip, "agg": "mean", "lower_better": False}
