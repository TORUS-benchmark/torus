"""CM (correct modality): CLAP forced-choice label vs the clip's audio_type, 1 or 0 per clip.

Depends on CLAP (laion/clap-htsat-unfused via transformers) for zero-shot audio-text matching.
"""
from __future__ import annotations

import numpy as np

CLAP_ID = "laion/clap-htsat-unfused"
SR_CLAP = 48000
TEMPERATURE = 0.07

# Several text prompts per class, averaged: a single prompt is a lottery on CLAP phrasing.
# "noise" is a distractor class (static / broken signal); a clip tagged noise is wrong modality.
MODALITY = {
    "speech": ["a person speaking", "speech", "a voice talking", "someone saying words"],
    "music":  ["music", "a musical instrument playing", "a song", "a melody"],
    "sound":  ["an environmental sound", "an everyday sound effect", "a natural sound",
               "an object making a noise"],
    "noise":  ["static noise", "white noise", "meaningless hiss", "a broken distorted signal"],
}


def _softmax(x, t=TEMPERATURE):
    z = np.asarray(x) / t
    e = np.exp(z - z.max())
    return e / e.sum()


def compute(items, clip_path, gold_path=None):
    """Per-clip correct-modality (1/0) over every generated stage.

    items:     the per-question dataset rows (list of dicts).
    clip_path: clip_path(test_id, stage) -> wav path or None.
    gold_path: unused (CM is no-reference); accepted for a uniform metric signature.

    Returns the aggregation contract shape:
        {"per_clip": {"<test_id>/s<stage>": 1.0|0.0}, "agg": "mean", "lower_better": False}.
    The clip is forced-choice tagged over {speech, music, sound, noise}; the value is 1.0 when the
    top label equals the clip's audio_type, else 0.0. The scorer means over all per-clip values
    (percent correct modality). audio_type is read from the dataset rows, never shown to a model.
    """
    import torch
    import librosa
    from transformers import ClapModel, ClapProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained(CLAP_ID).to(dev).eval()
    proc = ClapProcessor.from_pretrained(CLAP_ID)

    def _text_embed(prompts):
        inp = proc(text=list(prompts), return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            e = model.get_text_features(**inp)
        e = getattr(e, "pooler_output", e)
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    def _audio_embed(path):
        y = librosa.load(path, sr=SR_CLAP, mono=True)[0].astype(np.float32)
        inp = proc(audio=[y], sampling_rate=SR_CLAP, return_tensors="pt").to(dev)
        with torch.no_grad():
            e = model.get_audio_features(**inp)
        e = getattr(e, "pooler_output", e)
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()[0]

    # one text-embed pass covers every clip; cache the per-class prompt spans
    labels = list(MODALITY)
    prompts, spans = [], []
    for k in labels:
        spans.append((len(prompts), len(prompts) + len(MODALITY[k])))
        prompts += MODALITY[k]
    text_emb = _text_embed(prompts)

    # one clip per (test_id, stage); audio_type is a test-level field so any row carries it
    clips = {}
    for r in items:
        key = (r["test_id"], r["stage"])
        clips.setdefault(key, r["audio_type"])

    per_clip = {}
    for (test_id, stage), expected in clips.items():
        path = clip_path(test_id, stage)
        if not path:
            continue
        audio_emb = _audio_embed(path)
        sims = text_emb @ audio_emb
        per = np.array([sims[a:b].mean() for a, b in spans])
        probs = _softmax(per)
        predicted = labels[int(np.argmax(probs))]
        per_clip[f"{test_id}/s{stage}"] = 1.0 if predicted == expected else 0.0
    return {"per_clip": per_clip, "agg": "mean", "lower_better": False}
