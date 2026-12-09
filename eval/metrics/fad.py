"""FAD: VGGish Frechet audio distance of the generated set vs the gold set, set-level.

Depends on frechet-audio-distance (the Frechet-distance computation) and VGGish (the embedding).
FAD is a distance between two Gaussians fit over pooled frame embeddings, not a per-clip mean, so
this module exposes per-clip frame embeddings and a frechet() helper and lets the scorer pool and
bootstrap over tests.
"""
from __future__ import annotations

import numpy as np

VGGISH_SR = 16000


def compute(items, clip_path, gold_path=None):
    """Per-clip VGGish frame embeddings for the model set and (optionally) the gold set.

    items:     the per-question dataset rows (list of dicts).
    clip_path: clip_path(test_id, stage) -> model wav path or None.
    gold_path: gold_path(test_id, stage) -> gold wav path or None (required to score FAD).

    Returns the aggregation contract shape:
        {"kind": "frechet",
         "model_emb": {"<test_id>/s<stage>": np.ndarray[n_frames, d]},
         "gold_emb":  {"<test_id>/s<stage>": np.ndarray[n_frames, d]},
         "lower_better": True}.
    Both maps are keyed by the clip key "<test_id>/s<stage>" so a drawn test maps to the same key in
    both; the gold frames for a test are the reference clip with the same test_id and stage. Frames are kept (not averaged
    to a clip mean) because the reference FAD fits its Gaussians over the pooled frames of a clip set;
    clip means would not reproduce it. The scorer pools the frames of a drawn set of tests, fits
    (mu, sigma) with frechet_stats, and calls frechet(); bootstrapping over tests reuses these cached
    embeddings instead of re-embedding every clip.
    """
    from frechet_audio_distance import FrechetAudioDistance
    import soundfile as sf

    fad = FrechetAudioDistance(model_name="vggish", sample_rate=VGGISH_SR,
                               use_pca=False, use_activation=False, verbose=False)

    def _embed(path):
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        e = np.asarray(fad.get_embeddings([y.mean(axis=1)], sr=sr), dtype=np.float32)
        if e.ndim != 2 or not len(e):
            return None
        return e

    model_emb = {}
    gold_emb = {}
    seen = set()
    for r in items:
        test_id, stage = r["test_id"], r["stage"]
        key = f"{test_id}/s{stage}"
        if key in seen:
            continue
        seen.add(key)
        mp = clip_path(test_id, stage)
        if mp:
            e = _embed(mp)
            if e is not None:
                model_emb[key] = e
        if gold_path is not None:
            gp = gold_path(test_id, stage)
            if gp:
                e = _embed(gp)
                if e is not None:
                    gold_emb[key] = e
    return {"kind": "frechet", "model_emb": model_emb, "gold_emb": gold_emb, "lower_better": True}


def frechet_stats(frame_arrays):
    """Fit a Gaussian (mu, sigma) over the pooled frames of a set of clips.

    frame_arrays: an iterable of [n_frames, d] arrays. They are stacked (pooled across clips) before
    the mean and covariance are taken, matching the reference FAD.
    """
    pooled = np.concatenate(list(frame_arrays), axis=0)
    mu = np.mean(pooled, axis=0)
    sigma = np.cov(pooled, rowvar=False)
    return mu, sigma


def frechet(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Frechet distance between two Gaussians N(mu1, sigma1) and N(mu2, sigma2).

    d^2 = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2 * sqrt(sigma1 * sigma2)). The stable
    Dougal-Sutherland form, identical to frechet-audio-distance / pytorch-fid.
    """
    from scipy import linalg

    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    assert mu1.shape == mu2.shape, "mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "covariances have different dimensions"

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2).astype(complex), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset).astype(complex))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError("Imaginary component {}".format(np.max(np.abs(covmean.imag))))
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)
