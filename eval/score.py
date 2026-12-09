# Model-agnostic scorer for TORUS: coherence (lettered MCQ) + optional objective audio metrics.
"""Score a TORUS predictions file. No model imports; coherence needs only the predictions JSON.

Coherence: for each question we letter the options A to F in dataset order (eval.schema.lettered),
resolve the model's reply with eval.answer, and mark it correct iff the resolved letter is the key.
We report an overall rate and rates grouped by each axis in eval.schema.GROUP_BY, every number
carrying a 95% interval from a bootstrap that resamples whole tests (so a test's questions stay
together). Objective metrics (wer, cm, kl, fad, pq) are optional, loaded lazily from eval.metrics,
and operate on generated clips; they are skipped with a clear message when unavailable.
"""
import argparse
import json
import os

from . import answer as answer_mod
from . import schema

BOOTSTRAP_SEED = 0
CHANCE = 1.0 / 6.0


def _resolve_one(row, reply):
    """Return (key_letter, pred_letter, how) for a single question row and a raw model reply."""
    lettered, key_letter = schema.lettered(row)
    pred_letter, how = answer_mod.resolve(reply, lettered)
    return key_letter, pred_letter, how


def score_coherence(items, answers):
    """Grade every question. Returns (per_question, missing, invalid).

    per_question is a list of dicts; correct is None when the prediction was missing or invalid, so
    missing/invalid questions count against the rate (they are never silently dropped).
    """
    per_question = []
    missing = 0
    invalid = 0
    for row in items:
        qid = row["question_id"]
        entry = answers.get(qid)
        reply = entry.get("answer") if isinstance(entry, dict) else entry
        key_letter, pred_letter, how = _resolve_one(row, reply)
        if entry is None:
            how = "missing"
            missing += 1
            correct = False
        elif pred_letter is None:
            invalid += 1
            correct = False
        else:
            correct = (pred_letter == key_letter)
        per_question.append({
            "question_id": qid,
            "test_id": row["test_id"],
            "audio_type": row["audio_type"],
            "family": row["family"],
            "task": row["task"],
            "domain": row["domain"],
            "stage": row["stage"],
            "stage_type": row["stage_type"],
            "question_type": row["question_type"],
            "key_letter": key_letter,
            "pred_letter": pred_letter,
            "how": how,
            "correct": bool(correct),
        })
    return per_question, missing, invalid


# --- bootstrap over tests ------------------------------------------------------------------------

def _by_test(values_with_test):
    """Group a list of (test_id, value) into {test_id: [value, ...]}."""
    groups = {}
    for test_id, value in values_with_test:
        groups.setdefault(test_id, []).append(value)
    return groups


def _point_and_ci(values_with_test, n_boot, rng):
    """Point mean + 95% half-width from a test-level bootstrap.

    values_with_test: list of (test_id, numeric value). Resample the set of tests with replacement,
    keep all of a drawn test's values, average, repeat n_boot times, take 2.5/97.5 percentiles.
    Returns (point, half_width, n_values). n_values is how many raw values fed the point estimate.
    """
    flat = [v for _, v in values_with_test]
    n = len(flat)
    if n == 0:
        return None, None, 0
    point = sum(flat) / n
    groups = _by_test(values_with_test)
    test_ids = list(groups.keys())
    if n_boot <= 0 or len(test_ids) <= 1:
        return point, 0.0, n
    boot_means = []
    k = len(test_ids)
    for _ in range(n_boot):
        acc = 0.0
        cnt = 0
        for _ in range(k):
            drawn = groups[test_ids[rng.randrange(k)]]
            acc += sum(drawn)
            cnt += len(drawn)
        if cnt:
            boot_means.append(acc / cnt)
    boot_means.sort()
    lo = boot_means[int(0.025 * (len(boot_means) - 1))]
    hi = boot_means[int(0.975 * (len(boot_means) - 1))]
    half = max(hi - point, point - lo)
    return point, half, n


def _group_rates(per_question, axis, n_boot, rng):
    """Coherence rate per distinct value of `axis`, each with a bootstrap half-width."""
    out = {}
    buckets = {}
    for pq in per_question:
        buckets.setdefault(pq[axis], []).append((pq["test_id"], 1.0 if pq["correct"] else 0.0))
    for value in sorted(buckets, key=lambda v: str(v)):
        point, half, n = _point_and_ci(buckets[value], n_boot, rng)
        out[str(value)] = {"rate": round(100.0 * point, 2),
                           "ci95": round(100.0 * half, 2),
                           "n": n}
    return out


# --- objective metrics (lazy, optional) ----------------------------------------------------------

def _make_clip_resolver(predictions, clips_root, predictions_dir):
    """(test_id, stage) -> wav path or None.

    A clip is looked up in the predictions "clips" map first: an absolute path is used as is, a
    relative one is tried against --clips-root, then against the directory of the predictions file.
    If that finds nothing, the standard layout {clips_root}/{test_id}/s{stage}.wav is tried, so a
    clips folder that was moved still scores by passing its new location as --clips-root.
    """
    clips = predictions.get("clips") or {}

    def resolve(test_id, stage):
        candidates = []
        path = clips.get(f"{test_id}/s{stage}")
        if path:
            candidates.append(path)
            if not os.path.isabs(path):
                candidates += [os.path.join(base, path) for base in (clips_root, predictions_dir) if base]
        if clips_root:
            candidates.append(os.path.join(clips_root, test_id, f"s{stage}.wav"))
        return next((c for c in candidates if os.path.exists(c)), None)

    return resolve


_AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")


def _make_gold_resolver(gold_dir):
    """gold_path(test_id, stage) -> reference clip path, or None when no gold dir is given.

    Reference clips use the same layout as generated clips: {gold_dir}/{test_id}/s{stage}.wav
    (any of .wav .flac .mp3 .ogg). The Cascaded Baseline clips of the dataset release are the
    reference used in the paper.
    """
    if not gold_dir:
        return None

    def resolve(test_id, stage):
        for ext in _AUDIO_EXTS:
            path = os.path.join(gold_dir, test_id, f"s{stage}{ext}")
            if os.path.exists(path):
                return path
        return None

    return resolve


# metrics that require gold reference clips
_NEEDS_GOLD = ("kl", "fad")


def run_metrics(names, items, clip_resolver, gold_resolver, n_boot, rng):
    """Dispatch each requested metric to its module's compute(), aggregating by the "agg"/"kind"
    field generically. Returns (results, skipped) with reasons for skips. Everything is lazy: the
    metric module (and its heavy deps) is only imported when the metric is requested and runnable.
    """
    results = {}
    skipped = {}
    for name in names:
        if name in _NEEDS_GOLD and gold_resolver is None:
            skipped[name] = "needs gold clips; pass --gold-dir"
            continue
        try:
            module = __import__(f"eval.metrics.{name}", fromlist=["compute"])
        except Exception as exc:
            skipped[name] = f"could not import eval.metrics.{name}: {exc}"
            continue
        compute = getattr(module, "compute", None)
        if compute is None:
            skipped[name] = f"eval.metrics.{name} has no compute()"
            continue
        try:
            metric = compute(items, clip_resolver, gold_resolver)
        except Exception as exc:
            skipped[name] = f"eval.metrics.{name}.compute() failed: {exc}"
            continue
        try:
            results[name] = _aggregate(name, module, metric, n_boot, rng)
        except Exception as exc:
            skipped[name] = f"eval.metrics.{name} aggregation failed: {exc}"
    return results, skipped


def _aggregate(name, module, metric, n_boot, rng):
    """Aggregate one metric's return by its declared shape: agg "mean", agg "ratio", or kind
    "frechet". The per-clip key is the string "<test_id>/s<stage>"; the test_id is its prefix."""
    if not isinstance(metric, dict):
        return {"value": None, "ci95": None, "n_clips": 0, "note": "metric returned non-dict"}
    if metric.get("kind") == "frechet":
        return _aggregate_frechet(module, metric, n_boot, rng)
    agg = metric.get("agg", "mean")
    per_clip = metric.get("per_clip") or {}
    extra = {k: v for k, v in metric.items() if k not in ("per_clip", "agg")}
    if agg == "ratio":
        point, half, n = _ratio_point_and_ci(per_clip, n_boot, rng)
    else:
        values_with_test = [(_test_of(key), float(value))
                            for key, value in per_clip.items() if value is not None]
        point, half, n = _point_and_ci(values_with_test, n_boot, rng)
    summary = {"value": round(point, 4) if point is not None else None,
               "ci95": round(half, 4) if half is not None else None,
               "n_clips": n}
    summary.update(extra)
    return summary


def _test_of(key):
    """test_id prefix of a per-clip key "<test_id>/s<stage>"."""
    return str(key).split("/")[0]


# --- ratio aggregation (corpus-level WER) --------------------------------------------------------

def _ratio_point_and_ci(per_clip, n_boot, rng):
    """Corpus ratio sum(errors)/sum(ref_words) with a test-level bootstrap.

    per_clip maps "<test_id>/s<stage>" -> [errors, ref_words]. The point is the corpus ratio over
    all clips (NOT the mean of per-clip ratios). The bootstrap resamples whole tests with
    replacement and recomputes the ratio from the drawn tests' pooled [errors, ref_words].
    """
    groups = {}
    for key, pair in per_clip.items():
        if pair is None:
            continue
        errors, ref_words = float(pair[0]), float(pair[1])
        groups.setdefault(_test_of(key), []).append((errors, ref_words))
    n = sum(len(v) for v in groups.values())
    if n == 0:
        return None, None, 0
    tot_err = sum(e for v in groups.values() for e, _ in v)
    tot_ref = sum(w for v in groups.values() for _, w in v)
    point = tot_err / tot_ref if tot_ref else None
    test_ids = list(groups.keys())
    if n_boot <= 0 or len(test_ids) <= 1 or point is None:
        return point, 0.0, n
    k = len(test_ids)
    boot = []
    for _ in range(n_boot):
        be = bw = 0.0
        for _ in range(k):
            for e, w in groups[test_ids[rng.randrange(k)]]:
                be += e
                bw += w
        if bw:
            boot.append(be / bw)
    boot.sort()
    lo = boot[int(0.025 * (len(boot) - 1))]
    hi = boot[int(0.975 * (len(boot) - 1))]
    half = max(hi - point, point - lo)
    return point, half, n


# --- FAD aggregation (pooled-frame Frechet distance) ---------------------------------------------

def _aggregate_frechet(module, metric, n_boot, rng):
    """Pool VGGish frames over the paired clip set, fit Gaussians, and compute Frechet distance.

    model_emb/gold_emb map "<test_id>/s<stage>" -> [n_frames, d] frame arrays. The point pools the
    model frames and gold frames over all keys present in BOTH maps, fits (mu, sigma) with the
    module's frechet_stats, and calls the module's frechet(mu1,s1,mu2,s2). The bootstrap resamples
    whole tests with replacement, refits both Gaussians from the drawn tests' pooled frames, and
    recomputes frechet - reusing the cached embeddings instead of re-embedding.
    """
    model_emb = metric.get("model_emb") or {}
    gold_emb = metric.get("gold_emb") or {}
    keys = [k for k in model_emb if k in gold_emb]
    n = len(keys)
    summary = {"value": None, "ci95": None, "n_clips": n,
               "lower_better": metric.get("lower_better", True)}
    if n == 0:
        summary["note"] = "no paired model/gold clips for FAD"
        return summary
    stats = module.frechet_stats
    frechet = module.frechet

    def _fit_distance(sel_keys):
        mu1, s1 = stats([model_emb[k] for k in sel_keys])
        mu2, s2 = stats([gold_emb[k] for k in sel_keys])
        return frechet(mu1, s1, mu2, s2)

    point = _fit_distance(keys)
    summary["value"] = round(float(point), 4)

    # group keys by test so the bootstrap resamples whole tests
    by_test = {}
    for k in keys:
        by_test.setdefault(_test_of(k), []).append(k)
    test_ids = list(by_test.keys())
    if n_boot <= 0 or len(test_ids) <= 1:
        summary["ci95"] = 0.0
        return summary
    kk = len(test_ids)
    boot = []
    for _ in range(n_boot):
        drawn = []
        for _ in range(kk):
            drawn.extend(by_test[test_ids[rng.randrange(kk)]])
        try:
            boot.append(_fit_distance(drawn))
        except Exception:
            continue
    if boot:
        boot.sort()
        lo = boot[int(0.025 * (len(boot) - 1))]
        hi = boot[int(0.975 * (len(boot) - 1))]
        summary["ci95"] = round(max(hi - point, point - lo), 4)
    return summary


# --- output + reporting --------------------------------------------------------------------------

def write_outputs(output_dir, per_question, summary, taxonomy):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "per_question.jsonl"), "w") as f:
        for pq in per_question:
            f.write(json.dumps(pq) + "\n")
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, "taxonomy.json"), "w") as f:
        json.dump(taxonomy, f, indent=2)


def print_table(summary):
    """Short human-readable table to stdout."""
    overall = summary["coherence"]["overall"]
    print()
    print(f"TORUS coherence  model={summary.get('model')}  setting={summary.get('setting')}")
    print(f"  questions={summary['n_questions']}  missing={summary['missing']}  invalid={summary['invalid']}")
    print(f"  overall  {overall['rate']:.1f} +- {overall['ci95']:.1f}   (chance {100.0 * CHANCE:.1f})")
    for axis in schema.GROUP_BY:
        print(f"  by {axis}:")
        for value, cell in summary["coherence"]["by_" + axis].items():
            print(f"    {value:<28} {cell['rate']:6.1f} +- {cell['ci95']:4.1f}   n={cell['n']}")
    if summary.get("metrics"):
        print("  metrics:")
        for name, cell in summary["metrics"].items():
            if "value" in cell:
                ci = cell.get("ci95")
                ci_txt = f" +- {ci}" if ci is not None else ""
                print(f"    {name:<6} {cell['value']}{ci_txt}   n_clips={cell.get('n_clips')}")
            else:
                print(f"    {name:<6} {cell}")
    if summary.get("metrics_skipped"):
        print("  metrics skipped:")
        for name, reason in summary["metrics_skipped"].items():
            print(f"    {name:<6} {reason}")
    print()


def build_summary(predictions, per_question, missing, invalid, n_boot):
    import random
    rng = random.Random(BOOTSTRAP_SEED)
    overall = [(pq["test_id"], 1.0 if pq["correct"] else 0.0) for pq in per_question]
    point, half, n = _point_and_ci(overall, n_boot, rng)
    coherence = {"overall": {"rate": round(100.0 * point, 2), "ci95": round(100.0 * half, 2), "n": n}}
    for axis in schema.GROUP_BY:
        coherence["by_" + axis] = _group_rates(per_question, axis, n_boot, rng)
    summary = {
        "model": predictions.get("model"),
        "setting": predictions.get("setting"),
        "render_mode": predictions.get("render_mode"),
        "n_questions": len(per_question),
        "n_tests": len({pq["test_id"] for pq in per_question}),
        "missing": missing,
        "invalid": invalid,
        "chance": round(100.0 * CHANCE, 2),
        "bootstrap": n_boot,
        "coherence": coherence,
    }
    return summary, rng


def build_taxonomy(summary):
    """The per-axis rates of the summary on their own (same numbers, one file per use)."""
    return {axis: summary["coherence"]["by_" + axis]
            for axis in ("audio_type", "family", "task", "domain", "stage")}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score a TORUS predictions file (model-agnostic).")
    ap.add_argument("--predictions", required=True, help="predictions JSON (answers [+ clips])")
    ap.add_argument("--output_dir", required=True, help="directory for per_question/summary/taxonomy")
    ap.add_argument("--meta", default=None, help="dataset meta JSON (default: data/torus-meta.json)")
    ap.add_argument("--clips-root", default=None,
                    help="root for generated clips (objective metrics); clips-map paths should be "
                         "absolute, a relative one resolves against this or the predictions dir")
    ap.add_argument("--gold-dir", default=None,
                    help="reference clips for KL/FAD, laid out as {test_id}/s{stage}.wav "
                         "(the Cascaded Baseline clips of the dataset release)")
    ap.add_argument("--metrics", default=None, help="comma list from wer,cm,kl,fad,pq")
    ap.add_argument("--bootstrap", type=int, default=10000, help="bootstrap resamples (default 10000)")
    ap.add_argument("--only-answered-tests", action="store_true",
                    help="score only the tests that have at least one answer in the predictions "
                         "(for a partial run or a smoke test); by default all 117 tests are scored "
                         "and an unanswered question counts as wrong")
    args = ap.parse_args(argv)
    if args.gold_dir and not os.path.isdir(args.gold_dir):
        raise SystemExit(f"--gold-dir {args.gold_dir} is not a directory")

    items = schema.load(args.meta)
    predictions = json.load(open(args.predictions))
    answers = predictions.get("answers") or {}
    if args.only_answered_tests:
        answered = {r["test_id"] for r in items if r["question_id"] in answers}
        items = [r for r in items if r["test_id"] in answered]
        if not items:
            raise SystemExit("--only-answered-tests: the predictions file answers no known question")
        print(f"scoring the {len(answered)} test(s) with answers, not the full benchmark")

    per_question, missing, invalid = score_coherence(items, answers)
    summary, rng = build_summary(predictions, per_question, missing, invalid, args.bootstrap)
    taxonomy = build_taxonomy(summary)

    if args.metrics:
        names = [n.strip() for n in args.metrics.split(",") if n.strip()]
        if not args.clips_root and not (predictions.get("clips")):
            summary["metrics_skipped"] = {n: "no clips: pass --clips-root or a predictions clips map"
                                          for n in names}
        else:
            predictions_dir = os.path.dirname(os.path.abspath(args.predictions))
            clip_resolver = _make_clip_resolver(predictions, args.clips_root, predictions_dir)
            gold_resolver = _make_gold_resolver(args.gold_dir)
            results, skipped = run_metrics(names, items, clip_resolver, gold_resolver, args.bootstrap, rng)
            if results:
                summary["metrics"] = results
            if skipped:
                summary["metrics_skipped"] = skipped

    write_outputs(args.output_dir, per_question, summary, taxonomy)
    print_table(summary)
    print(f"wrote {args.output_dir}/per_question.jsonl, summary.json, taxonomy.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
