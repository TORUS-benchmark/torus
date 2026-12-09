"""Dataset constants and loaders for TORUS: A Unified Closed-Loop Benchmark for Unified Audio Models.

TORUS is a closed-loop benchmark: a model generates a 3-stage audio chain per test, then answers
questions about its OWN clips. One row per question; 117 tests x 3 stages x 3 questions = 1,053.
Chance on the 6-option MCQs is 1/6 = 16.7%. The tests are published as a Hugging Face dataset and
downloaded into data/ by `python -m eval.fetch`.
"""
import json
import os
import string

AUDIO_TYPES = ("speech", "sound", "music")
FAMILIES = ("A", "B", "C", "D", "E")
STAGE_TYPES = ("generate", "edit", "counterfactual_edit")
QUESTION_TYPES = ("identity", "order", "attribute", "detection", "outcome", "preservation", "transfer")
OPTION_TYPES = ("correct", "prior", "perseveration", "modality", "neutral")
EDIT_TYPES = ("Add", "Remove", "Style Transfer")       # None at the generation stage

# fields the model must never see at generation or answering time; used only for scoring
HIDDEN_FIELDS = ("reference_spec", "transcript", "option_types", "answer_index")

# grouping axes for the taxonomy report
GROUP_BY = ("audio_type", "family", "task", "domain", "stage", "stage_type", "question_type")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
# Where the tests are published (see eval/fetch.py).
DATASET_REPO = "CentificAIResearch/torus"
DATASET_REVISION = "main"
LETTERS = string.ascii_uppercase


def lettered(row):
    """How a question is presented: ([(letter, option_text), ...], key_letter).

    Options are stored in presentation order, so the first option is A, the second B, and so on;
    `answer_index` is the position of the correct one. Nothing is shuffled at run time.
    """
    return ([(LETTERS[i], text) for i, text in enumerate(row["options"])],
            LETTERS[row["answer_index"]])


def dataset_info(data_dir=None):
    """Name, counts and checksum of the dataset (data/dataset_info.json)."""
    return json.load(open(os.path.join(data_dir or DATA_DIR, "dataset_info.json")))


def load(path=None):
    """Load the per-question items. Default: data/torus-meta.json (fetch it with `python -m eval.fetch`)."""
    path = path or os.path.join(DATA_DIR, "torus-meta.json")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found. Download the tests first:  python -m eval.fetch")
    with open(path) as f:
        return json.load(f)


def by_test(items):
    """Group items into tests -> stages -> questions, preserving order. Useful for running a model."""
    tests = {}
    for r in items:
        t = tests.setdefault(r["test_id"], {"test_id": r["test_id"],
                                            "audio_type": r["audio_type"], "family": r["family"],
                                            "task": r["task"], "domain": r["domain"],
                                            "title": r["title"], "stages": {}})
        s = t["stages"].setdefault(r["stage"], {"stage": r["stage"], "stage_type": r["stage_type"],
                                                "prompt": r["prompt"], "edit_type": r["edit_type"],
                                                "edit_source": r["edit_source"], "edit_target": r["edit_target"],
                                                "edits_clip_from": r["edits_clip_from"],
                                                "transcript": r["transcript"], "speakers": r["speakers"],
                                                "score_wer": r["score_wer"], "questions": []})
        s["questions"].append(r)
    for t in tests.values():
        t["stages"] = [t["stages"][k] for k in sorted(t["stages"])]
    return tests
