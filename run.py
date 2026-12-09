# run.py - drive a TORUS model adapter over the dataset to produce a predictions file (model-agnostic).
"""Run a unified audio model through the TORUS closed loop and write a predictions file.

For each test the model runs a 3-stage chain (generate, edit, counterfactual_edit), saving one clip
per stage. Then, for every question, the options are presented with the deterministic
letters A to F in dataset order (the same letters the scorer uses) and the model answers from
its OWN clip. The result is a predictions JSON (model, setting, render_mode, answers, clips, plus
what is needed to trace the run: adapter arguments, dataset checksum, time) that eval.score reads
with no model code. Progress is saved after every test, so --resume continues an interrupted run.

With --listen-only nothing is generated: the model answers the questions on clips that already exist
(another system's), which is how a listener such as gpt-audio is run.

This file is model-agnostic: it only drives the generic adapter interface in models/base.py and
selects an adapter by name (models.<name>). No model-specific logic lives here.

Hidden ground-truth fields (reference_spec, transcript, option_types, answer_index) are NEVER passed
to the model; they are used only by the scorer.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

from eval import schema

# Fixed instruction prepended to every multiple-choice question block.
ANSWER_INSTRUCTION = (
    "You just produced the audio clip provided. Listen to it and answer the question about it. "
    "Choose the single best option."
)
# Used with --listen-only, where the clip is another system's and "you just produced" would be false.
LISTEN_INSTRUCTION = (
    "Listen to the audio clip provided and answer the question about it. "
    "Choose the single best option."
)
ANSWER_SUFFIX = "Answer with one letter."


def _parse_model_args(pairs):
    """Turn a list of KEY=VALUE strings into a kwargs dict for the adapter constructor. Values that
    look numeric or boolean are coerced, so `gpu_util=0.3` and `greedy=0` arrive as the right type."""
    kw = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--model-arg must be KEY=VALUE, got {p!r}")
        k, v = p.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            v = v.lower() == "true"
        else:
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
        kw[k] = v
    return kw


def get_adapter(name, model_args=None):
    """Import and instantiate a model adapter by name from models.<name>.

    The module must expose exactly one ModelAdapter subclass; we find it automatically, so there is
    nothing to register. Optional constructor kwargs come from --model-arg KEY=VALUE pairs (e.g.
    `--model-arg model_dir=/weights/audex-2b`), letting one adapter serve several configurations
    (such as Audex 30B vs 2B) without code changes.
    """
    try:
        mod = importlib.import_module(f"models.{name}")
    except ImportError as e:
        raise SystemExit(
            f"model adapter 'models.{name}' could not be imported: {e}. "
            f"See models/README.md for how to install an adapter."
        ) from e
    from models.base import ModelAdapter
    found = sorted({v for v in vars(mod).values()
                    if isinstance(v, type) and issubclass(v, ModelAdapter) and v is not ModelAdapter},
                   key=lambda c: c.__name__)
    if len(found) != 1:
        raise SystemExit(
            f"model adapter 'models.{name}' must expose exactly one ModelAdapter subclass, found "
            f"{[c.__name__ for c in found] or 'none'}. See models/README.md.")
    return found[0](**(model_args or {}))


def build_question_block(question_text, lettered, instruction=ANSWER_INSTRUCTION):
    """Compose the exact text a model sees for one question: instruction + question + lettered options."""
    lines = [instruction, "", question_text, ""]
    for letter, text in lettered:
        lines.append(f"{letter}) {text}")
    lines.append("")
    lines.append(ANSWER_SUFFIX)
    return "\n".join(lines)


def stage_clip_path(clips_out, test_id, stage):
    """Where stage `stage` of `test_id` is saved: {clips_out}/{test_id}/s{stage}.wav."""
    d = os.path.join(clips_out, test_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"s{stage}.wav")


def has_tts(adapter):
    """True when the adapter overrides tts(), i.e. the model has a speech mode."""
    from models.base import ModelAdapter
    return type(adapter).tts is not ModelAdapter.tts


def speech_path(adapter, test, render_mode):
    """Which path renders this test: "tts" or "t2a".

    --render-mode tts applies to SPEECH tests only: sound and music tests always go through
    generate(). A model without a speech mode falls back to t2a for speech too.
    """
    if render_mode == "tts" and test["audio_type"] == "speech" and has_tts(adapter):
        return "tts"
    return "t2a"


def generate_chain(adapter, test, setting, render_mode, clips_out):
    """Run the 3-stage closed loop for one test. Returns ({clip_key: path}, {stage: path}).

    Stage 1: generate from `prompt` (or, on the tts path, plan the spoken words then tts()).
    Stages 2/3: either a native edit() on the clip named by `edits_clip_from`, or a self-caption
    chain where the adapter derives a prompt from the earlier clip and generate()s. The adapter owns
    those two behaviours; run.py just selects via `setting`.
    """
    clips = {}
    produced = {}  # stage int -> saved clip PATH, for edit chaining and answering
    path = speech_path(adapter, test, render_mode)
    for st in test["stages"]:
        stage = st["stage"]
        out_path = stage_clip_path(clips_out, test["test_id"], stage)
        src_stage = st.get("edits_clip_from")
        source_wav = produced.get(src_stage) if src_stage is not None else None
        wav = render_stage(adapter, test, st, source_wav, setting, path)
        adapter.save(wav, out_path)
        # chain on the saved file: edit(), understand(), self_caption() and plan_tts() all take a
        # clip PATH, not an in-memory array, so later stages and the answer pass read from disk.
        produced[stage] = out_path
        clips[f"{test['test_id']}/s{stage}"] = out_path
    return clips, produced


def render_stage(adapter, test, st, source_wav, setting, path):
    """Produce one stage's clip by driving the generic adapter interface.

    Stage 1: the tts path plans the words to speak, then adapter.tts(); the t2a path runs
    adapter.generate(prompt). Stages 2/3: native setting calls adapter.edit() on the source clip;
    self-caption setting derives a fresh prompt (or, on the tts path, the words) from the source
    clip and the edit instruction, then renders it with no audio input.
    """
    prompt, audio_type = st["prompt"], test["audio_type"]
    if st["stage"] == 1:
        if path == "tts":
            words, style = adapter.plan_tts(prompt, audio_type=audio_type, source_wav=None)
            return adapter.tts(words, style=style)
        return adapter.generate(prompt)

    if setting == "native":
        return adapter.edit(prompt, source_wav, st.get("edit_type"),
                            st.get("edit_source"), st.get("edit_target"))

    if path == "tts":
        words, style = adapter.plan_tts(prompt, audio_type=audio_type, source_wav=source_wav)
        return adapter.tts(words, style=style)
    derived = adapter.self_caption(source_wav, prompt, edit_type=st.get("edit_type"),
                                   source=st.get("edit_source"), target=st.get("edit_target"),
                                   audio_type=audio_type)
    return adapter.generate(derived)


def answer_questions(adapter, test, produced, answers, instruction=ANSWER_INSTRUCTION):
    """Ask every question of the test that has no answer yet, lettered A to F in dataset order."""
    for st in test["stages"]:
        wav = produced.get(st["stage"])
        for row in st["questions"]:
            qid = row["question_id"]
            if qid in answers:
                continue
            lettered, _key = schema.lettered(row)
            block = build_question_block(row["question"], lettered, instruction)
            reply = adapter.understand(block, wav)
            answers[qid] = {"answer": "" if reply is None else str(reply)}


def existing_chain(test, clips_out):
    """If every stage clip of this test is already on disk, return (clips, produced) for it, else
    None. Lets --resume reuse a finished chain instead of regenerating it."""
    clips, produced = {}, {}
    for st in test["stages"]:
        path = os.path.join(clips_out, test["test_id"], f"s{st['stage']}.wav")
        if not (os.path.isfile(path) and os.path.getsize(path) > 0):
            return None
        produced[st["stage"]] = path
        clips[f"{test['test_id']}/s{st['stage']}"] = path
    return clips, produced


def _write_predictions(out_path, predictions):
    """Atomic write, so a crash mid-save never corrupts the predictions file."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(predictions, f, indent=1)
    os.replace(tmp, out_path)


def _select_tests(tests, only_tests):
    if not only_tests:
        return tests
    unknown = [t for t in only_tests if t not in tests]
    if unknown:
        raise SystemExit(f"--tests: unknown test_id(s) {unknown}. Ids look like torus-speech-001.")
    return {k: v for k, v in tests.items() if k in set(only_tests)}


def run(model_name, setting, render_mode, out_path, clips_out, meta_path=None, only_tests=None,
        model_args=None, resume=False, overwrite=False, listen_only=False):
    meta_path = meta_path or os.path.join(schema.DATA_DIR, "torus-meta.json")
    tests = _select_tests(schema.by_test(schema.load(meta_path)), only_tests)
    clips_out = os.path.abspath(clips_out)       # absolute, so the predictions file can be moved

    answers, clips = {}, {}
    if os.path.isfile(out_path):
        if resume:
            prior = json.load(open(out_path))
            for key, now in (("model", model_name), ("setting", setting), ("render_mode", render_mode)):
                if prior.get(key) != now:
                    raise SystemExit(f"--resume: {out_path} was made with {key}={prior.get(key)!r}, "
                                     f"this run has {key}={now!r}")
            answers, clips = prior.get("answers") or {}, prior.get("clips") or {}
            print(f"resume: {len(answers)} answers and {len(clips)} clips already in {out_path}")
        elif not overwrite:
            raise SystemExit(f"{out_path} already exists. Pass --resume to continue that run, "
                             f"--overwrite to replace it, or choose another --out.")

    adapter = get_adapter(model_name, model_args)
    os.makedirs(clips_out, exist_ok=True)
    with open(meta_path, "rb") as f:
        dataset_sha256 = hashlib.sha256(f.read()).hexdigest()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def snapshot():
        return {"model": model_name, "model_name": getattr(adapter, "name", model_name),
                "model_args": model_args or {}, "setting": setting, "render_mode": render_mode,
                "listen_only": listen_only,
                "dataset_sha256": dataset_sha256, "started_utc": started,
                "command": " ".join(sys.argv), "answers": answers, "clips": clips}

    try:
        from tqdm import tqdm
        iterator = tqdm(tests.values(), desc=f"{model_name}/{setting}/{render_mode}", unit="test")
    except ImportError:
        iterator = tests.values()

    if render_mode == "tts" and not listen_only and not has_tts(adapter):
        print(f"note: models.{model_name} has no tts(); speech tests fall back to t2a")
    try:
        for test in iterator:
            qids = [row["question_id"] for st in test["stages"] for row in st["questions"]]
            chain = existing_chain(test, clips_out) if (resume or listen_only) else None
            if chain and all(q in answers for q in qids):
                continue                                   # this test is fully done
            if chain is None and listen_only:
                raise SystemExit(f"--listen-only: {test['test_id']} has no complete set of clips in "
                                 f"{clips_out} (expected {test['test_id']}/s1.wav, s2.wav, s3.wav)")
            if chain is None:
                # no finished chain to reuse: (re)generate from stage 1 and answer on the new clips
                for q in qids:
                    answers.pop(q, None)
                chain = generate_chain(adapter, test, setting, render_mode, clips_out)
            test_clips, produced = chain
            clips.update(test_clips)
            answer_questions(adapter, test, produced, answers,
                             LISTEN_INSTRUCTION if listen_only else ANSWER_INSTRUCTION)
            _write_predictions(out_path, snapshot())       # save after every test
    finally:
        if callable(getattr(adapter, "close", None)):
            adapter.close()

    predictions = snapshot()
    _write_predictions(out_path, predictions)
    print(f"wrote {out_path}: {len(answers)} answers, {len(clips)} clips over {len(tests)} tests")
    return predictions


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Drive a TORUS model adapter over the dataset and write a predictions file.")
    ap.add_argument("--model", required=True,
                    help="adapter name, imported as models.<name> (e.g. audio_omni)")
    ap.add_argument("--listen-only", action="store_true",
                    help="generate nothing: answer the questions on clips that already exist in "
                         "--clips-out (another system's clips), e.g. to score them with a listener "
                         "such as gpt_audio. --setting and --render-mode are not needed.")
    ap.add_argument("--setting", choices=["self-caption", "native"],
                    help="edit-stage strategy: native edit() or the self-caption chain")
    ap.add_argument("--render-mode", choices=["t2a", "tts"],
                    help="t2a: every test through generate(); tts: speech tests through the model's "
                         "speech mode (word plan, then tts()), sound and music still through generate()")
    ap.add_argument("--out", required=True, help="output predictions JSON path")
    ap.add_argument("--clips-out", required=True, help="directory for generated clips {test_id}/s{stage}.wav")
    ap.add_argument("--meta", default=None, help="dataset meta JSON (default: data/torus-meta.json)")
    ap.add_argument("--tests", default=None,
                    help="optional comma list of test_ids to run (default: all 117)")
    ap.add_argument("--model-arg", action="append", default=[], metavar="KEY=VALUE",
                    help="constructor kwarg for the adapter; repeatable "
                         "(e.g. --model-arg model_dir=/weights/audex-2b)")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run: reuse tests whose 3 clips are already in "
                         "--clips-out and ask only the questions missing from --out")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing --out file (without this or --resume the run refuses)")
    args = ap.parse_args(argv)
    if not args.listen_only and not (args.setting and args.render_mode):
        ap.error("--setting and --render-mode are required unless --listen-only is given")

    only_tests = [t.strip() for t in args.tests.split(",") if t.strip()] if args.tests else None
    run(
        model_name=args.model,
        setting=args.setting,
        render_mode=args.render_mode,
        out_path=args.out,
        clips_out=args.clips_out,
        meta_path=args.meta,
        only_tests=only_tests,
        model_args=_parse_model_args(args.model_arg),
        resume=args.resume,
        overwrite=args.overwrite,
        listen_only=args.listen_only,
    )


if __name__ == "__main__":
    main()
