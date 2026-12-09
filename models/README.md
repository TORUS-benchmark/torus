# TORUS Model Adapters

This directory is the ONLY place in TORUS allowed to import a generation model. The `eval/` package
scores a predictions file and never imports a model. To evaluate a model you write a thin adapter
that implements the interface in `base.py`, run it over the dataset to produce a predictions file,
then score that file with `python -m eval.score`.

No model weights are bundled. Each adapter documents where to obtain its model.

## Run a model

```
python run.py \
  --model audio_omni \
  --setting native \
  --render-mode tts \
  --model-arg repo_dir=/path/to/Audio-Omni \
  --out predictions.json \
  --clips-out clips/
```

- `--model` selects the adapter, imported as `models.<name>` (for example `audio_omni`, `audex`,
  `uniaudio2`, `unified_io2`). `--model-arg KEY=VALUE` (repeatable) passes its settings, such as
  weight paths; every adapter's arguments are listed in the [Baselines](#baselines) table below.
- `--setting` is the edit-stage strategy. `native` calls the model's own audio-in edit function.
  `self-caption` is for models without one: the model describes the clip it hears, folds in the
  edit instruction, and regenerates from that text.
- `--render-mode t2a` sends every test through text-to-audio generation. `--render-mode tts` sends
  the SPEECH tests through the model's speech mode (the model first extracts the words to say, so a
  scene description is not read aloud); sound and music tests still use text-to-audio. A model with
  no speech mode falls back to `t2a`.
- `--tests id,id` restricts the run to specific `test_id`s; the default runs all 117.
- Clips are saved as `{clips-out}/{test_id}/s{stage}.wav`. The predictions file records the
  answers, the clip paths, the adapter arguments, the dataset checksum and the start time.
- Progress is saved after every test. If a run is interrupted, repeat the same command with
  `--resume`: finished tests are kept and only the missing clips and questions are produced. Without
  `--resume` the run refuses to overwrite an existing `--out` file (`--overwrite` replaces it).

### Listen to another system's clips

`--listen-only` generates nothing: the model answers the questions on clips that already exist. This
is how a listener is scored on someone else's audio, for example gpt-audio on any system's clips
(the paper's UGC_F), or gpt-audio on the Cascaded Baseline clips from the dataset:

```
python run.py --model gpt_audio --listen-only \
  --clips-out /path/to/inference/cascaded --out cascaded.json
```

Every test must have its three clips in `--clips-out` (`{test_id}/s1.wav`, `s2.wav`, `s3.wav`).

## Layout

One shared file, then one directory per model:

```
models/
  README.md            this file
  base.py              the ONE shared file: the ModelAdapter interface, the shared self-caption and
                       TTS-planning prompt builders and reply parsers, and the ResidentWorker helper
  example_model/       __init__.py, adapter.py            runnable template, no weights
  audio_omni/          __init__.py, adapter.py            Audio-Omni (reference adapter)
  audex/               __init__.py, adapter.py, gen_worker.py, tts_worker.py, understand_worker.py
  uniaudio2/           __init__.py, adapter.py, worker.py
  unified_io2/         __init__.py, adapter.py, worker.py
  gpt_audio/           __init__.py, adapter.py            listen-only (API)
```

`python run.py --model <name>` imports `models.<name>` (the directory) and uses the one
`ModelAdapter` subclass that its `__init__.py` re-exports from `adapter.py`. There is no registry.
A `worker.py` (or `*_worker.py`) is a script the adapter launches in the model's own virtual
environment; it is never imported by the driver.

`import models.<name>` works with no torch, no numpy and no GPU for every adapter here, and
constructing a worker-based adapter (Audex, UniAudio-2, Unified-IO 2) starts nothing: workers are
spawned on the first call. Audio-Omni is the exception to the second half: it runs in the driver's
own process and loads its weights in the constructor.

## The interface (`base.py`)

A baseline subclasses `ModelAdapter` and implements:

- `generate(prompt) -> wav` - stage-1 text-to-audio. Also renders the derived target in the
  self-caption chain.
- `edit(prompt, source_wav, edit_type, source, target) -> wav` - native audio-in edit.
  `edit_type` is one of `Add`, `Remove`, `Style Transfer`; `source`/`target` carry the categories
  for Style Transfer. Raise `NotImplementedError` if the model has no audio-in edit op.
- `understand(question_block, wav) -> text` - answer one lettered MCQ about a clip. The caller
  passes the fully-formatted block (instruction, question, lettered options); the adapter returns
  raw text and `eval.answer.resolve` extracts the letter.
- `tts(words, style=None) -> wav` - optional speech-mode render. Return `NotImplemented` (the
  singleton, not raised) if the model has no speech mode.
- `self_caption(source_wav, instruction, ...) -> text` - the derive step of the self-caption
  setting (see below). Needed for `--setting self-caption`.
- `plan_tts(prompt, audio_type, source_wav) -> (words, style_or_None)` - the word-planning step of
  the speech mode (see below). Needed only if the model has a `tts`.

A `wav` is either a 1-D float32 numpy array at `self.sr`, or a path to a wav file at `self.sr`
(what the worker-based adapters return). The inherited `save(wav, path)` handles both.

Two methods signal "not supported" in OPPOSITE ways, which is easy to get wrong: `edit` RAISES
`NotImplementedError` (a native run should fail loudly), while `tts` RETURNS the `NotImplemented`
singleton (so the driver silently falls back to t2a). `understand(question_block, wav)` must accept
`wav=None`: that happens only at the stage-1 TTS word-planning step, where the head reads the prompt
as text with no audio.

### Two edit settings

A test's stages 2 and 3 edit an earlier stage's clip (`edits_clip_from`). How the adapter applies
the edit defines the SETTING, recorded in the predictions file as `setting`:

- `native` - call `edit()` with the previous clip as `source_wav`. Only for models with a real
  audio-in edit op.
- `self-caption` - the model has no edit op, so the edit is done in text. Show the model's OWN
  understanding head its OWN previous clip plus the edit instruction and have it write a fresh
  generation prompt (the derived target); `generate()` then renders it with no audio input.

The driver hook for this is the `self_caption(source_wav, instruction, ...)` method (declared in
`base.py`, called from `run.py`); implement that one. The prompt wording and the reply parsing are
SHARED across adapters, as plain functions in `base.py`: `edit_instruction`, `build_derive_prompt`,
`build_stage1_tts_prompt`, `build_edit_tts_prompt` (single-field for words-only models, or
`two_field=True` for a words+style model like UniAudio-2), and the parsers `parse_text` and
`parse_two`. Call them rather than copying the text, so every model is asked the same thing in the
same words and a score difference is the model, not the prompt. `example_model/adapter.py` shows the
standard three-line `self_caption`.

### Stage-1 TTS word-planning step (speech mode)

In `t2a` render mode the stage-1 prompt goes straight to `generate()`. In `tts` render mode it must
not: a speech path reads its text aloud, so a scene description would be spoken. At stage 1 the
understanding head first reads the prompt as TEXT (no audio) and extracts only the words to speak
(plus a style caption for a two-field speech model); `tts()` then renders them. This is the speech
counterpart of the stage-2/3 derive step and keeps a speech run correct at every stage. The driver
hook is `plan_tts(prompt, audio_type, source_wav)`: `source_wav` is `None` at stage 1, and the
previous clip at an edit stage.

### Models that need their own environment (`ResidentWorker`)

If a model cannot be imported into the driver's python (pinned python or torch version, conflicting
dependencies), keep the adapter light and put the model behind a worker script in the same
directory. `base.ResidentWorker(argv, cwd, env, label=...)` starts that script once with the
model's own python, waits until it reports the model is loaded, and then exchanges one JSON line per
request. The worker reads requests on stdin and writes replies on a dedicated pipe (the
`--out-fd N` argument), so anything the model prints never corrupts the protocol.
`unified_io2/adapter.py` plus `unified_io2/worker.py` is the smallest complete example.

## Adding a baseline

The quickest start is to copy the template directory and fill in the TODOs:

```
cp -r models/example_model models/<your_model>
python run.py --model <your_model> --setting self-caption --render-mode t2a \
  --out predictions.json --clips-out clips/ --tests torus-sound-001,torus-speech-001
```

1. Copy `models/example_model/` to `models/<your_model>/`. In `adapter.py`, rename the class and
   start the file with a header saying which model it wraps; credit the model there. In
   `__init__.py`, update the import to your class name. `__init__.py` must expose exactly ONE
   `ModelAdapter` subclass.
2. Import heavy deps and load weights LAZILY inside `__init__`/methods so
   `import models.<your_model>` works with no torch and no GPU.
3. Implement `generate`, `understand`, and either `edit` (native) or `self_caption` (keep the
   template's version, which uses the shared wording) while leaving `edit` raising
   `NotImplementedError`. Keep `tts` + `plan_tts` only if the model has a speech mode; otherwise
   delete both (the inherited `tts` returns `NotImplemented`).
4. Nothing to register: `run.py --model <your_model>` imports `models.<your_model>` and finds the
   `ModelAdapter` subclass automatically.
5. Give `__init__` any configuration as keyword args (weights path, device, a size switch). Pass
   them on the command line with `--model-arg KEY=VALUE` (repeatable), so one adapter can serve
   several configurations without code edits - this is how `audex/` runs both the 30B and the 2B.
   Set `self.name` to identify the configuration; run.py records it in the predictions file as
   `model_name` (alongside the `--model` string in `model`).
6. If the model needs its own environment, add a `worker.py` next to `adapter.py` and drive it with
   `base.ResidentWorker` (see the section above).
7. Keep the hidden fields out of the model: it sees only `prompt` (and `edit_*` at edit stages) and,
   when answering, the shuffled lettered options.

## Baselines

Native edit: only Audio-Omni. TTS / speech mode: Audio-Omni, Audex, UniAudio-2.

Every adapter is configured with constructor args, passed on the command line with
`--model-arg KEY=VALUE`. Where an
environment variable is listed, it is the fallback used when the arg is not given.

| `--model` | Setup guide | Model | Runs in | Native edit | Speech mode |
|---|---|---|---|---|---|
| `example_model` | [`example_model/`](example_model/README.md) | Placeholder (silence, letter A) | Driver process | No | Placeholder |
| `audio_omni` | [`audio_omni/`](audio_omni/README.md) | Audio-Omni | Driver process | Yes | Yes (words) |
| `audex` | [`audex/`](audex/README.md) | Audex-30B, Audex-2B | 3 workers, 2 venvs | No | Yes (words) |
| `uniaudio2` | [`uniaudio2/`](uniaudio2/README.md) | UniAudio-2 | 1 worker | No | Yes (words + style) |
| `unified_io2` | [`unified_io2/`](unified_io2/README.md) | Unified-IO 2 | 1 worker | No | No |
| `gpt_audio` | [`gpt_audio/`](gpt_audio/README.md) | gpt-audio (API) | Driver process, HTTPS | Listen-only | Listen-only |

Each folder's README has that model's setup: where to get the weights, every argument and
environment variable, and an example command.

### Cascaded Baseline

Not one model: a stack of specialists. Generation routes by audio type - TangoFlux for sound,
ACE-Step (`ACE-Step-v1-3.5B`) for music, Step-Audio-EditX for speech. Edits route likewise -
Step-Audio-EditX for speech edits, MMEdit for sound/music edits. Step-Audio-EditX does both speech
generation and speech edit.

The specialist generation stack has NO adapter in this repo: you cannot regenerate its clips with
`run.py`. Its clips are provided with the dataset release instead, and they are also the gold
reference clips used as the KL/FAD reference.

The stack has no understanding head of its own, so its listener is `gpt_audio` (the adapter above):
the Cascaded Baseline's answers are `gpt_audio` listening to the released cascaded clips:
`python run.py --model gpt_audio --listen-only --clips-out /path/to/inference/cascaded --out cascaded.json`.
The same command on any other system's clips gives that system's UGC_F.
