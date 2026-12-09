# TORUS model adapters

This directory is the ONLY place in TORUS allowed to import a generation model. The `eval/` package
scores a predictions file and never imports a model. To evaluate a model you write a thin adapter
that implements the interface in `base.py`, run it over the dataset to produce a predictions file,
then score that file with `python -m eval.score`.

No model weights are bundled. Each adapter documents where to obtain its model.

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

## Per-baseline notes

Native edit: only Audio-Omni. TTS / speech mode: Audio-Omni, Audex, UniAudio-2.

Every adapter is configured with constructor args, passed on the command line with
`--model-arg KEY=VALUE`. Where an
environment variable is listed, it is the fallback used when the arg is not given.

| `--model` | Directory | Model | Runs in | Native edit | Speech mode |
|---|---|---|---|---|---|
| `example_model` | `example_model/` | Placeholder (silence, letter A) | Driver process | No | Placeholder |
| `audio_omni` | `audio_omni/` | Audio-Omni | Driver process | Yes | Yes (words) |
| `audex` | `audex/` | Audex-30B, Audex-2B | 3 workers, 2 venvs | No | Yes (words) |
| `uniaudio2` | `uniaudio2/` | UniAudio-2 | 1 worker | No | Yes (words + style) |
| `unified_io2` | `unified_io2/` | Unified-IO 2 | 1 worker | No | No |
| `gpt_audio` | `gpt_audio/` | gpt-audio (API) | Driver process, HTTPS | Listen-only | Listen-only |

### Example model - `example_model/`

A runnable template, not a model: `generate` and `tts` return one second of silence and
`understand` returns `A`. It takes no constructor arguments and reads no environment variables. Use
it to smoke-test the pipeline and as the starting point for a new adapter.

### Audio-Omni (`HKUSTAudio/Audio-Omni`) - reference adapter, `audio_omni/`

Unified reason-and-generate model (Qwen2.5-Omni understanding head + a Diffusion Transformer). The
only baseline with a NATIVE audio-in edit op, so it is the only one that can run the `native`
setting; it also runs `self-caption` for a like-for-like comparison with the T2A-only models. Has a
TTS mode (words only, one field). Weights + the `audio_omni` package install per the authors'
instructions (https://github.com/HKUSTAudio/Audio-Omni). Calls use task strings `T2A` / `TTS` /
`Add` / `Remove` / `Style Transfer`, 10 s duration, 100 diffusion steps, cfg 7.0, seed 0.

Audio-Omni runs inside the driver's own python process (no worker), so run `run.py` with the python
of the environment that has Audio-Omni's dependencies. The weights load when the adapter is
constructed. A missing `repo_dir`, `config` or `ckpt` stops the run with a one-line message naming
the argument.

| Argument / environment variable | Meaning |
|---|---|
| `repo_dir` / `TORUS_AUDIO_OMNI_REPO` | Audio-Omni repo checkout: has the `audio_omni` package and a `model/` directory (default `audio_omni_repo`, relative to where you run). Must exist. |
| `config` / `TORUS_AUDIO_OMNI_CONFIG` | Model config JSON (default `model/Audio-Omni.json`); a relative path is resolved inside `repo_dir` |
| `ckpt` / `TORUS_AUDIO_OMNI_CKPT` | Model checkpoint (default `model/model.ckpt`); a relative path is resolved inside `repo_dir` |
| `device` / `TORUS_AUDIO_OMNI_DEVICE` | Torch device (default `cuda`) |

```
python run.py --model audio_omni --setting native --render-mode t2a \
  --model-arg repo_dir=/code/Audio-Omni \
  --out predictions.json --clips-out clips/
```

### Audex-30B / Audex-2B (`nvidia/Nemotron-Labs-Audex-30B-A3B`, `nvidia/Nemotron-Labs-Audex-2B`) - `audex/`

Self-caption only (no native audio-in edit): `edit()` raises, so run `--setting self-caption`. Has a
TTS mode whose render field is a transcription (words only, one field), so stage-1 speech planning
plans words only. Both sizes share one adapter, selected by the weights directory.

Audex is the worked example of a model that does NOT fit the one-process assumption. Its generation
path (vLLM) and its understanding path (HF transformers) have conflicting dependencies and live in
SEPARATE virtual environments, so a single python process cannot hold both. `audex/adapter.py`
therefore launches each as a resident worker subprocess in its own venv (the thin scripts
`audex/gen_worker.py`, `audex/tts_worker.py` and `audex/understand_worker.py`, which wrap Audex's
own `inference_scripts_vllm` and `inference_scripts_hf`) and talks to them over a JSON-lines
protocol. The TORUS interface is unchanged: run.py still only calls `generate` / `understand` /
`self_caption`. Each worker starts on first use, so a listen-only run never loads the generator.
Output is 16 kHz. Generation keeps the checkpoint's own sampling (text-to-audio: temperature 1.0,
top_k 80, cfg 3.0; TTS: temperature 0.1, top_k 80, cfg 1.5), seed 0; understanding is greedy with a
64-token budget.

| Argument / environment variable | Meaning |
|---|---|
| `model_dir` / `TORUS_AUDEX_MODEL` | REQUIRED. Weights dir (has `checkpoint_folder_audiogen`, `checkpoint_folder_full`, `inference_scripts_vllm`, `inference_scripts_hf`). The name of this directory itself (the final path component, not its parents) selects the reported name: `audex-2b` if it contains `2b`, `audex-30b` if it contains `30b`, otherwise `audex`. |
| `gen_python` / `TORUS_AUDEX_GEN_PYTHON` | REQUIRED. Python of the generation venv (vLLM) |
| `und_python` / `TORUS_AUDEX_UND_PYTHON` | REQUIRED. Python of the understanding venv (HF transformers) |
| `xcodec1` / `TORUS_AUDEX_XCODEC1` | REQUIRED. Path to the xcodec1 weights (generation codec) |
| `gpu_util` / `TORUS_AUDEX_GPU_UTIL` | VLLM `gpu_memory_utilization` of each generation worker (default 0.30) |
| `device` / `TORUS_AUDEX_DEVICE` | Understanding-head device (default `cuda:0`) |
| `greedy` / `TORUS_AUDEX_GREEDY` | `1` greedy understanding decode (default), `0` sampled |
| `cc` / `TORUS_AUDEX_CC` | C compiler handed to the generation workers as `CC`, `CUDAHOSTCXX` and the nvcc `-ccbin` host compiler (default `/usr/bin/gcc-12`) |
| `cxx` / `TORUS_AUDEX_CXX` | C++ compiler handed to the generation workers as `CXX` (default `/usr/bin/g++-12`) |
| `workers_dir` (no env) | Directory holding the three worker scripts (default: `models/audex/`) |
| (no arg) / `AUDEX_HF_BACKEND` | Read by `understand_worker.py`: the `hf_backend` passed to the checkpoint's loader when it accepts one (default `legacy`) |

```
python run.py --model audex --setting self-caption --render-mode t2a \
  --model-arg model_dir=/weights/audex-2b \
  --model-arg gen_python=/venvs/audex-gen/bin/python \
  --model-arg und_python=/venvs/audex-und/bin/python \
  --model-arg xcodec1=/weights/xcodec1 \
  --out predictions.json --clips-out clips/
```

Attribution: all generation and understanding is NVIDIA's Audex; the adapter and the worker scripts
only wrap the model's own inference scripts and bundle no weights or model code. Get the weights and
inference scripts from the NVIDIA model releases on Hugging Face.

### UniAudio-2 (`Dongchao/UniAudio2_ckpt`) - `uniaudio2/`

Self-caption only (no native edit). Has a TTS mode: its InstructTTS path takes the words plus a
style caption, so it is a two-field speech model - the speech planning step (`plan_tts`, at stage 1
and at edit stages) requests both `text` (words) and `caption_text` (style), and
`tts(words, style)` passes both. The t2a self-caption derive stays single-field, since the TTA
path has one caption slot.

Runs as ONE resident worker subprocess in the model's own venv (python 3.10, torch 2.4.1), started
from the model's repo checkout; `uniaudio2/worker.py` wraps the model's own
`multi_task_inference` module (tasks `TTA`, `InstructTTS`, `audio_understanding`). Generation keeps
the model CLI's sampling (temperature 0.9, topk 50, cfg 1.0, 10 codec steps, seed 888);
understanding is greedy (topk 1, seed 0). Output is 24 kHz. The model opens every understanding
reply with a literal `Answer:` tag; the adapter drops it, so the grader sees the letter or the
option text itself. The worker holds the LLM and the codec together, about 30 GB of GPU memory.
The codec also imports `encodec`, which the repo's `pyproject.toml` does not list: `pip install
encodec` into the venv.

| Argument / environment variable | Meaning |
|---|---|
| `ckpt_dir` / `TORUS_UNIAUDIO2_CKPT` | REQUIRED. Weights dir (has `llm_config.yaml`, `llm_ep2.checkpoint`, `ReasoningCodec.checkpoint`) |
| `repo` / `TORUS_UNIAUDIO2_REPO` | REQUIRED. UniAudio-2 repo checkout (has `multi_task_inference.py`) |
| `python` / `TORUS_UNIAUDIO2_PYTHON` | REQUIRED. Python of the UniAudio-2 venv |
| `llm_ckpt` / `TORUS_UNIAUDIO2_LLM` | LLM checkpoint name or path (default `llm_ep2.checkpoint`, resolved inside `ckpt_dir`) |
| `codec_config` / `TORUS_UNIAUDIO2_CODEC_CONFIG` | Codec infer config (default: the repo's `tools/tokenizer/ReasoningCodec_film/infer_config.yaml`); its paths must point into the weights dir |
| `seed` / `TORUS_UNIAUDIO2_SEED` | Generation seed (default 888) |
| `rank` / `TORUS_UNIAUDIO2_RANK` | GPU index for the LLM (default 0) |
| `codec_rank` / `TORUS_UNIAUDIO2_CODEC_RANK` | GPU index for the codec (default: same as `rank`) |
| `workers_dir` (no env) | Directory holding `worker.py` (default: `models/uniaudio2/`) |

```
python run.py --model uniaudio2 --setting self-caption --render-mode t2a \
  --model-arg ckpt_dir=/weights/UniAudio2_ckpt \
  --model-arg repo=/code/UniAudio2 \
  --model-arg python=/venvs/uniaudio2/bin/python \
  --out predictions.json --clips-out clips/
```

Attribution: all generation and understanding is UniAudio-2; the adapter and the worker script only
wrap the model's own inference module and bundle no weights or model code. Get the code from
https://github.com/yangdongchao/UniAudio2 and the weights from `Dongchao/UniAudio2_ckpt` on Hugging
Face.

### Unified-IO 2 (`allenai/uio2-xxl`) - `unified_io2/`

Self-caption only (no native edit). No TTS / speech mode: `tts` returns `NotImplemented`, so speech
tests run in `t2a` render mode.

Runs as ONE resident worker subprocess in the model's own venv (python 3.10, torch 2.4.0);
`unified_io2/worker.py` wraps the model's own `uio2` package
(`TaskRunner.audio_generation` for text-to-audio, the preprocessor plus `TaskRunner.predict_text`
for understanding). Generation keeps the model's sampling (`do_sample`, top_p 0.9, no guidance) with
the RNGs seeded before every call; understanding is greedy with a 64-token budget. Output is a
fixed-length clip of about 4.1 s at 16 kHz.

| Argument / environment variable | Meaning |
|---|---|
| `model_dir` / `TORUS_UIO2_MODEL` | REQUIRED. Weights dir (has `config.json`, `pytorch_model.bin`) |
| `preprocessor` / `TORUS_UIO2_PREPROCESSOR` | REQUIRED. `allenai/uio2-preprocessor` dir (or the hub id) |
| `tokenizer` / `TORUS_UIO2_TOKENIZER` | REQUIRED. Path to the LLaMA `tokenizer.model` file |
| `python` / `TORUS_UIO2_PYTHON` | REQUIRED. Python of the Unified-IO 2 venv |
| `repo` / `TORUS_UIO2_REPO` | Unified-IO 2 repo checkout, put on `PYTHONPATH` (optional if `uio2` is pip-installed in the venv) |
| `seed` / `TORUS_UIO2_SEED` | Generation seed (default 0) |
| `device` / `TORUS_UIO2_DEVICE` | Device (default `cuda`) |
| `workers_dir` (no env) | Directory holding `worker.py` (default: `models/unified_io2/`) |

```
python run.py --model unified_io2 --setting self-caption --render-mode t2a \
  --model-arg model_dir=/weights/uio2-xxl \
  --model-arg preprocessor=/weights/uio2-preprocessor \
  --model-arg tokenizer=/weights/llama_tok/tokenizer.model \
  --model-arg python=/venvs/uio2/bin/python \
  --out predictions.json --clips-out clips/
```

Attribution: all generation and understanding is Unified-IO 2; the adapter and the worker script
only wrap the model's own package and bundle no weights or model code. Get the code from
https://github.com/allenai/unified-io-2.pytorch and the weights from the `allenai` releases on
Hugging Face.

### gpt-audio (OpenAI) - listen-only, `gpt_audio/`

A listener only: `understand()` sends the clip (wav bytes) and the question block to a Chat
Completions endpoint and returns the reply text. It has no generator and no edit op (`generate` and
`edit` raise), so run it with `run.py --listen-only` on clips another system produced. It is the
listener of the Cascaded Baseline (below) and the frontier judge behind UGC_F. Calls are billed per
question. The API key is never written to any output file.

Three ways to reach the model: api.openai.com (the default), any OpenAI-compatible gateway
(`base_url`), or Azure OpenAI (`azure_endpoint`, which switches to the `api-key` header).

| Argument / environment variable | Meaning |
|---|---|
| `model` / `TORUS_GPT_AUDIO_MODEL` | Model id (default `gpt-audio`); also recorded as the adapter's name |
| `api_key` / the variable named by `key_env` | REQUIRED. API key. With an Azure endpoint the fallback variable is `TORUS_GPT_AUDIO_AZURE_KEY` instead. |
| `key_env` (no env) | Name of the environment variable that holds the key (default `OPENAI_API_KEY`) |
| `base_url` / `OPENAI_BASE_URL` | API root (default `https://api.openai.com/v1`). Any other host is sent `max_tokens` in place of `max_completion_tokens`. |
| `azure_endpoint` / `TORUS_GPT_AUDIO_AZURE_ENDPOINT` | Azure OpenAI endpoint, e.g. `https://<resource>.openai.azure.com`; setting it selects Azure |
| `azure_deployment` / `TORUS_GPT_AUDIO_AZURE_DEPLOYMENT` | Azure deployment name (default: the `model` value) |
| `azure_api_version` / `TORUS_GPT_AUDIO_AZURE_API_VERSION` | Azure API version (default `2025-01-01-preview`) |
| `env_file` / `TORUS_GPT_AUDIO_ENV_FILE` | Optional `KEY=VALUE` file holding any of the variables in this table, so keys stay out of the config and the shell (default `~/.config/torus/gpt_audio.env`; a missing file is fine). The real environment wins over the file. |
| `max_tokens` (no env) | Reply token budget (default 16) |
| `temperature` (no env) | Sampling temperature; sent only when set (default: not sent) |
| `system` (no env) | Optional system prompt (default none). Without one gpt-audio sometimes replies that it cannot hear audio. |
| `retries` (no env) | Attempts per question on rate limits and server errors, with backoff (default 6) |
| `timeout` (no env) | Seconds per HTTP request (default 120) |

The published UGC_F numbers were judged through OpenRouter with these args:
`model=openai/gpt-audio`, `base_url=https://openrouter.ai/api/v1`, `key_env=OPENROUTER_API_KEY`,
`max_tokens=8`, `temperature=0`, and the system prompt "You are an expert audio analyst. Answer the
question using ONLY what you hear in the audio provided. Reply with a single option letter and
nothing else." Pass these as `--model-arg` values, for example
`--model-arg base_url=https://openrouter.ai/api/v1 --model-arg model=openai/gpt-audio
--model-arg key_env=OPENROUTER_API_KEY --model-arg max_tokens=8 --model-arg temperature=0`.

### Cascaded Baseline (specialist stack)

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
