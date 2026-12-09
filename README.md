<div align="center">
  <img src="https://torus-benchmark.github.io/assets/torus_main.png" alt="TORUS: Test of Rendering-Understanding Self-Coherence" width="300">
</div>

## TORUS: A Unified Closed-Loop Benchmark for Unified Audio Models

[![Project Page](https://img.shields.io/badge/Project_Page-6A4CB8?style=for-the-badge)](https://torus-benchmark.github.io) [![Paper](https://img.shields.io/badge/arXiv-2607.28896-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.28896) [![Dataset](https://img.shields.io/badge/HF_Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/CentificAIResearch/torus)

<div align="center">

**Can a model understand the audio it just generated?**

🎧 [Listen to samples on the project page](https://torus-benchmark.github.io) · 🤗 [Get the tests and every generated clip on Hugging Face](https://huggingface.co/datasets/CentificAIResearch/torus)

</div>

This repository holds the code for **TORUS** (Test of Rendering-Understanding Self-Coherence), a
closed-loop benchmark for unified audio models. A single model that both generates and understands
audio produces a three-stage audio chain for each test, then answers six-option multiple-choice
questions about its OWN clips. TORUS measures understanding-generation self-coherence: does the
model agree with the audio it just made?

<div align="center">
  <img src="https://torus-benchmark.github.io/assets/figs/teaser.webp" alt="Isolated benchmarks score understanding, generation and editing separately; TORUS closes the loop" width="720">
</div>

**In one line:** 117 three-stage tests and 1,053 questions across speech, sound and music, each
answered by the model about the audio it generated or edited itself.

### How a test works

Each test has three stages: the model **generates** a clip from a prompt, **edits** an earlier
clip, then applies a **counterfactual edit** (a change whose outcome the prompt does not state).
After each stage the model answers three questions about the clip it just produced. Options are
lettered A to F, so chance is 1/6 (16.7%).

<div align="center">
  <img src="https://torus-benchmark.github.io/assets/figs/eval_pipeline.webp" alt="One TORUS test: a render phase and an evaluate phase at each of the generation, edit and counterfactual edit stages" width="760">
</div>

### Coverage

| Audio type | Tests | Questions |
|---|---|---|
| 🗣️ **Speech** | 39 | 351 |
| 🔊 **Sound** | 39 | 351 |
| 🎵 **Music** | 39 | 351 |

| Task family | Share of questions | Tasks |
|---|---|---|
| **A** Scene composition, sources & preservation | 16.2% | Source addition, Source substitution, Source subtraction |
| **B** Physical causality, materials & forces | 15.4% | Material outcome, Suppressed default, Force magnitude |
| **C** Scene acoustics, channel & placement | 18.8% | Channel transfer, Prominence balance, Source motion, Selective channel |
| **D** Temporal structure, order & count | 28.2% | Count integrity, Event order, Intensity trajectory, Duration tempo, Synchronization |
| **E** Interaction dynamics, intent & delivery | 21.4% | Conversational repair, Prosody delivery, Speaker continuity, Reaction significance, Affective congruence, Lexical substitution |

| Audio domain | Tests | Questions |
|---|---|---|
| Home and living space | 21 | 189 |
| Live performance | 17 | 153 |
| Studio and rehearsal | 17 | 153 |
| Office and institution | 15 | 135 |
| Street and transport | 14 | 126 |
| Crowd and venue | 12 | 108 |
| Workshop and machinery | 11 | 99 |
| Outdoors and nature | 10 | 90 |

### Where to start

- **Check your install in seconds:** [Check your install](#check-your-install-no-weights-needed) runs the whole pipeline on CPU with a placeholder model, no weights needed.
- **Run a baseline:** [Run a model](#run-a-model) and [`models/README.md`](models/README.md) cover Audio-Omni, Audex, UniAudio-2, Unified-IO 2 and gpt-audio.
- **Evaluate your own model:** [Add your own model](#add-your-own-model) is a copy of one folder and four methods.
- **Explore without running anything:** the [Hugging Face dataset](https://huggingface.co/datasets/CentificAIResearch/torus) has the tests and the audio every system in the paper generated.

> **Research code.** This is the code as it was run for the paper. The baselines need a large GPU
> and their own environments, and gpt-audio needs an API key; `models/README.md` says what each one
> needs. Start with the install check, which needs neither.

## Repository layout

```
run.py              run a model over the tests: the 3-stage chain, then its answers
eval/               score a predictions file (score.py), reply parser (answer.py),
                    dataset loader (schema.py), test download (fetch.py), audio metrics (metrics/)
models/             one shared file (base.py) and one directory per model adapter
data/               the tests, downloaded by `python -m eval.fetch` (not stored in this repo)
```

## Install

```
pip install -r requirements.txt
```

This is all that running a model and scoring coherence needs (numpy, soundfile, tqdm; Python 3.10
or newer). Model weights and each model's own dependencies are installed separately, per model:
see `models/README.md`. The optional audio metrics have their own list, `requirements-metrics.txt`.

## Get the tests

The tests are published as a Hugging Face dataset,
[`CentificAIResearch/torus`](https://huggingface.co/datasets/CentificAIResearch/torus). Download
them once:

```
python -m eval.fetch
```

This writes `data/torus-meta.json` (one row per question), `data/provenance.json` and
`data/dataset_info.json` (counts and checksum), and verifies the checksum. If the dataset is
private or gated for you, set `HF_TOKEN` first.

The same dataset also holds the audio every evaluated system generated, under
`inference/<system>/<test_id>/s<stage>.wav`. You do not need it to run your own model.

## Check your install (no weights needed)

`models/example_model/` is a complete placeholder adapter (it returns silence and always answers
"A"), so the whole pipeline can be exercised on CPU in a few seconds:

```
python run.py --model example_model --setting self-caption --render-mode t2a \
  --out predictions.json --clips-out clips/ --tests torus-sound-001,torus-speech-001
python -m eval.score --predictions predictions.json --output_dir results/ --only-answered-tests
```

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
  weight paths; every adapter's arguments are listed in `models/README.md`.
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

## Score

```
python -m eval.score --predictions predictions.json --output_dir results/
```

Coherence needs only the predictions file. Each reply is resolved to a letter by `eval/answer.py`
and compared with the key. The report gives an overall rate and rates by audio type, family, task,
domain, stage and question type, each with a 95% interval from a bootstrap over tests. Outputs:
`per_question.jsonl`, `summary.json` and `taxonomy.json` in `--output_dir`.

All 1,053 questions are scored. A question with no answer, or a reply that cannot be resolved to
one option, counts as wrong; it is never dropped. `--only-answered-tests` scores just the tests
present in the predictions file, for a partial run.

A note on chance: the correct answer is not spread perfectly evenly over the six letters (A is
correct 207 times, B 154), so a model that always answers one letter scores between 14.6% and
19.7%, not exactly 16.7%.

### Optional audio metrics

```
pip install -r requirements-metrics.txt
python -m eval.score --predictions predictions.json --output_dir results/ \
  --metrics wer,cm,pq,kl,fad --gold-dir /path/to/inference/cascaded
```

- `wer`: word error rate on speech stages (Whisper large-v3 against the hidden transcript). A
  leading "please call stella", the voice-reference line some speech generators repeat, is
  stripped before scoring.
- `cm`: correct-modality rate (the top CLAP label against the clip's audio type).
- `pq`: production quality, 1 to 10 (audiobox-aesthetics).
- `kl`: PaSST AudioSet-tag KL divergence against the matching reference clip.
- `fad`: Frechet audio distance (VGGish) against the reference set.

`kl` and `fad` need reference clips, passed with `--gold-dir` in the same layout as generated
clips, `{test_id}/s{stage}.wav`. The paper uses the Cascaded Baseline clips, which are in the
dataset under `inference/cascaded/`. Clip paths in the predictions file are absolute; if the clips
folder has moved, pass its new location with `--clips-root`.

## Add your own model

A model is wrapped in a small adapter under `models/`. The scoring code never imports a model, and
there is nothing to register: `run.py --model my_model` imports `models/my_model/`.

1. Copy the template:

   ```
   cp -r models/example_model models/my_model
   ```

2. In `models/my_model/adapter.py`, replace the placeholders with calls to your model:

   - `generate(prompt) -> wav`: text-to-audio. Also renders the derived prompt in the
     self-caption chain.
   - `understand(question_block, wav) -> text`: answer one lettered question about a clip and
     return the reply. A single letter is ideal.
   - `edit(prompt, source_wav, edit_type, source, target) -> wav`: native audio-in edit. If your
     model has none, leave it raising `NotImplementedError` and run with `--setting self-caption`.
   - `tts(words, style=None) -> wav` and `plan_tts(...)`: only if your model has a speech mode.

   Load weights and import heavy dependencies inside `__init__` or the methods, so that
   `import models.my_model` works without torch. The model must only ever see the stage prompt
   (and the edit fields at an edit stage) and the lettered options: never pass it the hidden
   fields listed in `SCHEMA.md`.

3. Run and score it exactly like a baseline.

`models/README.md` has the full contract, the shared prompt wording every adapter reuses, and the
setup of each baseline in the paper.

## Baselines

| Model | Adapter | Edit setting | Speech mode |
|---|---|---|---|
| Audio-Omni | `audio_omni` | Native | Yes |
| Audex-30B, Audex-2B | `audex` | Self-caption | Yes |
| UniAudio-2 | `uniaudio2` | Self-caption | Yes |
| Unified-IO 2 | `unified_io2` | Self-caption | No |
| gpt-audio (listener only) | `gpt_audio` | Not applicable | Not applicable |

The Cascaded Baseline pairs a stack of specialist generators (TangoFlux, ACE-Step,
Step-Audio-EditX, MMEdit) with gpt-audio as the listener. Its generation stack has no adapter in
this repository; its clips are provided in the dataset under `inference/cascaded/`.

## Dataset

One row per question in `data/torus-meta.json`; the columns are documented in `SCHEMA.md`.
Per-option rationales and gate reasons are in `data/provenance.json`. Options are stored in the
order they are shown, A to F. The fields `reference_spec`, `transcript`, `option_types` and
`answer_index` are ground truth for scoring and are never shown to a model.

## Citation

```bibtex
@misc{bhosale2026torustestrenderingunderstandingselfcoherence,
      title={TORUS: A Test of Rendering-Understanding Self-Coherence for Unified Audio Models},
      author={Aryan Vijay Bhosale and Harshit Rajgarhia and Abhishek Mukherji and Dinesh Manocha},
      year={2026},
      eprint={2607.28896},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2607.28896},
}
```

## License

The code in this repository and the TORUS test set are released under the [MIT License](LICENSE).
Some parts come from other projects and keep their own licenses: the models the adapters call, the
audio those models generated (published with the dataset under `inference/`), and the tools behind
the optional metrics. [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists every one of them.
Several of the models are under non-commercial or research-only terms. Models, datasets and tools
you download when running the benchmark keep their own licenses; check the license of each artifact
you use.
