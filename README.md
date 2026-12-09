<div align="center">
  <img src="https://torus-benchmark.github.io/assets/torus_logo.png" alt="TORUS: A Unified Closed-Loop Benchmark for Unified Audio Models" width="200">
</div>

## TORUS: A Unified Closed-Loop Benchmark for Unified Audio Models

[![Project Page](https://img.shields.io/badge/Project_Page-6A4CB8?style=for-the-badge)](https://torus-benchmark.github.io) [![Paper](https://img.shields.io/badge/arXiv-2607.28896-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.28896) [![Dataset](https://img.shields.io/badge/HF_Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/CentificAIResearch/torus) [![Venue](https://img.shields.io/badge/SALMA_@_EMNLP_2026-Accepted-2E7D32?style=for-the-badge)](https://salma-workshop.github.io/salma-2026/program/)

<div align="center">

**Can a model understand the audio it just generated?**

Accepted at the [Speech and Audio Language Models Workshop (SALMA 2026)](https://salma-workshop.github.io/salma-2026/), co-located with EMNLP 2026.

🎧 [Listen to samples on the project page](https://torus-benchmark.github.io) · 🤗 [Get the tests and every generated clip on Hugging Face](https://huggingface.co/datasets/CentificAIResearch/torus)

</div>

This repository holds the code for **TORUS: A Unified Closed-Loop Benchmark for Unified Audio
Models**. A single model that both generates and understands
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

## Quickstart

```
pip install -r requirements.txt     # numpy, soundfile, tqdm (Python 3.10 or newer)
python -m eval.fetch                # download the tests from Hugging Face into data/

# Check the install on CPU with the placeholder model (no weights needed)
python run.py --model example_model --setting self-caption --render-mode t2a \
  --out predictions.json --clips-out clips/ --tests torus-sound-001,torus-speech-001
python -m eval.score --predictions predictions.json --output_dir results/ --only-answered-tests
```

## Where to go next

| I want to... | Read |
|---|---|
| Run a baseline, or add my own model | [`models/README.md`](models/README.md) |
| Score a run, or add the audio metrics | [`eval/README.md`](eval/README.md) |
| Understand the test columns and coverage | [`SCHEMA.md`](SCHEMA.md) |
| Browse the tests and every generated clip | [Hugging Face dataset](https://huggingface.co/datasets/CentificAIResearch/torus) |

```
run.py     run a model over the tests: the three-stage chain, then its answers
eval/      scoring, reply parsing, test download and the optional audio metrics
models/    one shared interface file and one folder per model adapter
```

> **Research code.** This is the code as it was run for the paper. The baselines need a large GPU
> and their own environments, and gpt-audio needs an API key; `models/README.md` says what each one
> needs. Start with the quickstart, which needs neither.

## Citation

```bibtex
@misc{bhosale2026torustestrenderingunderstandingselfcoherence,
      title={TORUS: A Unified Closed-Loop Benchmark for Unified Audio Models},
      author={Aryan Vijay Bhosale and Harshit Rajgarhia and Abhishek Mukherji and Dinesh Manocha},
      year={2026},
      eprint={2607.28896},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2607.28896},
      note={Presented at the Speech and Audio Language Models Workshop (SALMA 2026), co-located with EMNLP 2026},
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
