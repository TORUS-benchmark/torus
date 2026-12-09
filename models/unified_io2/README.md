# Unified-IO 2

Model: [`allenai/uio2-xxl`](https://huggingface.co/allenai/uio2-xxl)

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
