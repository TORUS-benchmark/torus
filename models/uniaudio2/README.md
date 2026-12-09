# UniAudio-2

Model: [`Dongchao/UniAudio2_ckpt`](https://huggingface.co/Dongchao/UniAudio2_ckpt)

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
