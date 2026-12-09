# Audex-30B and Audex-2B

Model: [`nvidia/Nemotron-Labs-Audex-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Audex-30B-A3B), [`nvidia/Nemotron-Labs-Audex-2B`](https://huggingface.co/nvidia/Nemotron-Labs-Audex-2B)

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
