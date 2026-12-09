# Audio-Omni

Model: [`HKUSTAudio/Audio-Omni`](https://huggingface.co/HKUSTAudio/Audio-Omni)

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
