# Third-party notices

TORUS (this code and the test set: prompts, questions, options and metadata) is released under the
MIT License, see `LICENSE`. The parts below come from other projects and keep their own licenses.
Check the license of each model, tool or clip you use.

## Models the adapters call

No model code or weights are included in this repository. An adapter in `models/` only calls a
model that you install yourself, and that model's license governs its use. The audio that these
models generated for the paper is published with the dataset under `inference/<system>/`; the terms
of the model that produced a clip apply to how that clip may be used.

| Model | Used as | Terms stated by the authors | Source |
|---|---|---|---|
| Audio-Omni | `audio_omni`, clips in `inference/audio-omni` | CC BY-NC 4.0, research use only | https://github.com/HKUSTAudio/Audio-Omni |
| NVIDIA Audex 30B and 2B | `audex`, clips in `inference/audex-30b`, `inference/audex-2b` | NVIDIA OneWay Noncommercial License, research or evaluation only | https://huggingface.co/nvidia/Nemotron-Labs-Audex-30B-A3B , https://huggingface.co/nvidia/Nemotron-Labs-Audex-2B |
| UniAudio-2 | `uniaudio2`, clips in `inference/uniaudio-2` | MIT for the code repository; see the model card for the weights | https://huggingface.co/Dongchao/UniAudio2_ckpt |
| Unified-IO 2 | `unified_io2`, clips in `inference/unified-io-2` | Apache 2.0 for the code repository; see the model card for the weights | https://huggingface.co/allenai/uio2-xxl |
| TangoFlux | Cascaded Baseline, sound generation (`inference/cascaded`) | non-commercial research use only | https://huggingface.co/declare-lab/TangoFlux |
| ACE-Step v1 3.5B | Cascaded Baseline, music generation | Apache 2.0 | https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B |
| Step-Audio-EditX | Cascaded Baseline, speech generation and editing | Apache 2.0 | https://huggingface.co/stepfun-ai/Step-Audio-EditX |
| MMEdit | Cascaded Baseline, sound and music editing | Apache 2.0 | https://huggingface.co/CocoBro/MMEdit |
| gpt-audio | `gpt_audio` (listener, called through an API) | the API provider's terms of service | https://platform.openai.com/docs/models |

The Audio-Omni and Audex model cards also name components with their own terms (Qwen models and the
XCodec codec). The terms above are as stated in each project's license file or model card when this
list was written; the upstream source is authoritative.

## Tools used by the optional audio metrics

These are installed by you from `requirements-metrics.txt` and are not included here. Each keeps
its own license.

| Metric | Tool | Source |
|---|---|---|
| `wer` | Whisper large-v3, jiwer | https://github.com/openai/whisper , https://github.com/jitsi/jiwer |
| `cm` | CLAP (`laion/clap-htsat-unfused`) | https://huggingface.co/laion/clap-htsat-unfused |
| `kl` | PaSST (`hear21passt`) | https://github.com/kkoutini/passt_hear21 |
| `fad` | `frechet-audio-distance` with VGGish embeddings | https://github.com/gudgud96/frechet-audio-distance |
| `pq` | `audiobox-aesthetics` | https://github.com/facebookresearch/audiobox-aesthetics |
