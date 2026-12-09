#!/usr/bin/env python3
"""Unified-IO 2 resident worker: text-to-audio and audio understanding in one process.

Loads the model, the preprocessor and the task runner ONCE, then serves requests over a JSON-lines
protocol. Launched by models/unified_io2/adapter.py with the Unified-IO 2 venv python (python
3.10: the `uio2` package uses mutable dataclass defaults that 3.11+ rejects).

This is thin glue: all model logic is Unified-IO 2's own `uio2` package, called through its
`TaskRunner`:
  generation     TaskRunner.audio_generation(text). Its defaults are kept: the caption is wrapped
                 in one of the model's "Audio_Generation" prompt templates, then sampled with
                 do_sample=True, top_p 0.9, guidance_scale 0. Output is the model's fixed-length
                 spectrogram (about 4.1 s) vocoded by its bundled HiFi-GAN at 16 kHz.
  understanding  the generic audio+text -> text path that TaskRunner.audio_captioning uses, with
                 the question as the text input: preprocessor(text_inputs, audio_inputs,
                 target_modality="text") then TaskRunner.predict_text(batch, max_tokens=64) with
                 no sampling arguments, which is greedy.
Install the code from https://github.com/allenai/unified-io-2.pytorch and the weights from
https://huggingface.co/allenai/uio2-xxl (plus allenai/uio2-preprocessor and the LLaMA
tokenizer.model). No weights or model code are bundled with TORUS.

Unified-IO 2 generation is stochastic and unseeded upstream: both the sampled tokens and the
randomly drawn prompt template vary run to run. The python, numpy and torch RNGs are therefore
re-seeded immediately before every generation call, which pins both without changing the model's
intended sampling.

Protocol: read one JSON per line:
  {"op": "generate",   "text": str, "out": "<wav path>"}       -> {"ok": true, "wav": "<path>"}
  {"op": "understand", "question": str, "wav": "<path>" or null} -> {"ok": true, "text": "<reply>"}
On failure: {"ok": false, "err": "<msg>"}. A line == "QUIT" shuts down.
"""
import argparse, json, os, random, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="dir with config.json + pytorch_model.bin")
    ap.add_argument("--preprocessor", required=True, help="uio2-preprocessor dir or hub id")
    ap.add_argument("--tokenizer", required=True, help="path to the LLaMA tokenizer.model")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=64)   # answer budget, equal across baselines
    ap.add_argument("--out-fd", type=int, required=True,
                    help="fd for JSON protocol (model noise stays on stdout)")
    a = ap.parse_args()
    proto = os.fdopen(a.out_fd, "w")

    import numpy as np
    import soundfile as sf
    import torch

    # uio2's preprocessing imports tensorflow, which by default reserves all free GPU memory for
    # itself. It only does CPU work here, so keep it off the GPU. torch must be imported FIRST:
    # with tensorflow loaded ahead of it the worker dies without a traceback at model load.
    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    from uio2.config import Config
    from uio2.model import UnifiedIOModel
    from uio2.preprocessing import UnifiedIOPreprocessor
    from uio2.runner import TaskRunner

    # Build from config.json and load the .bin state dict: the single-file hub mixin behind
    # from_pretrained wants safetensors, and the xxl release ships pytorch_model.bin.
    with open(os.path.join(a.model_path, "config.json")) as f:
        model = UnifiedIOModel(Config.from_dict(json.load(f)))
    sd = torch.load(os.path.join(a.model_path, "pytorch_model.bin"), map_location="cpu")
    model.load_state_dict(sd, strict=False)
    del sd
    model = model.to(a.device).eval()
    prep = UnifiedIOPreprocessor.from_pretrained(a.preprocessor, tokenizer=a.tokenizer)
    runner = TaskRunner(model, prep)

    def generate(text, out):
        random.seed(a.seed); np.random.seed(a.seed)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        wav = np.asarray(runner.audio_generation(text)).squeeze()
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        sf.write(out, wav, 16000)
        return out

    def understand(question, wav):
        if wav:
            batch = prep(text_inputs=question, audio_inputs=wav, target_modality="text")
        else:
            batch = prep(text_inputs=question, target_modality="text")   # text only, no clip
        return runner.predict_text(batch, max_tokens=a.max_tokens)

    sys.stderr.write("[unified_io2_worker] READY\n"); sys.stderr.flush()
    proto.write(json.dumps({"ready": True}) + "\n"); proto.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        try:
            req = json.loads(line)
            if req["op"] == "generate":
                r = {"ok": True, "wav": generate(req["text"], req["out"])}
            elif req["op"] == "understand":
                r = {"ok": True, "text": understand(req["question"], req.get("wav")) or ""}
            else:
                raise ValueError(f"unknown op {req['op']!r}")
            proto.write(json.dumps(r) + "\n"); proto.flush()
        except Exception as e:
            import traceback; traceback.print_exc(file=sys.stderr)
            proto.write(json.dumps({"ok": False, "err": str(e)[:300]}) + "\n"); proto.flush()


if __name__ == "__main__":
    main()
