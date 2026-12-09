#!/usr/bin/env python3
"""Audex text-to-speech worker (resident subprocess), the speech counterpart of gen_worker.py.

Speech stages go to the model's text-to-SPEECH path instead of text-to-audio: sent through
text-to-audio, a spoken line comes out as babble rather than intelligible words.

Loads the vLLM model and the speech decoder ONCE, then serves one-utterance requests over a
JSON-lines protocol. Launched by models/audex/adapter.py in the model's generation venv, from the
model's own `inference_scripts_vllm/audiogen_scripts` directory. Upstream ships `run_tts` (in
run_audio_gen_vllm_rvq_logit_mask), but it builds and tears down vLLM inside every call, a cold
boot per speech stage. This worker mirrors run_tts call for call, load-once, the way gen_worker.py
mirrors run_tta.

THE SAMPLING SETTINGS ARE THE CHECKPOINT'S OWN TTS DEFAULTS, not the TTA ones: temperature 0.1,
top_k 80, cfg_scale 1.5 (parse_args in run_audio_gen_vllm_rvq_logit_mask). They differ from TTA's
1.0 / 80 / 3.0, and carrying the TTA numbers over would run the model off-recipe on its own speech
path. The seed is set here, for determinism.

Protocol: read one JSON per line: {"transcription": str, "utt_id": str, "output_dir": str}
          write one JSON per line: {"ok": bool, "wav": "<path>", "err": "<msg>"}
A line == "QUIT" shuts down.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.1)   # checkpoint TTS default
    ap.add_argument("--top-k", type=int, default=80)            # checkpoint TTS default
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--cfg-scale", type=float, default=1.5)     # checkpoint TTS default
    ap.add_argument("--max-tokens", type=int, default=2400)
    ap.add_argument("--out-fd", type=int, required=True,
                    help="fd for JSON protocol (model noise stays on stdout)")
    a = ap.parse_args()
    proto = os.fdopen(a.out_fd, "w")

    sys.path.insert(0, os.getcwd())      # cwd is audiogen_scripts, set via Popen cwd
    import torch
    import run_audio_gen_vllm_rvq_logit_mask as G
    from vllm import LLM, SamplingParams

    use_cfg = a.cfg_scale > 1.0
    llm_kwargs = dict(dtype=torch.bfloat16, tensor_parallel_size=1, trust_remote_code=True,
                      enable_prefix_caching=True, enforce_eager=False,
                      max_model_len=max(4096, a.max_tokens + 1024),
                      gpu_memory_utilization=a.gpu_memory_utilization)
    if use_cfg:
        from vllm_cfg_patch import apply_cfg_patches
        apply_cfg_patches()
        from cfg_logits_processor import CFGLogitsProcessor
        llm_kwargs["logits_processors"] = [CFGLogitsProcessor]
        llm_kwargs["enable_prefix_caching"] = False

    model = LLM(a.model_path, **llm_kwargs)
    tokenizer = model.get_tokenizer()
    token_maps = G.build_codec_token_maps(tokenizer)
    decoder = G.load_audex_speech_decoder()
    blank_dur = G.MIN_TTS_FRAMES / G.CODEC_FPS
    min_samples = int(blank_dur * 16000)

    base_params = dict(temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed,
                       stop=["<speechgen_end>"])
    if 0.0 < a.top_p < 1.0:
        base_params["top_p"] = a.top_p
    if a.top_k > 0:
        base_params["top_k"] = a.top_k

    def gen_one(transcription, utt_id, output_dir, style=None):
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        # `style` is accepted but should be None for Audex: build_tts_prompt is a fixed template
        # and run_tts never reads --caption, so there is no conditioning channel here. A caller
        # that wants a style must fold it into `transcription` itself; the TORUS adapter never
        # sends one.
        if style:
            transcription = f"{style} {transcription}"
        sample = G.build_tts_sample(transcription, utt_id)
        uid = sample["utt_id"]
        wav_path = out / f"{uid}.wav"
        if use_cfg:
            cond_text = G.build_tts_prompt(sample["transcription"])
            uncond_text = G.build_tts_null_prompt(cond_text, tokenizer)
            cond_ids, uncond_ids = G.tokenize_cfg_pair(cond_text, uncond_text, tokenizer)
            prompts = [{"prompt_token_ids": cond_ids}, {"prompt_token_ids": uncond_ids}]
            sp = [SamplingParams(**base_params, extra_args={
                      "cfg_scale": a.cfg_scale, "cfg_role": r, "cfg_pair_id": "pair_0"})
                  for r in ("cond", "uncond")]
        else:
            prompts = [G.build_tts_prompt(sample["transcription"])]
            sp = [SamplingParams(**base_params)]
        outputs = model.generate(prompts, sp)
        codes = G.extract_speech_codec_ids_from_tokens(
            list(outputs[0].outputs[0].token_ids), token_maps)
        if not codes:
            G.write_blank_wav(wav_path, blank_dur); return str(wav_path)
        waveform = G.decode_tts_audex_speech(decoder, codes)
        if waveform is None:
            G.write_blank_wav(wav_path, blank_dur); return str(wav_path)
        if len(waveform) < min_samples:
            waveform = np.pad(waveform, (0, min_samples - len(waveform)))
        sf.write(str(wav_path), waveform, 16000)
        return str(wav_path)

    sys.stderr.write("[tts_worker] READY\n"); sys.stderr.flush()
    proto.write(json.dumps({"ready": True}) + "\n"); proto.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        try:
            req = json.loads(line)
            wav = gen_one(req["transcription"], req["utt_id"], req["output_dir"],
                          style=req.get("style"))
            proto.write(json.dumps({"ok": True, "wav": wav}) + "\n"); proto.flush()
        except Exception as e:
            import traceback; traceback.print_exc(file=sys.stderr)
            proto.write(json.dumps({"ok": False, "err": str(e)[:300]}) + "\n"); proto.flush()


if __name__ == "__main__":
    main()
