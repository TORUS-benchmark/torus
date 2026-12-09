#!/usr/bin/env python3
"""Audex text-to-audio generation worker (resident subprocess).

Loads the vLLM audiogen model + xcodec ONCE, then serves one-caption generation requests over
a JSON-lines protocol. Launched by models/audex/adapter.py in the model's generation venv, from
the model's own `inference_scripts_vllm/audiogen_scripts` directory so its local imports
(vllm_cfg_patch, tta_rvq_*) resolve. Loading once avoids a vLLM cold boot per stage.

This is thin glue: all generation logic is NVIDIA Nemotron Audex's own
`run_audio_gen_vllm_rvq_logit_mask.run_tta`, which this worker mirrors call-for-call. Install the
model and its inference scripts from https://huggingface.co/nvidia/Nemotron-Labs-Audex-30B-A3B (or
the 2B release). No weights or model code are bundled with TORUS.

Protocol: read one JSON per line: {"caption": str, "utt_id": str, "output_dir": str}
          write one JSON per line: {"ok": bool, "wav": "<path>", "err": "<msg>"}
A line == "QUIT" shuts down.
"""
import argparse, json, os, sys
from pathlib import Path
import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--xcodec1-path", default=os.environ.get("XCODEC1_PATH"))
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    # Audex generation keeps the checkpoint's recommended sampling (temp 1.0, top_k 80):
    # greedy-decoding an audio-token LM is a known route to degenerate output, so the
    # determinism lever here is the seed, not the temperature.
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-fd", type=int, required=True, help="fd for JSON protocol (model noise stays on stdout)")
    a = ap.parse_args()
    proto = os.fdopen(a.out_fd, "w")

    sys.path.insert(0, os.getcwd())  # cwd is audiogen_scripts (set via Popen cwd), not on path
    import run_audio_gen_vllm_rvq_logit_mask as G

    # args namespace = the upstream script's argparse defaults for its tta task, with strict RVQ
    # phase masking on and the paths, seed and GPU share from this worker's own arguments
    args = argparse.Namespace(
        task="tta", model_path=a.model_path, caption=None, dataset_path=None,
        transcription=None, utt_id="sample", overwrite=True, output_dir="./out",
        tensor_parallel_size=1, temperature=1.0, top_p=1.0, top_k=80, max_tokens=2048,
        seed=a.seed, cfg_scale=3.0, cfg_pairs_per_batch=0, fp16=False,
        gpu_memory_utilization=a.gpu_memory_utilization, start_idx=-1, end_idx=-1,
        strict_rvq_phase=True, max_tta_codec_tokens=G.MAX_TTA_CODEC_TOKENS,
        xcodec1_path=a.xcodec1_path,
    )
    G.require_xcodec1_path(args.xcodec1_path)
    use_cfg = args.cfg_scale > 1.0
    strict = args.strict_rvq_phase

    model = G.build_tta_llm(args, use_cfg, strict)
    tokenizer = model.get_tokenizer()
    token_maps = G.build_codec_token_maps(tokenizer)
    phase_extra, stop_token_id = None, None
    if strict:
        phase_token_ids, start_tid, end_tid = G.build_tta_phase_token_ids(token_maps)
        phase_extra = {"phase_token_ids": phase_token_ids, "start_tid": start_tid,
                       "end_tid": end_tid, "codec_cap": args.max_tta_codec_tokens,
                       "start_in_prompt": G.TTA_AUDIOGEN_START_IN_PROMPT}
        stop_token_id = end_tid
    codec = G.load_xcodec1(args.xcodec1_path)
    blank_dur = G.MAX_TTA_FRAMES / G.CODEC_FPS
    target_samples = int(blank_dur * 16000)

    def gen_one(caption, utt_id, output_dir):
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        sample = G.build_tta_sample(caption, utt_id)
        uid = sample["utt_id"]
        prompts, sp_list = G.build_tta_prompts_and_params(
            [sample], tokenizer, args, use_cfg, phase_extra, stop_token_id)
        streams = G.generate_tta_codec_streams(model, prompts, sp_list, 1, args, use_cfg)
        tokens = G.extract_audio_codec_ids_from_tokens(
            streams[0], token_maps, strict=strict,
            start_in_prompt=G.TTA_AUDIOGEN_START_IN_PROMPT)
        wav_path = out / f"{uid}.wav"
        if not tokens:
            G.write_blank_wav(wav_path, blank_dur); return str(wav_path)
        waveform = G.decode_xcodec1(codec, tokens)
        if waveform is None:
            G.write_blank_wav(wav_path, blank_dur); return str(wav_path)
        waveform = G.pad_or_trim(waveform, target_samples)
        sf.write(str(wav_path), waveform, 16000)
        return str(wav_path)

    sys.stderr.write("[gen_worker] READY\n"); sys.stderr.flush()
    proto.write(json.dumps({"ready": True}) + "\n"); proto.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        try:
            req = json.loads(line)
            wav = gen_one(req["caption"], req["utt_id"], req["output_dir"])
            proto.write(json.dumps({"ok": True, "wav": wav}) + "\n"); proto.flush()
        except Exception as e:
            import traceback; traceback.print_exc(file=sys.stderr)
            proto.write(json.dumps({"ok": False, "err": str(e)[:300]}) + "\n"); proto.flush()


if __name__ == "__main__":
    main()
