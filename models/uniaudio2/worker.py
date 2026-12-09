#!/usr/bin/env python3
"""UniAudio-2 resident worker: text-to-audio, InstructTTS and audio understanding in one process.

Loads the UniAudio-2 LLM and its ReasoningCodec ONCE, then serves requests over a JSON-lines
protocol. Launched by models/uniaudio2/adapter.py with the UniAudio-2 venv python, from the
UniAudio-2 repo checkout (cwd), so the repo's relative paths (tools/tokenizer/..., prompts/...)
and its imports resolve. The stock CLI reloads the 29 GB LLM on every call, which a per-stage adapter
cannot afford.

This is thin glue: all model logic is UniAudio-2's own `multi_task_inference` module, which this
worker mirrors call-for-call:
  generation     run_generation_stage1 (Generator.generate_audio / generate_instruct_tts) then
                 run_generation_stage2 (codec.detokenize_no_reason, torchaudio.save at
                 codec.sample_rate = 24 kHz)
  understanding  _encode_audio_to_tokens (codec.tokenize) then run_understanding's
                 audio_understanding branch (Generator.generate_answer)
Install the code from https://github.com/yangdongchao/UniAudio2 and the weights from
https://huggingface.co/Dongchao/UniAudio2_ckpt. No weights or model code are bundled with TORUS.

Decode settings:
  generation     the CLI defaults: temperature 0.9, topk 50, cfg_scale 1.0 with use_cfg False,
                 codec_steps 10 (the repo's test.sh value), seed 888 (the CLI default). Greedy
                 decoding an audio-token LM degenerates, so the determinism lever is the seed.
  understanding  greedy: topk 1 (temperature is inert at topk 1), cfg_scale 1.0, seed 0.

Two things differ from a one-shot CLI call, both for reproducibility. The torch RNG is re-seeded
before EVERY request (the CLI seeds once per process, so a clip would otherwise depend on how
many requests came before it), and the task prompt for each task is drawn once at start-up from
a seeded python RNG (the CLI draws it with an unseeded random.choice).

Protocol: read one JSON per line:
  {"op": "generate",   "task": "TTA" | "InstructTTS", "text": str, "caption": str or null,
   "out": "<wav path>"}                              -> {"ok": true, "wav": "<path>"}
  {"op": "understand", "question": str, "wav": "<path>"}  -> {"ok": true, "text": "<reply>"}
On failure: {"ok": false, "err": "<msg>"}. A line == "QUIT" shuts down.
"""
import argparse, contextlib, io, json, os, random, sys

GEN_TASKS = ("TTA", "InstructTTS")
UND_TASK = "audio_understanding"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True, help="dir holding llm_config.yaml and checkpoints")
    ap.add_argument("--llm-ckpt", required=True, help="LLM checkpoint path (llm_ep2.checkpoint)")
    ap.add_argument("--codec-ckpt", required=True, help="ReasoningCodec.checkpoint path")
    ap.add_argument("--codec-config", default="tools/tokenizer/ReasoningCodec_film/infer_config.yaml")
    ap.add_argument("--text-tokenizer", default="tools/tokenizer/Text2ID/llama3_2_tokenizer")
    ap.add_argument("--prompt-json", default="prompts/audio_tasks_prompts.json")
    ap.add_argument("--codec-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=888)          # generation seed (CLI default)
    ap.add_argument("--und-seed", type=int, default=0)        # understanding seed
    ap.add_argument("--temperature", type=float, default=0.9)  # generation (CLI default)
    ap.add_argument("--topk", type=int, default=50)            # generation (CLI default)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=0, help="GPU index for the LLM")
    ap.add_argument("--codec-rank", type=int, default=None, help="GPU index for the codec")
    ap.add_argument("--out-fd", type=int, required=True,
                    help="fd for JSON protocol (model noise stays on stdout)")
    a = ap.parse_args()
    proto = os.fdopen(a.out_fd, "w")

    sys.path.insert(0, os.getcwd())      # cwd is the UniAudio-2 repo, set via Popen cwd
    import torch
    import torchaudio
    import multi_task_inference as M

    # the namespace multi_task_inference's helpers read, same fields as its CLI
    args = argparse.Namespace(
        task=UND_TASK, rank=a.rank, seed=a.seed, exp_dir="./",
        llm_train_config=os.path.join(a.ckpt_dir, "llm_config.yaml"), resume=a.llm_ckpt,
        text_tokenizer_path=a.text_tokenizer, prompt_json=a.prompt_json, prompt_text=None,
        audio_tokenizer_config=a.codec_config, audio_model_path=a.llm_ckpt,
        codec_config=a.codec_config, codec_ckpt=a.codec_ckpt, codec_steps=a.codec_steps,
        temperature=a.temperature, topk=a.topk, cfg_scale=a.cfg_scale, use_cfg=False)

    def seed_all(seed):
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # LLM once (this also seeds torch with args.seed), then one light Generator wrapper per task:
    # the wrappers share the one model and only differ in how they lay out the condition sequence.
    train_args, model, device = M._load_config_and_llm(args)
    gens, prompts = {}, {}
    seed_all(a.seed)
    for task in (UND_TASK,) + GEN_TASKS:
        gens[task] = M._get_generator_class(task)(
            model, train_args, audio_tokenizer_config=args.audio_tokenizer_config,
            audio_model_path=args.audio_model_path,
            text_tokenizer_path=args.text_tokenizer_path, is_cfg=False)
        prompts[task] = M._get_prompt_tensor(args, gens[task]._text_tokenizer, task)
    tok = gens[UND_TASK]._text_tokenizer
    # Upstream TextTokenizer.decode reads self.apply_decoding_fix, which its __init__ never sets,
    # so a one-token reply (a bare option letter) raises AttributeError. Define it as off: the
    # single token is then decoded like any longer reply.
    for g in gens.values():
        t = getattr(g, "_text_tokenizer", None)
        if t is not None and not hasattr(t, "apply_decoding_fix"):
            t.apply_decoding_fix = False

    # codec once: it encodes clips for understanding and decodes tokens for generation
    crank = a.rank if a.codec_rank is None else a.codec_rank
    cdev = (torch.device(f"cuda:{crank % torch.cuda.device_count()}")
            if torch.cuda.is_available() and crank >= 0 else torch.device("cpu"))
    codec = M._load_codec(args, cdev)

    def generate(task, text, caption, out):
        seed_all(a.seed)
        t = task.strip().lower()                      # the CLI passes the lower-cased task name
        kwargs = dict(task_prompt=prompts[task], task_name=t,
                      text_token=torch.tensor(tok.tokenize(text), dtype=torch.long),
                      temperature=a.temperature, topk=a.topk, cfg_scale=a.cfg_scale)
        method = M._generation_method_name(t)
        if method == "generate_instruct_tts":
            # InstructTTS takes two sequences: the style caption and the words. With no caption
            # the CLI falls back to the words themselves.
            cap = (caption or text).strip()
            kwargs["caption"] = torch.tensor(tok.tokenize(cap), dtype=torch.long)
        with torch.no_grad():
            _reason, semantic = getattr(gens[task], method)(**kwargs)
            wave = codec.detokenize_no_reason(semantic.cpu().to(cdev), return_reasoning_text=False,
                                              steps=a.codec_steps)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        torchaudio.save(out, wave.cpu(), codec.sample_rate)
        return out

    def understand(question, wav):
        seed_all(a.und_seed)
        with torch.no_grad():
            reason, rec = codec.tokenize(wav, return_reasoning_text=False)      # (8, T), (8, T)
        # verbatim from run_understanding: (8, T) -> (T, 8), then transposed back inside d
        reason_token = reason.cpu().transpose(0, 1).long()
        semantic_token = rec.cpu().transpose(0, 1).long()
        d = {"text_seq_question": torch.tensor(tok.tokenize(question), dtype=torch.long),
             "reason_seq": reason_token.transpose(0, 1),
             "semantic_seq": semantic_token.transpose(0, 1)}
        try:
            # generate_answer prints one debug line per decoded token: keep it out of the run log
            with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                out = gens[UND_TASK].generate_answer(
                    prompts[UND_TASK], task_name=UND_TASK, d=d,
                    keys=["text_seq_question", "reason_seq", "semantic_seq"],
                    types=["text", "audio", "audio"],
                    temperature=1.0, topk=1, cfg_scale=a.cfg_scale)
        except RuntimeError as e:
            # an immediate end-of-text leaves generate_answer stacking an empty list: that is an
            # empty reply from the model, not a worker failure
            if "non-empty" in str(e):
                return ""
            raise
        return out if isinstance(out, str) else ""

    sys.stderr.write("[uniaudio2_worker] READY\n"); sys.stderr.flush()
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
                r = {"ok": True, "wav": generate(req["task"], req["text"], req.get("caption"),
                                                 req["out"])}
            elif req["op"] == "understand":
                r = {"ok": True, "text": understand(req["question"], req["wav"])}
            else:
                raise ValueError(f"unknown op {req['op']!r}")
            proto.write(json.dumps(r) + "\n"); proto.flush()
        except Exception as e:
            import traceback; traceback.print_exc(file=sys.stderr)
            proto.write(json.dumps({"ok": False, "err": str(e)[:300]}) + "\n"); proto.flush()


if __name__ == "__main__":
    main()
