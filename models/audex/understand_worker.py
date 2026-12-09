#!/usr/bin/env python3
"""Audex understanding worker (resident subprocess).

Loads the HF 'full' checkpoint ONCE, then serves question-answering requests over a JSON-lines
protocol. Launched by models/audex/adapter.py with the python of the understanding venv (HF
transformers), with the model's own `inference_scripts_hf` directory on PYTHONPATH.

This is thin glue: it reuses the model's own `inference_hf.run_inference` verbatim (same input-json
/ output-jsonl contract as the upstream CLI), but the model (about 5.5 GB for Audex-2B, 61 GB for
Audex-30B) stays resident, which removes the per-call reload that dominates the 30B cost.

Protocol: read one JSON per line:
  {"input_json": path, "output_jsonl": path, "max_new_tokens": int,
   "temperature": float, "top_p": float, "top_k": int}
write:  {"ok": bool, "n": int, "err": str}.  "QUIT" shuts down.
"""
import argparse, json, os, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--torch-dtype", default="bfloat16")
    ap.add_argument("--out-fd", type=int, required=True, help="fd for JSON protocol (model noise stays on stdout)")
    a = ap.parse_args()
    proto = os.fdopen(a.out_fd, "w")

    import inference_hf as U

    # Newer Audex checkpoint revisions added a required `hf_backend` argument to load_model, so
    # the call has to match whichever revision is on disk (older snapshots have the old
    # signature). Where the choice exists, take "legacy": its own --hf-backend help calls it
    # "the reproducibility legacy path", and it is the code path of the revisions that had no
    # backend switch at all. "native" would silently change decoding. Set AUDEX_HF_BACKEND to
    # override.
    import inspect
    kw = dict(device_map="single", device=a.device, torch_dtype=a.torch_dtype,
              tp_plan="none", refresh_code_cache=True)
    if "hf_backend" in inspect.signature(U.load_model).parameters:
        kw["hf_backend"] = os.environ.get("AUDEX_HF_BACKEND", "legacy")
    model, tokenizer, feature_extractor, config = U.load_model(a.model_path, **kw)

    def serve(req):
        with open(req["input_json"], "r", encoding="utf-8") as f:
            samples = json.load(f)
        results = U.run_inference(
            model, tokenizer, feature_extractor, config, samples,
            audio_base_dir=None, sample_rate=16000, reasoning=False,
            prompt_repitition="none", max_new_tokens=req.get("max_new_tokens", 64),
            temperature=req.get("temperature", 0.7), top_p=req.get("top_p", 0.9),
            top_k=req.get("top_k", 0))
        U.save_results_jsonl(results, req["output_jsonl"])
        return len(results)

    sys.stderr.write("[understand_worker] READY\n"); sys.stderr.flush()
    proto.write(json.dumps({"ready": True}) + "\n"); proto.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        try:
            n = serve(json.loads(line))
            proto.write(json.dumps({"ok": True, "n": n}) + "\n"); proto.flush()
        except Exception as e:
            import traceback; traceback.print_exc(file=sys.stderr)
            proto.write(json.dumps({"ok": False, "err": str(e)[:300]}) + "\n"); proto.flush()


if __name__ == "__main__":
    main()
