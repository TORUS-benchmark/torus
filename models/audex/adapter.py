"""TORUS adapter for the NVIDIA Audex family (nvidia/Nemotron-Labs-Audex-30B-A3B, Audex-2B).

Model: Audex is a unified reason-and-generate audio model from NVIDIA Nemotron Labs. In TORUS it is
a SELF-CAPTION-ONLY baseline: it has no native audio-in edit op, so stages 2 and 3 run the
self-caption chain (understand the previous clip + the edit instruction -> write a fresh generation
prompt -> generate()). It HAS a TTS speech mode whose render field is a transcription (words only,
one field), so the stage-1 speech planning step plans words only. The two sizes (30B and 2B) share
this one adapter, selected by the weights directory (and reported as audex-2b / audex-30b).

Attribution: all generation and understanding is NVIDIA's Audex, driven through the model's own
inference scripts (run_audio_gen_vllm_rvq_logit_mask for generation/TTS, inference_hf for
understanding). This adapter and the thin worker scripts next to it (gen_worker.py, tts_worker.py,
understand_worker.py in models/audex/) only wrap those scripts; no model code or weights are
bundled with TORUS. Obtain the weights and inference scripts from the NVIDIA model releases on
Hugging Face.

Why this adapter spawns subprocesses. Unlike the reference Audio-Omni (one python process),
Audex's generation path (vLLM) and its understanding path (HF transformers) have conflicting
dependencies and run in SEPARATE virtual environments. One python process therefore cannot hold
both. This adapter launches each as a resident worker subprocess in its own venv, loaded once and
reused, and talks to them over a small JSON-lines protocol. The TORUS adapter interface is unchanged
(run.py still just calls generate / understand / self_caption), which is the point: a model that
does not fit the single-process assumption still slots in behind the same interface.

Configuration (all via constructor args, each with an environment-variable fallback so run.py, which
constructs the adapter with no code changes, can be pointed at a machine's paths):

  model_dir   TORUS_AUDEX_MODEL        weights dir (has checkpoint_folder_audiogen,
                                       checkpoint_folder_full, inference_scripts_vllm,
                                       inference_scripts_hf). REQUIRED. The name of this
                                       directory (the final path component) selects the
                                       reported name: audex-2b if it contains "2b",
                                       audex-30b if it contains "30b", otherwise audex.
  gen_python  TORUS_AUDEX_GEN_PYTHON   python of the generation venv (vLLM). REQUIRED.
  und_python  TORUS_AUDEX_UND_PYTHON   python of the understanding venv (HF). REQUIRED.
  xcodec1     TORUS_AUDEX_XCODEC1      path to the xcodec1 weights (generation codec). REQUIRED.
  gpu_util    TORUS_AUDEX_GPU_UTIL     vLLM gpu_memory_utilization (default 0.30).
  device      TORUS_AUDEX_DEVICE       understanding-head device (default cuda:0).
  greedy      TORUS_AUDEX_GREEDY       "1" = greedy understanding decode (default), "0" = sampled.
  cc          TORUS_AUDEX_CC           C compiler handed to the generation worker (default
                                       /usr/bin/gcc-12). Also used as CUDAHOSTCXX and as the
                                       nvcc -ccbin host compiler.
  cxx         TORUS_AUDEX_CXX          C++ compiler handed to it (default /usr/bin/g++-12).
  workers_dir (no env variable)        directory holding the three worker scripts (default:
                                       this adapter's own directory).

The generation worker is started with CC, CXX, CUDAHOSTCXX and NVCC_PREPEND_FLAGS pointing at the
compilers above, for anything the vLLM stack compiles at run time. The defaults are the gcc-12
paths of a stock Ubuntu install; override cc / cxx if your compiler lives elsewhere.

Audex output sample rate is 16 kHz (both the audiogen and the speech decoder write 16000 Hz wavs),
so this adapter returns clip PATHS at 16 kHz and never resamples.
"""
from __future__ import annotations
import json
import os
import tempfile
from typing import Optional

from .. import base
from ..base import ModelAdapter, ResidentWorker

#: Audex understanding decode. The checkpoint derives do_sample as
#:   temperature != 1.0 or 0 < top_p < 1 or top_k > 0
#: and raises on temperature <= 0, so GREEDY is expressed as 1.0 / 1.0 / 0 (not temperature 0).
GREEDY_DECODE = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
SAMPLED_DECODE = {"temperature": 0.7, "top_p": 0.9, "top_k": 0}

_WORKERS = os.path.dirname(os.path.abspath(__file__))  # the worker scripts sit next to this file


class AudexAdapter(ModelAdapter):
    """TORUS adapter wrapping NVIDIA Audex (30B or 2B). Self-caption only (no native edit); has a
    single-field TTS speech mode with a stage-1 word-planning step. Generation and understanding run
    as resident worker subprocesses in their own venvs (see the module docstring)."""

    name = "audex"

    def __init__(self, model_dir=None, gen_python=None, und_python=None, xcodec1=None,
                 gpu_util=None, device=None, greedy=None, cc=None, cxx=None, workers_dir=None):
        md = model_dir or os.environ.get("TORUS_AUDEX_MODEL", "")
        # left empty when unset, so _need_paths() can report it as not configured
        self.model_dir = os.path.abspath(md) if md else ""
        self.gen_python = gen_python or os.environ.get("TORUS_AUDEX_GEN_PYTHON", "")
        self.und_python = und_python or os.environ.get("TORUS_AUDEX_UND_PYTHON", "")
        self.xcodec1 = xcodec1 or os.environ.get("TORUS_AUDEX_XCODEC1", "")
        self.gpu_util = float(gpu_util if gpu_util is not None
                              else os.environ.get("TORUS_AUDEX_GPU_UTIL", "0.30"))
        self.device = device or os.environ.get("TORUS_AUDEX_DEVICE", "cuda:0")
        g = str(greedy if greedy is not None else os.environ.get("TORUS_AUDEX_GREEDY", "1"))
        self.decode = GREEDY_DECODE if g not in ("0", "false", "False") else SAMPLED_DECODE
        self.cc = cc or os.environ.get("TORUS_AUDEX_CC", "/usr/bin/gcc-12")
        self.cxx = cxx or os.environ.get("TORUS_AUDEX_CXX", "/usr/bin/g++-12")
        self.workers = workers_dir or _WORKERS
        self.sr = 16000  # Audex writes 16 kHz wavs (audiogen and speech decoder both)

        # the size comes from the weights directory's own name, not from anywhere in its path
        low = os.path.basename(self.model_dir).lower()
        self.name = "audex-2b" if "2b" in low else ("audex-30b" if "30b" in low else "audex")

        # Nothing is loaded or spawned here: workers start lazily on first use, so `import
        # models.audex` and even constructing the adapter take no torch and no GPU.
        self._gen = None
        self._tts = None
        self._und = None
        self._tmp = None

    # --- lazy worker spawning ------------------------------------------------
    def _need_paths(self):
        miss = [k for k, v in [("TORUS_AUDEX_MODEL", self.model_dir),
                               ("TORUS_AUDEX_GEN_PYTHON", self.gen_python),
                               ("TORUS_AUDEX_UND_PYTHON", self.und_python),
                               ("TORUS_AUDEX_XCODEC1", self.xcodec1)] if not v]
        if miss:
            raise SystemExit("Audex adapter is not configured: set " + ", ".join(miss) +
                             " (see the models/audex/adapter.py docstring and models/README.md).")

    def _tmpdir(self):
        if self._tmp is None:
            self._tmp = tempfile.mkdtemp(prefix="torus_audex_")
        return self._tmp

    def _gen_env(self):
        env = dict(os.environ)
        env.update({"XCODEC1_PATH": self.xcodec1, "VLLM_USE_DEEP_GEMM": "0",
                    "CC": self.cc, "CXX": self.cxx,
                    "CUDAHOSTCXX": self.cc,
                    "NVCC_PREPEND_FLAGS": "-ccbin " + self.cc,
                    "PATH": os.path.dirname(self.gen_python) + ":" + env.get("PATH", "")})
        return env

    def _gen_cwd(self):
        return os.path.join(self.model_dir, "inference_scripts_vllm", "audiogen_scripts")

    def _spawn_gen(self):
        if self._gen is None:
            self._need_paths()
            self._gen = ResidentWorker(
                [self.gen_python, "-u", os.path.join(self.workers, "gen_worker.py"),
                 "--model-path", os.path.join(self.model_dir, "checkpoint_folder_audiogen"),
                 "--xcodec1-path", self.xcodec1,
                 "--gpu-memory-utilization", str(self.gpu_util), "--seed", "0"],
                self._gen_cwd(), self._gen_env(), label="Audex")
        return self._gen

    def _spawn_tts(self):
        if self._tts is None:
            self._need_paths()
            self._tts = ResidentWorker(
                [self.gen_python, "-u", os.path.join(self.workers, "tts_worker.py"),
                 "--model-path", os.path.join(self.model_dir, "checkpoint_folder_audiogen"),
                 "--gpu-memory-utilization", str(self.gpu_util), "--seed", "0"],
                self._gen_cwd(), self._gen_env(), label="Audex")
        return self._tts

    def _spawn_und(self):
        if self._und is None:
            self._need_paths()
            env = dict(os.environ)
            env["PYTHONPATH"] = (os.path.join(self.model_dir, "inference_scripts_hf") + ":" +
                                 env.get("PYTHONPATH", ""))
            self._und = ResidentWorker(
                [self.und_python, "-u", os.path.join(self.workers, "understand_worker.py"),
                 "--model-path", os.path.join(self.model_dir, "checkpoint_folder_full"),
                 "--device", self.device],
                self.model_dir, env, label="Audex")
        return self._und

    # --- interface -----------------------------------------------------------
    def generate(self, prompt: str):
        """Stage-1 text-to-audio, and the render step of the self-caption chain. Returns a path to a
        16 kHz wav the gen worker wrote."""
        r = self._spawn_gen().call(
            {"caption": prompt or "", "utt_id": self._uid(), "output_dir": self._tmpdir()})
        return r["wav"]

    def edit(self, prompt: str, source_wav: str, edit_type: str,
             source: Optional[str] = None, target: Optional[str] = None):
        """Audex has NO native audio-in edit op: TORUS runs it with --setting self-caption, where
        stages 2/3 go through self_caption() + generate(). Raising makes a native run fail loudly."""
        raise NotImplementedError(
            "Audex has no native audio-in edit; run with --setting self-caption")

    def understand(self, question_block: str, wav: str) -> str:
        """Answer one lettered MCQ about a clip (or, with wav=None, read text only: the stage-1 TTS
        planning step). Returns the model's raw reply; eval.answer.resolve extracts the letter."""
        und = self._spawn_und()
        td = self._tmpdir()
        cin = os.path.join(td, "u_in.json")
        cout = os.path.join(td, "u_out.jsonl")
        audio = os.path.abspath(wav) if wav else None
        value = ("<sound>\n" + question_block) if audio else question_block
        with open(cin, "w") as f:
            json.dump([{"id": "q", "sound": audio, "conversations": [
                {"from": "human", "value": value}, {"from": "gpt", "value": "N/A"}]}], f)
        und.call({"input_json": cin, "output_jsonl": cout, "max_new_tokens": 64, **self.decode})
        with open(cout) as f:
            last = f.read().strip().splitlines()[-1]
        return (json.loads(last).get("prediction") or "").strip()

    def tts(self, words: str, style: Optional[str] = None):
        """Speech-mode render. Audex's TTS field is a transcription (words only); `style` is ignored.
        Returns a path to a 16 kHz wav."""
        r = self._spawn_tts().call(
            {"transcription": words or "", "utt_id": self._uid(), "output_dir": self._tmpdir()})
        return r["wav"]

    # --- settings: self-caption chain + stage-1 TTS planning -----------------
    def self_caption(self, source_wav, instruction, edit_type=None, source=None,
                     target=None, audio_type="sound") -> str:
        """Self-caption step A (t2a mode): derive a fresh generation prompt from the previous clip
        and the edit instruction, using the shared prompt wording so baselines stay comparable."""
        instr = base.edit_instruction(instruction, source, target)
        reply = self.understand(base.build_derive_prompt(instr), source_wav)
        return base.parse_text(reply) or instr

    def plan_tts(self, prompt, audio_type="speech", source_wav=None):
        """Plan the words to speak (single field; Audex has no style slot). source_wav None ->
        stage-1 planning from the prompt text (no audio); with a source_wav -> plan the words from
        the previous clip and the edit instruction."""
        if source_wav is None:
            reply = self.understand(base.build_stage1_tts_prompt(prompt), None)
        else:
            reply = self.understand(base.build_edit_tts_prompt(prompt), source_wav)
        return (base.parse_text(reply) or prompt), None

    # --- housekeeping (save() is the inherited ModelAdapter.save: it copies the worker's wav) ---
    _counter = 0

    def _uid(self):
        AudexAdapter._counter += 1
        return f"gen{AudexAdapter._counter}"

    def close(self):
        for w in (self._gen, self._tts, self._und):
            if w is not None:
                w.quit()
        self._gen = self._tts = self._und = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
