"""TORUS adapter for Unified-IO 2 (allenai/uio2-xxl, code at github.com/allenai/unified-io-2.pytorch).

Model: Unified-IO 2 is an any-to-any multimodal model from the Allen Institute for AI that reads
and writes text, images and audio. In TORUS it is a SELF-CAPTION-ONLY baseline: it has no native
audio-in edit op, so stages 2 and 3 run the self-caption chain (understand the previous clip + the
edit instruction -> write a fresh generation prompt -> generate()). It has NO speech mode: tts()
returns NotImplemented, so speech tests run in t2a render mode.

Attribution: all generation and understanding is Unified-IO 2, driven through the model's own
`uio2` package (TaskRunner.audio_generation for text-to-audio; the preprocessor plus
TaskRunner.predict_text for understanding). This adapter and the thin worker script next to it
(models/unified_io2/worker.py) only wrap that package; no model code or weights are bundled with
TORUS. Obtain the code from the Unified-IO 2 GitHub repo and the weights from the allenai releases
on Hugging Face.

Why this adapter spawns a subprocess. Unified-IO 2 needs its own environment (python 3.10, torch
2.4.0) that differs from the driver's. So the adapter launches ONE resident worker in the model's
venv, loaded once and reused for both generation and understanding, and talks to it over a small
JSON-lines protocol. The TORUS adapter interface is unchanged: run.py still just calls generate /
understand / self_caption.

Configuration (all via constructor args, each with an environment-variable fallback so run.py, which
constructs the adapter with no code changes, can be pointed at a machine's paths):

  model_dir     TORUS_UIO2_MODEL         weights dir (has config.json and pytorch_model.bin).
                                         REQUIRED.
  preprocessor  TORUS_UIO2_PREPROCESSOR  uio2-preprocessor dir (or the hub id
                                         allenai/uio2-preprocessor). REQUIRED.
  tokenizer     TORUS_UIO2_TOKENIZER     path to the LLaMA tokenizer.model file. REQUIRED.
  python        TORUS_UIO2_PYTHON        python of the Unified-IO 2 venv. REQUIRED.
  repo          TORUS_UIO2_REPO          Unified-IO 2 repo checkout, put on PYTHONPATH. Optional:
                                         leave unset if `uio2` is pip-installed in the venv.
  seed          TORUS_UIO2_SEED          generation seed (default 0).
  device        TORUS_UIO2_DEVICE        device (default cuda).
  workers_dir   (no env variable)        directory holding worker.py (default: this
                                         adapter's own directory).

Unified-IO 2 emits a fixed-length clip of about 4.1 s, vocoded at 16 kHz mono, so this adapter
returns clip PATHS at 16 kHz and never resamples. Generation keeps the model's own sampling
(do_sample, top_p 0.9, no guidance) with the RNGs seeded before every call; understanding decodes
greedily with a 64-token budget.
"""
from __future__ import annotations
import os
import tempfile
from typing import Optional

from .. import base
from ..base import ModelAdapter, ResidentWorker

_WORKERS = os.path.dirname(os.path.abspath(__file__))  # worker.py sits next to this file


class UnifiedIO2Adapter(ModelAdapter):
    """TORUS adapter wrapping Unified-IO 2 (xxl). Self-caption only (no native edit) and no speech
    mode. The model runs as one resident worker subprocess in its own venv (see the module
    docstring)."""

    name = "unified-io-2"

    def __init__(self, model_dir=None, preprocessor=None, tokenizer=None, python=None, repo=None,
                 seed=None, device=None, workers_dir=None):
        env = os.environ.get
        self.model_dir = model_dir or env("TORUS_UIO2_MODEL", "")
        self.model_dir = os.path.abspath(self.model_dir) if self.model_dir else ""
        self.preprocessor = preprocessor or env("TORUS_UIO2_PREPROCESSOR", "")
        self.tokenizer = tokenizer or env("TORUS_UIO2_TOKENIZER", "")
        self.python = python or env("TORUS_UIO2_PYTHON", "")
        self.repo = repo or env("TORUS_UIO2_REPO", "")
        self.seed = int(seed if seed is not None else env("TORUS_UIO2_SEED", "0"))
        self.device = device or env("TORUS_UIO2_DEVICE", "cuda")
        self.workers = workers_dir or _WORKERS
        self.sr = 16000  # the model's HiFi-GAN vocoder writes 16 kHz mono

        # Nothing is loaded or spawned here: the worker starts lazily on first use, so `import
        # models.unified_io2` and even constructing the adapter take no torch and no GPU.
        self._w = None
        self._tmp = None
        self._counter = 0

    # --- lazy worker spawning ------------------------------------------------
    def _need_paths(self):
        miss = [k for k, v in [("TORUS_UIO2_MODEL", self.model_dir),
                               ("TORUS_UIO2_PREPROCESSOR", self.preprocessor),
                               ("TORUS_UIO2_TOKENIZER", self.tokenizer),
                               ("TORUS_UIO2_PYTHON", self.python)] if not v]
        if miss:
            raise SystemExit("Unified-IO 2 adapter is not configured: set " + ", ".join(miss) +
                             " (see the models/unified_io2/adapter.py docstring and models/README.md).")

    def _tmpdir(self):
        if self._tmp is None:
            self._tmp = tempfile.mkdtemp(prefix="torus_uio2_")
        return self._tmp

    def _spawn(self):
        if self._w is None:
            self._need_paths()
            env = dict(os.environ)
            if self.repo:
                env["PYTHONPATH"] = os.path.abspath(self.repo) + ":" + env.get("PYTHONPATH", "")
            # a local preprocessor dir is made absolute; a hub id is passed through untouched
            prep = (os.path.abspath(self.preprocessor) if os.path.isdir(self.preprocessor)
                    else self.preprocessor)
            self._w = ResidentWorker(
                [self.python, "-u", os.path.join(self.workers, "worker.py"),
                 "--model-path", self.model_dir, "--preprocessor", prep,
                 "--tokenizer", os.path.abspath(self.tokenizer),
                 "--device", self.device, "--seed", str(self.seed)],
                self._tmpdir(), env, label="Unified-IO 2")
        return self._w

    # --- interface -----------------------------------------------------------
    def generate(self, prompt: str):
        """Stage-1 text-to-audio, and the render step of the self-caption chain. Returns a path to
        a 16 kHz wav the worker wrote."""
        self._counter += 1
        out = os.path.join(self._tmpdir(), f"gen{self._counter}.wav")
        return self._spawn().call({"op": "generate", "text": prompt or "", "out": out})["wav"]

    def edit(self, prompt: str, source_wav: str, edit_type: str,
             source: Optional[str] = None, target: Optional[str] = None):
        """Unified-IO 2 has NO native audio-in edit op: TORUS runs it with --setting self-caption,
        where stages 2/3 go through self_caption() + generate(). Raising makes a native run fail
        loudly."""
        raise NotImplementedError(
            "Unified-IO 2 has no native audio-in edit; run with --setting self-caption")

    def understand(self, question_block: str, wav: str) -> str:
        """Answer one lettered MCQ about a clip. Greedy decode. Returns the model's raw reply;
        eval.answer.resolve extracts the letter. wav=None is tolerated (text-only question), though
        TORUS never needs it here: the model has no speech mode, so no TTS planning step."""
        r = self._spawn().call({"op": "understand", "question": question_block or "",
                                "wav": os.path.abspath(wav) if wav else None})
        return (r.get("text") or "").strip()

    def tts(self, words: str, style: Optional[str] = None):
        """Unified-IO 2 has no speech mode. Returning the NotImplemented singleton (not raising)
        tells the driver to use t2a render mode."""
        return NotImplemented

    # --- settings: self-caption chain ----------------------------------------
    def self_caption(self, source_wav, instruction, edit_type=None, source=None,
                     target=None, audio_type="sound") -> str:
        """Self-caption step A (t2a mode): derive a fresh generation prompt from the previous clip
        and the edit instruction, using the shared prompt wording so baselines stay comparable."""
        instr = base.edit_instruction(instruction, source, target)
        reply = self.understand(base.build_derive_prompt(instr), source_wav)
        return base.parse_text(reply) or instr

    # --- housekeeping (save() is the inherited ModelAdapter.save: it copies the worker's wav) ---
    def close(self):
        if self._w is not None:
            self._w.quit()
        self._w = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
