"""TORUS adapter for UniAudio-2 (Dongchao/UniAudio2_ckpt, code at github.com/yangdongchao/UniAudio2).

Model: UniAudio-2 is a unified audio LLM over ReasoningCodec tokens that both understands and
generates speech, sound and music. In TORUS it is a SELF-CAPTION-ONLY baseline: it has no native
audio-in edit op, so stages 2 and 3 run the self-caption chain (understand the previous clip + the
edit instruction -> write a fresh generation prompt -> generate()). It HAS a speech mode, and it is
the TWO-FIELD one: its InstructTTS path takes the words to speak plus a separate style caption, so
speech planning asks the understanding head for both `text` and `caption_text`, and
tts(words, style) passes both.

Attribution: all generation and understanding is UniAudio-2, driven through the model's own
`multi_task_inference` module (tasks TTA, InstructTTS and audio_understanding). This adapter and
the thin worker script next to it (models/uniaudio2/worker.py) only wrap that module; no model
code or weights are bundled with TORUS. Obtain the code from the UniAudio-2 GitHub repo and the
weights from the Dongchao/UniAudio2_ckpt release on Hugging Face.

Why this adapter spawns a subprocess. UniAudio-2 pins its own environment (python 3.10, torch
2.4.1) that differs from the driver's, and its stock CLI reloads the LLM on every call. So the
adapter launches ONE resident worker in the model's venv, with the repo checkout as its working
directory, loads the LLM and the codec once, and talks to it over a small JSON-lines protocol. The
TORUS adapter interface is unchanged: run.py still just calls generate / understand / tts.

Configuration (all via constructor args, each with an environment-variable fallback so run.py, which
constructs the adapter with no code changes, can be pointed at a machine's paths):

  ckpt_dir      TORUS_UNIAUDIO2_CKPT          weights dir (has llm_config.yaml, llm_ep2.checkpoint,
                                              ReasoningCodec.checkpoint). REQUIRED.
  repo          TORUS_UNIAUDIO2_REPO          UniAudio-2 repo checkout (has
                                              multi_task_inference.py). REQUIRED.
  python        TORUS_UNIAUDIO2_PYTHON        python of the UniAudio-2 venv. REQUIRED.
  llm_ckpt      TORUS_UNIAUDIO2_LLM           LLM checkpoint file name or path (default
                                              llm_ep2.checkpoint, resolved inside ckpt_dir).
  codec_config  TORUS_UNIAUDIO2_CODEC_CONFIG  ReasoningCodec infer config (default: the repo's
                                              tools/tokenizer/ReasoningCodec_film/infer_config.yaml).
  seed          TORUS_UNIAUDIO2_SEED          generation seed (default 888, the model CLI's default).
  rank          TORUS_UNIAUDIO2_RANK          GPU index for the LLM (default 0).
  codec_rank    TORUS_UNIAUDIO2_CODEC_RANK    GPU index for the codec (default: same as rank).
  workers_dir   (no env variable)             directory holding worker.py (default: this
                                              adapter's own directory).

The codec infer config lists paths to the codec's own sub-checkpoints (sqcodec, whisper-medium,
wavlm, music_ssl, ...). Upstream ships them relative to a `uniaudio2_ckpt/` folder: edit them to
point into ckpt_dir (or pass an edited copy as codec_config), as the model's readme asks.

UniAudio-2's codec writes 24 kHz mono wavs, so this adapter returns clip PATHS at 24 kHz and never
resamples. Generation keeps the model's own sampling (temperature 0.9, topk 50, cfg 1.0, 10 codec
steps); understanding decodes greedily (topk 1, seed 0).
"""
from __future__ import annotations
import os
import tempfile
from typing import Optional

from .. import base
from ..base import ModelAdapter, ResidentWorker

_WORKERS = os.path.dirname(os.path.abspath(__file__))  # worker.py sits next to this file
_CODEC_CONFIG = os.path.join("tools", "tokenizer", "ReasoningCodec_film", "infer_config.yaml")


def _one_line(text):
    """The model's text inputs are single lines (its CLI reads one prompt per line)."""
    return " ".join((text or "").split())


def _strip_answer_tag(reply):
    """UniAudio-2 opens every understanding reply with a literal "Answer:" tag ("Answer: D",
    "Answer: A plucked string ..."). Drop that tag so the reply is the letter or the option text
    itself. Left in, the grader's "answer: X" rule reads the first standalone letter after the tag,
    so a full-text reply that starts with the article "A" would be scored as option A."""
    head = reply[:7].lower()
    return reply[7:].lstrip() if head == "answer:" else reply


class UniAudio2Adapter(ModelAdapter):
    """TORUS adapter wrapping UniAudio-2. Self-caption only (no native edit); has a two-field TTS
    speech mode (words + style caption) with a stage-1 word-planning step. The model runs as one
    resident worker subprocess in its own venv (see the module docstring)."""

    name = "uniaudio2"

    def __init__(self, ckpt_dir=None, repo=None, python=None, llm_ckpt=None, codec_config=None,
                 seed=None, rank=None, codec_rank=None, workers_dir=None):
        env = os.environ.get
        self.ckpt_dir = ckpt_dir or env("TORUS_UNIAUDIO2_CKPT", "")
        self.repo = repo or env("TORUS_UNIAUDIO2_REPO", "")
        self.python = python or env("TORUS_UNIAUDIO2_PYTHON", "")
        self.ckpt_dir = os.path.abspath(self.ckpt_dir) if self.ckpt_dir else ""
        self.repo = os.path.abspath(self.repo) if self.repo else ""
        llm = llm_ckpt or env("TORUS_UNIAUDIO2_LLM", "llm_ep2.checkpoint")
        self.llm_ckpt = llm if os.path.isabs(llm) else os.path.join(self.ckpt_dir, llm)
        cfg = codec_config or env("TORUS_UNIAUDIO2_CODEC_CONFIG", "")
        self.codec_config = os.path.abspath(cfg) if cfg else _CODEC_CONFIG  # relative to repo (cwd)
        self.seed = int(seed if seed is not None else env("TORUS_UNIAUDIO2_SEED", "888"))
        self.rank = int(rank if rank is not None else env("TORUS_UNIAUDIO2_RANK", "0"))
        cr = codec_rank if codec_rank is not None else env("TORUS_UNIAUDIO2_CODEC_RANK", "")
        self.codec_rank = int(cr) if str(cr) != "" else self.rank
        self.workers = workers_dir or _WORKERS
        self.sr = 24000  # ReasoningCodec decodes to 24 kHz mono

        # Nothing is loaded or spawned here: the worker starts lazily on first use, so `import
        # models.uniaudio2` and even constructing the adapter take no torch and no GPU.
        self._w = None
        self._tmp = None
        self._silence = None
        self._counter = 0

    # --- lazy worker spawning ------------------------------------------------
    def _need_paths(self):
        miss = [k for k, v in [("TORUS_UNIAUDIO2_CKPT", self.ckpt_dir),
                               ("TORUS_UNIAUDIO2_REPO", self.repo),
                               ("TORUS_UNIAUDIO2_PYTHON", self.python)] if not v]
        if miss:
            raise SystemExit("UniAudio-2 adapter is not configured: set " + ", ".join(miss) +
                             " (see the models/uniaudio2/adapter.py docstring and models/README.md).")

    def _tmpdir(self):
        if self._tmp is None:
            self._tmp = tempfile.mkdtemp(prefix="torus_uniaudio2_")
        return self._tmp

    def _spawn(self):
        if self._w is None:
            self._need_paths()
            env = dict(os.environ)
            # the model's own path.sh, plus the repo on the import path
            env.update({"PYTHONPATH": self.repo + ":" + env.get("PYTHONPATH", ""),
                        "LC_ALL": "C", "PYTHONIOENCODING": "UTF-8", "OMP_NUM_THREADS": "1"})
            self._w = ResidentWorker(
                [self.python, "-u", os.path.join(self.workers, "worker.py"),
                 "--ckpt-dir", self.ckpt_dir, "--llm-ckpt", self.llm_ckpt,
                 "--codec-ckpt", os.path.join(self.ckpt_dir, "ReasoningCodec.checkpoint"),
                 "--codec-config", self.codec_config, "--seed", str(self.seed),
                 "--rank", str(self.rank), "--codec-rank", str(self.codec_rank)],
                self.repo, env, label="UniAudio-2")
        return self._w

    def _out(self):
        self._counter += 1
        return os.path.join(self._tmpdir(), f"gen{self._counter}.wav")

    def _silent_wav(self):
        """A 0.1 s silent clip. UniAudio-2's understanding pass always reads an audio file, so a
        text-only question (the stage-1 TTS planning step) is paired with this: the answer comes
        from the question text, not from the (empty) audio."""
        if self._silence is None:
            import wave
            path = os.path.join(self._tmpdir(), "silence.wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x00\x00" * 1600)
            self._silence = path
        return self._silence

    # --- interface -----------------------------------------------------------
    def generate(self, prompt: str):
        """Stage-1 text-to-audio, and the render step of the self-caption chain (task TTA). Returns
        a path to a 24 kHz wav the worker wrote."""
        r = self._spawn().call({"op": "generate", "task": "TTA", "text": _one_line(prompt),
                                "out": self._out()})
        return r["wav"]

    def edit(self, prompt: str, source_wav: str, edit_type: str,
             source: Optional[str] = None, target: Optional[str] = None):
        """UniAudio-2 has NO native audio-in edit op: TORUS runs it with --setting self-caption,
        where stages 2/3 go through self_caption() + generate(). Raising makes a native run fail
        loudly."""
        raise NotImplementedError(
            "UniAudio-2 has no native audio-in edit; run with --setting self-caption")

    def understand(self, question_block: str, wav: str) -> str:
        """Answer one lettered MCQ about a clip (or, with wav=None, read text only: the stage-1 TTS
        planning step). Greedy decode. Returns the model's reply without its leading "Answer:" tag;
        eval.answer.resolve extracts the letter."""
        audio = os.path.abspath(wav) if wav else self._silent_wav()
        r = self._spawn().call({"op": "understand", "question": (question_block or "").strip(),
                                "wav": audio})
        return _strip_answer_tag((r.get("text") or "").strip())

    def tts(self, words: str, style: Optional[str] = None):
        """Speech-mode render through InstructTTS: `words` is what is said, `style` is the caption
        of how it should sound. With no style the words stand in for the caption, which is what the
        model's own CLI does. Returns a path to a 24 kHz wav."""
        words = _one_line(words)
        r = self._spawn().call({"op": "generate", "task": "InstructTTS", "text": words,
                                "caption": _one_line(style) or words, "out": self._out()})
        return r["wav"]

    # --- settings: self-caption chain + stage-1 TTS planning -----------------
    def self_caption(self, source_wav, instruction, edit_type=None, source=None,
                     target=None, audio_type="sound") -> str:
        """Self-caption step A (t2a mode): derive a fresh generation prompt from the previous clip
        and the edit instruction, using the shared prompt wording so baselines stay comparable.
        Single field: the TTA render path has one caption slot."""
        instr = base.edit_instruction(instruction, source, target)
        reply = self.understand(base.build_derive_prompt(instr), source_wav)
        return base.parse_text(reply) or instr

    def plan_tts(self, prompt, audio_type="speech", source_wav=None):
        """Plan the words to speak AND a style caption (two fields, for InstructTTS). source_wav
        None -> stage-1 planning from the prompt text (no audio); with a source_wav -> plan them
        from the previous clip and the edit instruction. Returns (words, style_or_None)."""
        if source_wav is None:
            reply = self.understand(base.build_stage1_tts_prompt(prompt, two_field=True), None)
        else:
            reply = self.understand(base.build_edit_tts_prompt(prompt, two_field=True), source_wav)
        words, style = base.parse_two(reply)
        return (words or prompt), style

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
