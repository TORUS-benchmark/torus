"""TORUS reference adapter for Audio-Omni (HKUSTAudio/Audio-Omni).

Model: Audio-Omni, a unified reason-and-generate audio model (frozen Qwen2.5-Omni understanding
head + a Diffusion Transformer synthesiser) that generates sound, music and speech, edits audio
natively (audio in, audio out), and answers questions about audio. This adapter wraps the vendored
Audio-Omni API and implements the full TORUS interface: native edit, the self-caption chain, TTS,
and the stage-1 TTS word-planning step.

Attribution: all generation/edit/understanding logic here delegates to Audio-Omni by HKUSTAudio
(HKUSTAudio/Audio-Omni). The model weights and the `audio_omni` python package are NOT bundled with
TORUS: install them per the authors' instructions from https://github.com/HKUSTAudio/Audio-Omni
(weights via the HKUSTAudio/Audio-Omni model release), and make the `audio_omni` package importable
(e.g. put its repo checkout on PYTHONPATH). This adapter imports it lazily inside __init__, so
`import models.audio_omni` works on a machine with no torch and no weights.

Unlike the worker-based adapters, Audio-Omni runs IN the driver's python process: run the driver
with the python of the environment that has the Audio-Omni dependencies installed.

Configuration (constructor args, each with an environment-variable fallback):

  repo_dir  TORUS_AUDIO_OMNI_REPO    Audio-Omni repo checkout (has the `audio_omni` package and a
                                     `model/` directory). Default: ./audio_omni_repo. Must exist.
  config    TORUS_AUDIO_OMNI_CONFIG  model config JSON (default model/Audio-Omni.json). A relative
                                     path is resolved inside repo_dir.
  ckpt      TORUS_AUDIO_OMNI_CKPT    model checkpoint (default model/model.ckpt). A relative path
                                     is resolved inside repo_dir.
  device    TORUS_AUDIO_OMNI_DEVICE  torch device (default cuda).

The prompt wording for the self-caption derive step and the TTS word-planning steps is the shared
wording in models/base.py, so every adapter asks its understanding head the same thing in the same
words. Audio-Omni is single-field (words only, no style slot), so it uses the two_field=False
builders and base.parse_text.
"""
from __future__ import annotations
import os
from typing import Optional

from .. import base
from ..base import ModelAdapter

# Audio-Omni is fixed to ~10 s of conditioning (its audio-input conditioner is sized for 10 s), so
# every call uses the same duration, 100 diffusion steps, cfg 7.0 and seed 0 (the settings behind
# the published numbers).
_SECONDS = 10
_STEPS = 100
_CFG = 7.0
_SEED = 0


class AudioOmniAdapter(ModelAdapter):
    """TORUS adapter wrapping HKUSTAudio/Audio-Omni. Supports native edit, the self-caption chain,
    and TTS (with the stage-1 word-planning step)."""

    name = "audio-omni"

    def __init__(self, repo_dir: Optional[str] = None,
                 config: Optional[str] = None, ckpt: Optional[str] = None,
                 device: Optional[str] = None):
        """Load Audio-Omni. Heavy deps and weights are imported here, not at module import.

        Args (each falls back to the environment variable named in the module docstring):
            repo_dir: path to the Audio-Omni repo checkout (must contain the `audio_omni` package
                and a `model/` directory with the config and checkpoint). Default "audio_omni_repo".
            config: path to the model config JSON (default: <repo_dir>/model/Audio-Omni.json).
            ckpt: path to the model checkpoint (default: <repo_dir>/model/model.ckpt).
            device: torch device string (default "cuda").
        """
        import sys
        env = os.environ.get
        self.repo = os.path.abspath(repo_dir or env("TORUS_AUDIO_OMNI_REPO") or "audio_omni_repo")
        cfg = config or env("TORUS_AUDIO_OMNI_CONFIG") or os.path.join("model", "Audio-Omni.json")
        ck = ckpt or env("TORUS_AUDIO_OMNI_CKPT") or os.path.join("model", "model.ckpt")
        device = device or env("TORUS_AUDIO_OMNI_DEVICE") or "cuda"
        hint = " (see the Audio-Omni section of models/README.md)."
        if not os.path.isdir(self.repo):
            raise SystemExit(f"Audio-Omni adapter is not configured: repo_dir={self.repo!r} is not a "
                             "directory. Pass --model-arg repo_dir=<Audio-Omni repo checkout> or set "
                             "TORUS_AUDIO_OMNI_REPO" + hint)
        for arg, path in (("config", cfg), ("ckpt", ck)):
            if not os.path.exists(os.path.join(self.repo, path)):   # join keeps an absolute path
                raise SystemExit(f"Audio-Omni adapter is not configured: {arg}={path!r} was not "
                                 f"found (relative paths are resolved inside repo_dir={self.repo!r})"
                                 + hint)
        if self.repo not in sys.path:
            sys.path.insert(0, self.repo)
        cwd = os.getcwd()
        os.chdir(self.repo)                       # the vendored API resolves paths relative to repo
        try:
            from audio_omni.api import AudioOmni
            self.model = AudioOmni(cfg, ck, device=device)
        finally:
            os.chdir(cwd)
        self.sr = int(self.model.sample_rate)

    # --- helpers -------------------------------------------------------------
    def _chdir(self, fn, *a, **k):
        cwd = os.getcwd()
        os.chdir(self.repo)
        try:
            return fn(*a, **k)
        finally:
            os.chdir(cwd)

    def _wav(self, out):
        import numpy as np
        a = np.asarray(out.cpu().numpy(), dtype=np.float32) / 32767.0   # int16 (ch, samples)
        return a.mean(axis=0) if a.ndim == 2 else a

    # --- interface -----------------------------------------------------------
    def generate(self, prompt: str):
        """Stage-1 text-to-audio, and the render step of the self-caption chain. task="T2A"."""
        out = self._chdir(self.model.generate, "T2A", prompt=prompt, steps=_STEPS,
                          cfg_scale=_CFG, seconds_total=_SECONDS, seed=_SEED)
        return self._wav(out)

    def edit(self, prompt: str, source_wav: str, edit_type: str,
             source: Optional[str] = None, target: Optional[str] = None):
        """Native audio-in edit. Maps Style Transfer to source_category/target_category, and
        Add/Remove to desc, exactly as the vendored api.edit expects. task = edit_type."""
        def _call():
            if edit_type == "Style Transfer":
                return self.model.edit(edit_type, source_audio=os.path.abspath(source_wav),
                                       source_category=source, target_category=target,
                                       steps=_STEPS, cfg_scale=_CFG, seed=_SEED)
            return self.model.edit(edit_type, source_audio=os.path.abspath(source_wav),
                                   desc=prompt, steps=_STEPS, cfg_scale=_CFG, seed=_SEED)
        return self._wav(self._chdir(_call))

    def understand(self, question_block: str, wav: str) -> str:
        """Answer a lettered MCQ about a clip with the Qwen2.5-Omni understanding head."""
        raw = self._chdir(self.model.understand, question_block, audio=os.path.abspath(wav))
        return (raw or "").split("assistant")[-1].strip().strip("\n")

    def tts(self, words: str, style: Optional[str] = None):
        """Speech-mode render. Audio-Omni exposes TTS as a task on generate(); no voice reference
        is passed, so no subject runs with an extra conditioning signal. task="TTS". `style` is
        ignored (single-field speech path)."""
        out = self._chdir(self.model.generate, "TTS", prompt=words, steps=_STEPS,
                          cfg_scale=_CFG, seconds_total=_SECONDS, seed=_SEED)
        return self._wav(out)

    # --- settings: self-caption chain + stage-1 TTS planning -----------------
    def derive_target(self, prev_wav: str, prompt: str,
                      source: Optional[str] = None, target: Optional[str] = None) -> str:
        """Self-caption chain, step A: show the understanding head its OWN previous clip plus the
        edit instruction and get back a generation prompt for the result. Pass the return value to
        generate() to render the edited clip (no audio input). Falls back to the instruction itself
        if the reply has no usable text, so the stage still renders."""
        instr = base.edit_instruction(prompt, source, target)
        reply = self.understand(base.build_derive_prompt(instr), prev_wav)
        return base.parse_text(reply) or instr

    def plan_stage1_tts(self, scene_prompt: str) -> str:
        """Stage-1 speech planning: read the stage-1 prompt as TEXT (audio=None) and return only the
        words to speak. Pass the return value to tts(). Falls back to the scene prompt if the reply
        has no usable text. This is what keeps a speech run correct at stage 1."""
        reply = self._chdir(self.model.understand, base.build_stage1_tts_prompt(scene_prompt))
        reply = (reply or "").split("assistant")[-1].strip().strip("\n")
        return base.parse_text(reply) or scene_prompt

    # ---- canonical driver hooks (names shared with models/base.py and run.py) ----

    def self_caption(self, source_wav, instruction, edit_type=None, source=None,
                     target=None, audio_type="sound") -> str:
        """Self-caption step A (t2a mode): derive a fresh generation prompt from the previous clip
        and the edit instruction. Delegates to derive_target."""
        return self.derive_target(source_wav, instruction, source=source, target=target)

    def plan_tts(self, prompt, audio_type="speech", source_wav=None):
        """Plan the words to speak. (words, None) since Audio-Omni's speech path has no style slot.

        source_wav None -> stage-1 planning from the prompt text (no audio). With a source_wav ->
        plan the words from the previous clip and the edit instruction in `prompt`."""
        if source_wav is None:
            return self.plan_stage1_tts(prompt), None
        reply = self.understand(base.build_edit_tts_prompt(prompt), source_wav)
        return (base.parse_text(reply) or prompt), None
