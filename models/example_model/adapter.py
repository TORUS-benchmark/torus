"""TORUS example model adapter: a runnable TEMPLATE. Copy this directory to models/<your_model>/
and fill in the TODOs with calls to your own model. It is NOT a real model; every method returns a
trivial placeholder (silence, or the letter A), so you can run the full pipeline end to end as a
smoke test before wiring in weights:

    python run.py --model example_model --setting self-caption --render-mode t2a \
        --out predictions.json --clips-out clips --tests torus-sound-001,torus-speech-001
    python -m eval.score --predictions predictions.json --output_dir out

run.py selects an adapter by directory name: it imports models.<name>, whose __init__.py re-exports
the one ModelAdapter subclass from adapter.py, so there is no registry to edit. Keep heavy imports
(torch, your model) INSIDE the methods so that `import models.example_model` works on a machine
with no torch.
"""
from __future__ import annotations
from typing import Optional

from .. import base
from ..base import ModelAdapter


class ExampleModel(ModelAdapter):
    name = "example"
    sr = 16000          # TODO: set to your model's output sample rate

    def __init__(self):
        # TODO: load your model and weights here, lazily, e.g.
        #   import torch
        #   from your_package import YourModel
        #   self.model = YourModel.from_pretrained(...).eval().to("cuda")
        pass

    # ---- required: generation and understanding ----

    def generate(self, prompt: str):
        """Stage-1 text-to-audio, and the renderer for a derived self-caption prompt. No audio in."""
        import numpy as np
        # TODO: return self.model.text_to_audio(prompt) as a 1-D float32 array at self.sr
        return np.zeros(self.sr, dtype="float32")

    def understand(self, question_block: str, wav: str) -> str:
        """Answer one lettered MCQ about a clip. `question_block` already contains the instruction,
        the question and the lettered options; `wav` is a path to the clip. Return the raw reply;
        eval.answer.resolve pulls the letter out, so returning just the letter is ideal."""
        # TODO: return self.model.answer(question_block, audio=wav)
        return "A"

    # ---- native edit (implement only if your model edits audio in place) ----

    def edit(self, prompt: str, source_wav: str, edit_type: str,
             source: Optional[str] = None, target: Optional[str] = None):
        """Native audio-in edit: apply the instruction to source_wav and return the edited clip.
        Only models with a real audio-in edit op implement this; otherwise leave it raising and run
        with --setting self-caption. edit_type is Add, Remove or Style Transfer."""
        raise NotImplementedError(
            "this model has no native audio-in edit; run with --setting self-caption")

    # ---- self-caption chain (used when --setting self-caption) ----

    def self_caption(self, source_wav, instruction, edit_type=None, source=None,
                     target=None, audio_type="sound") -> str:
        """Step A of the self-caption chain: show the understanding head the previous clip plus the
        edit instruction and get back a fresh generation prompt describing the edited result.
        run.py then calls generate() on the returned text. The prompt wording and the reply parsing
        are shared across adapters (models/base.py); reuse them so baselines stay comparable."""
        instr = base.edit_instruction(instruction, source, target)
        reply = self.understand(base.build_derive_prompt(instr), source_wav)
        return base.parse_text(reply) or instr

    # ---- speech mode (implement only if your model has a text-to-speech path) ----

    def tts(self, words: str, style: Optional[str] = None):
        """Speak `words`. Return NotImplemented (not raised) if your model has no speech mode, so the
        driver falls back to t2a. `style` is an optional caption of how it should sound; single-field
        speech models ignore it."""
        import numpy as np
        # TODO: return self.model.text_to_speech(words, style=style)
        return np.zeros(self.sr, dtype="float32")

    def plan_tts(self, prompt, audio_type="speech", source_wav=None):
        """Plan the words to speak. Returns (words, style_or_None). With source_wav None this is the
        stage-1 step: read the stage-1 prompt as TEXT (no audio) and extract only the words. With a
        source_wav: plan the words from the previous clip and the edit instruction in `prompt`. The
        wording and parsing are shared (models/base.py). A single-field speech model returns
        style None; a two-field model would use base.build_*(..., two_field=True) and base.parse_two."""
        if source_wav is None:
            reply = self.understand(base.build_stage1_tts_prompt(prompt), None)
        else:
            reply = self.understand(base.build_edit_tts_prompt(prompt), source_wav)
        return (base.parse_text(reply) or prompt), None
