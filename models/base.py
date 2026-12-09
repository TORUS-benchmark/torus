"""TORUS shared adapter code: the ONE file every model adapter builds on.

TORUS runs a closed loop per test: the model GENERATES a stage-1 clip from a prompt, EDITS it
twice (stages 2 and 3), then its own understanding head ANSWERS lettered multiple-choice
questions about its OWN clips. An adapter is the only place model-specific code lives; the eval/
package stays model-agnostic and scores a predictions file alone.

Each model has its own directory, models/<name>/ (adapter.py, plus worker scripts if the model
runs in its own environment). This file holds everything those adapters share:

  1. ModelAdapter      the abstract interface every baseline implements.
  2. Prompt builders   the self-caption and TTS-planning prompt wording (edit_instruction,
     and parsers       build_derive_prompt, build_stage1_tts_prompt, build_edit_tts_prompt) and the
                       reply parsers (parse_text, parse_two). Keeping the wording in ONE place is
                       what keeps baselines comparable: every model is asked the same thing in the
                       same words, so a score difference is the model, not the prompt.
  3. ResidentWorker    a model subprocess that is loaded once and then served requests, for models
                       that need their own virtual environment.

This module imports only the standard library, and a model's weights and runtime deps must be
imported lazily INSIDE the concrete adapter's methods, so that `import models.base` and
`import models.<name>` work on a machine with no torch and no GPU. Keep that property in every
adapter.

No model weights are bundled. Each adapter documents where to obtain its model.
"""
from __future__ import annotations
import json
import os
import re
from abc import ABC, abstractmethod
from typing import Optional, Tuple


# --------------------------------------------------------------------------- #
# 1. The adapter interface
# --------------------------------------------------------------------------- #
class ModelAdapter(ABC):
    """Interface a model must implement to be run over the TORUS dataset.

    A run driver (run.py) walks the dataset grouped by test (schema.by_test), and per stage calls:

      stage 1 (generate)            -> generate(prompt)
      stage 2, 3 (edit)             -> edit(...) OR a self-caption chain (see below)
      every stage, each question    -> understand(question_block, wav)

    The two EDIT SETTINGS. A test's stage-2 and stage-3 instructions operate on an EARLIER stage's
    clip (schema field `edits_clip_from`). How an adapter applies the instruction defines the
    setting, and the setting is recorded in the predictions file:

      (a) native       The model takes audio IN. Call edit(prompt, source_wav, edit_type, source,
                       target) with the previous clip as source_wav. This is the model's own
                       audio-in edit operation. Only models with a real edit op support this; for
                       everything else edit() raises NotImplementedError.

      (b) self-caption chain   The model has no audio-in edit op, so the edit is done in TEXT. The
                       model's OWN understanding head is shown its OWN previous clip together with
                       the edit instruction, and writes a fresh generation prompt describing the
                       resulting audio (the "derived target"). generate() then renders that prompt
                       with no audio input. This resolves the old state against the requested
                       change the way a native edit would internally, but in text, so a listen-only
                       model can still run the chain. A weak listener is penalised twice (once for
                       mis-hearing, once for mis-rendering), which is the honest accounting for a
                       self-contained loop. The derive step is the self_caption() method on this
                       interface. Its prompt wording and reply parsing are shared across adapters
                       (build_derive_prompt and parse_text, further down in this file); see
                       models/example_model/adapter.py for the standard implementation.

    The STAGE-1 TTS WORD-PLANNING STEP (speech mode only). In t2a render mode the stage-1 prompt is
    handed to generate() verbatim. In tts render mode that is wrong: a TTS path SPEAKS whatever
    text it is given, so a scene description would be read aloud. So at stage 1 in tts mode the
    model's understanding head first reads the stage-1 prompt as TEXT (no audio, no previous clip)
    and extracts only the words to be spoken (plus a style caption, for a two-field speech model);
    tts(words, style) then renders those. This is the speech-mode counterpart of the stage-2/3
    derive step, and keeps a speech run correct at EVERY stage. It is the plan_tts() method on this
    interface (called with source_wav=None at stage 1); adapters with a tts() method implement it.
    """

    #: human-readable model name written into the predictions file.
    name: str = "model"

    #: audio sample rate (Hz) of the wavs this adapter returns. Set in __init__.
    sr: int = 44100

    @abstractmethod
    def generate(self, prompt: str):
        """Stage-1 text-to-audio generation (no audio input).

        Also used to RENDER a derived target in the self-caption chain, where `prompt` is the text
        the understanding head wrote from the previous clip.

        Args:
            prompt: the generation prompt (text only).

        Returns:
            a 1-D float32 numpy array of mono audio at self.sr, or a path to a wav at self.sr.
        """
        raise NotImplementedError

    @abstractmethod
    def edit(self, prompt: str, source_wav: str, edit_type: str,
             source: Optional[str] = None, target: Optional[str] = None):
        """Native audio-in edit: apply an instruction to a source clip and return the result.

        Only models with a real audio-in edit operation implement this; others raise
        NotImplementedError and are run in the self-caption chain setting instead.

        Args:
            prompt: the edit instruction text as shown to the model.
            source_wav: path to the clip being edited (an earlier stage's wav).
            edit_type: one of "Add", "Remove", "Style Transfer" (schema EDIT_TYPES).
            source: for "Style Transfer" only, the source category being replaced.
            target: for "Style Transfer" only, the target category replacing it.

        Returns:
            a 1-D float32 numpy array of mono audio at self.sr.
        """
        raise NotImplementedError

    @abstractmethod
    def understand(self, question_block: str, wav: str) -> str:
        """Answer one lettered MCQ about a clip.

        Args:
            question_block: the fully-formatted question: instruction line, the question, the
                lettered options (A) ... (F)), and the answer-with-one-letter line. The adapter
                does not letter the options itself; the caller has already done so
                (eval.schema.lettered), so the letters align with scoring.
            wav: path to the clip the question is about (the model's own generated clip), or None.
                It is None only for the stage-1 TTS word-planning step, where the head reads the
                prompt as TEXT with no audio; an adapter with a tts() method must tolerate None.

        Returns:
            the model's raw text reply. eval.answer.resolve extracts the chosen letter; the
            adapter does not need to parse it.
        """
        raise NotImplementedError

    def tts(self, words: str, style: Optional[str] = None):
        """Optional speech-mode rendering: speak `words` (with an optional style caption).

        Return NotImplemented (the singleton, not raised) if the model has no speech mode, so the
        driver can fall back to t2a render mode. Models with a speech mode override this and also
        provide the word-planning step, plan_tts() (see the class docstring).

        Args:
            words: the verbatim utterance to speak.
            style: optional caption of how the speech should sound (setting, speaker, delivery);
                ignored by single-field speech models.

        Returns:
            a 1-D float32 numpy array of mono audio at self.sr, or NotImplemented.
        """
        return NotImplemented

    # ---- optional planning hooks (used by the self-caption chain and the tts mode) ----

    def self_caption(self, source_wav, instruction, edit_type=None, source=None,
                     target=None, audio_type="sound") -> str:
        """Self-caption step A (t2a mode): the understanding head reads the source clip and the edit
        instruction and writes a fresh generation prompt describing the edited result. generate()
        then renders it. Override in any adapter run under the self-caption setting; the default
        raises so a mis-configured run fails loudly rather than rendering the raw instruction.
        """
        raise NotImplementedError(
            "self-caption setting needs self_caption(); implement it or run --setting native")

    def plan_tts(self, prompt, audio_type="speech", source_wav=None):
        """Plan the words to speak for tts mode. Returns (words, style_or_None).

        source_wav is None at stage 1: plan the words from the stage-1 prompt text, with no audio
        (the stage-1 word-planning step). With a source_wav: plan the words from the previous clip
        and the edit instruction in `prompt`. A single-field speech model returns style None.
        Override in any adapter with a tts() method.
        """
        raise NotImplementedError("tts render mode needs plan_tts() on the adapter")

    def save(self, wav, path):
        """Write a clip to disk. Default: copy a path, or soundfile-write an array at self.sr."""
        if isinstance(wav, str):
            import shutil
            shutil.copyfile(wav, path)
            return
        import soundfile as sf
        sf.write(path, wav, self.sr)

    @property
    def sample_rate(self):
        return self.sr


# --------------------------------------------------------------------------- #
# 2. Shared self-caption / TTS-planning prompt wording
#
# Two kinds of step use these builders:
#
#   - self-caption edit (stages 2/3, t2a mode): the understanding head is shown the model's OWN
#     previous clip plus the edit instruction, and writes a fresh generation prompt describing the
#     result (the "derived target"). generate() then renders it. See build_derive_prompt.
#
#   - speech-mode word planning (tts render mode): at stage 1 the head reads the stage-1 prompt as
#     TEXT and returns only the words to speak (build_stage1_tts_prompt); at an edit stage it reads
#     the previous clip plus the edit instruction and returns the words spoken in the result
#     (build_edit_tts_prompt). This stops a TTS path from reading a scene description aloud.
#
# A single-field speech model (words only, e.g. Audio-Omni, Audex) asks for just a "text" field; a
# two-field model (words + a style caption, e.g. UniAudio-2) sets two_field=True to also ask for
# "caption_text". parse_text / parse_two pull the field(s) back out of the reply.
#
# Do not reword these strings: every published number was produced with exactly this wording.
# --------------------------------------------------------------------------- #
def edit_instruction(prompt: str, source: Optional[str] = None,
                     target: Optional[str] = None) -> str:
    """The edit instruction as one sentence, from a stage's fields. Falls back to a "replace X with
    Y" phrasing for a Style Transfer stage that carries only source/target categories."""
    d = (prompt or "").strip()
    if d:
        return d
    s, t = (source or "").strip(), (target or "").strip()
    if s and t:
        return f"replace {s} with {t}"
    return ""


def _text_field(two_field: bool, description: str) -> str:
    """The field spec asked of the understanding head: a `text` field always, plus a `caption_text`
    style field for a two-field speech model."""
    spec = f"  text: {description}\n"
    if two_field:
        spec += ("  caption_text: a short caption of how it should sound (setting, speaker, "
                 "delivery)\n")
    keys = '"text" and "caption_text"' if two_field else 'the key "text"'
    return spec + f'\nRespond with JSON only, as one object with {keys}.'


def build_derive_prompt(instruction: str, two_field: bool = False) -> str:
    """Self-caption chain, step A (t2a mode): ask the head to write the edit's target as a fresh,
    self-contained generation prompt, given the model's OWN previous clip and the instruction."""
    head = f'The given audio is to be edited as follows:\n  "{instruction}"\n\n'
    return (head + "Specify the audio resulting from this edit, in terms of text.\n" +
            _text_field(two_field, "one sentence describing the resulting audio, sufficient on its "
                        "own to generate it"))


def build_stage1_tts_prompt(scene_prompt: str, two_field: bool = False) -> str:
    """Stage-1 speech planning (tts mode): ask the head to read the stage-1 prompt as TEXT (no
    audio) and return only the words to be spoken, not the scene description."""
    head = ("Speech is to be produced that matches the following specification. The specification "
            "describes the scene and may contain both instructions about it and the words that are "
            f'actually spoken:\n  "{scene_prompt}"\n\n')
    return (head + "Specify the speech to produce, in terms of text.\n" +
            _text_field(two_field, "only the words actually spoken, verbatim, without any "
                        "description of the scene or instructions"))


def build_edit_tts_prompt(instruction: str, two_field: bool = False) -> str:
    """Edit-stage speech planning (tts mode): ask the head to read the model's OWN previous clip
    plus the edit instruction and return only the words spoken in the result."""
    head = f'The given audio is to be edited as follows:\n  "{instruction}"\n\n'
    return (head + "Specify the audio resulting from this edit, in terms of text.\n" +
            _text_field(two_field, "the utterance spoken in the result, verbatim"))


# --------------------------------------------------------------------------- #
# reply parsing: pull the derived target (and optional style) out of the reply.
# Falls back progressively so a usable target beats a parse failure: an empty
# target would render as an empty prompt.
# --------------------------------------------------------------------------- #
_JSON = re.compile(r"\{.*\}", re.S)
_PLACEHOLDER = {"...", "…", "<text>", "<caption_text>", "text", "caption_text",
                "string", "your text here", "n/a", "none", "null"}
_PREAMBLE = re.compile(r"^\s*(answer|a|response|output|result)\s*[:\-]\s*", re.I)


def _clean(v: Optional[str]) -> str:
    v = _PREAMBLE.sub("", (v or "").strip()).strip().strip('"\'`')
    return "" if v.lower() in _PLACEHOLDER else v


def _field(raw: str, key: str) -> str:
    """Pull one JSON string field out of a reply, tolerating non-JSON (a `key: value` line, or the
    whole reply as the value)."""
    m = _JSON.search(raw)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict):
                v = _clean(d.get(key))
                if v:
                    return v
        except Exception:
            pass
    for line in raw.splitlines():
        lm = re.match(rf"\s*[`\"']?{key}[`\"']?\s*[:=]\s*(.+)", line, re.I)
        if lm:
            v = _clean(lm.group(1).strip().strip('"\'`,'))
            if v:
                return v
    return ""


def parse_text(reply: str) -> str:
    """Pull the `text` field (the derived target / words to speak) out of the reply."""
    raw = (reply or "").strip()
    t = _field(raw, "text")
    if t:
        return t
    return _clean(re.sub(r"\s+", " ", raw))


def parse_two(reply: str) -> Tuple[str, Optional[str]]:
    """Pull (`text`, `caption_text`) for a two-field speech model. caption_text is None if absent."""
    raw = (reply or "").strip()
    return parse_text(raw), (_field(raw, "caption_text") or None)


# --------------------------------------------------------------------------- #
# 3. Resident worker subprocess
# --------------------------------------------------------------------------- #
class ResidentWorker:
    """A resident model subprocess, for a model that must run in its own virtual environment.

    Writes requests as JSON lines on the child's stdin and reads responses on a dedicated pipe fd
    (passed to the child as `--out-fd N`), so the model's own stdout/stderr noise never collides
    with the protocol. Blocks on construction until the child reports its model is loaded.

    Worker side of the protocol: write {"ready": true} on the fd once loaded; then for each stdin
    line write one JSON object with "ok": true plus the result fields, or "ok": false and "err".
    A stdin line equal to QUIT shuts the worker down.

    Args:
        argv: the command (python of the model's venv, the worker script, its arguments).
        cwd: working directory of the child.
        env: environment of the child.
        label: the model's display name, used in error messages.
    """

    def __init__(self, argv, cwd, env, label="model"):
        import subprocess
        self.label = label
        r_fd, w_fd = os.pipe()
        os.set_inheritable(w_fd, True)
        self.p = subprocess.Popen(
            argv + ["--out-fd", str(w_fd)], cwd=cwd, env=env, text=True,
            stdin=subprocess.PIPE, pass_fds=[w_fd])
        os.close(w_fd)
        self.resp = os.fdopen(r_fd, "r")
        line = self.resp.readline()  # blocks until the worker has loaded its model
        if not line or not json.loads(line).get("ready"):
            raise RuntimeError(f"{self.label} worker failed to start (see its stderr above)")

    def call(self, req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.resp.readline()
        if not line:
            raise RuntimeError(f"{self.label} worker died (empty reply; see its stderr above)")
        r = json.loads(line)
        if not r.get("ok"):
            raise RuntimeError(f"{self.label} worker error: {r.get('err')}")
        return r

    def quit(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
